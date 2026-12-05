"""
NovaDet Trainer.

Time-limited training engine with FCOS target assignment, checkpoint management,
and metric logging. Supports iterative 5-minute runs with resume capability.
"""

import torch
import torch.nn as nn
import copy
import time
import math
import random
import json
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import TrainConfig, ModelConfig, CHECKPOINT_DIR, BENCHMARK_FILE, get_device
from novadet.model import NovaDet, FPN_STRIDES
from novadet.losses import CombinedDetectionLoss
from novadet.postprocess import generate_points, decode_boxes


class ModelEMA:
    """
    Exponential Moving Average of model parameters for detection stability.
    Uses standard exponential decay ramp-up so early-epoch random-init weights
    do not pollute the EMA shadow model.
    """
    def __init__(self, model: nn.Module, decay: float = 0.995, tau: float = 2000.0):
        self.decay = decay
        self.tau = tau
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
    
    def update(self, model: nn.Module):
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                if v.dtype.is_floating_point:
                    v.copy_(v * d + (1.0 - d) * msd[k].detach())


class FCOSTargetAssigner:
    """
    Assigns ground truth boxes to FCOS grid points.
    
    Each point is assigned to the GT box it falls inside (if any),
    constrained by per-level size limits.
    """
    
    def __init__(
        self,
        strides: list[int],
        object_sizes: list[list[int]],
        num_classes: int,
        center_sampling_radius: float = 0.0,
        overlap_criterion: str = 'area',
        centerness_target_power: float = 0.5,
    ):
        self.strides = strides
        self.object_sizes = object_sizes
        self.num_classes = num_classes
        self.center_sampling_radius = center_sampling_radius
        self.overlap_criterion = overlap_criterion
        self.centerness_target_power = centerness_target_power
    
    def assign(
        self,
        points_per_level: list[torch.Tensor],
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Assign targets to all points across all FPN levels.
        
        Args:
            points_per_level: List of (Ni, 2) point coordinates per level
            gt_boxes: (M, 4) ground truth boxes [x1, y1, x2, y2]
            gt_labels: (M,) ground truth labels (1-indexed)
        
        Returns:
            cls_targets: (total_points,) class labels (0=bg, >0=fg, -1=ignore)
            reg_targets: (total_points, 4) regression targets [l, t, r, b]
            ctr_targets: (total_points,) centerness targets
        """
        device = gt_boxes.device if gt_boxes.shape[0] > 0 else points_per_level[0].device
        
        all_cls_targets = []
        all_reg_targets = []
        all_ctr_targets = []
        
        for level_idx, points in enumerate(points_per_level):
            num_points = points.shape[0]
            size_min, size_max = self.object_sizes[level_idx]
            
            if gt_boxes.shape[0] == 0:
                all_cls_targets.append(torch.zeros(num_points, dtype=torch.long, device=device))
                all_reg_targets.append(torch.zeros(num_points, 4, dtype=torch.float32, device=device))
                all_ctr_targets.append(torch.zeros(num_points, dtype=torch.float32, device=device))
                continue
            
            # Compute distances from each point to each GT box edge
            # points: (N, 2), gt_boxes: (M, 4)
            x = points[:, 0].unsqueeze(1)  # (N, 1)
            y = points[:, 1].unsqueeze(1)  # (N, 1)
            
            l = x - gt_boxes[:, 0].unsqueeze(0)  # (N, M)
            t = y - gt_boxes[:, 1].unsqueeze(0)
            r = gt_boxes[:, 2].unsqueeze(0) - x
            b = gt_boxes[:, 3].unsqueeze(0) - y
            
            reg_targets_per_gt = torch.stack([l, t, r, b], dim=2)  # (N, M, 4)
            
            # Inside box mask (or center sampling mask if radius > 0)
            if self.center_sampling_radius > 0:
                stride = self.strides[level_idx]
                radius = self.center_sampling_radius * stride
                cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2.0
                cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2.0
                c_l = x - torch.max(gt_boxes[:, 0], cx - radius).unsqueeze(0)
                c_t = y - torch.max(gt_boxes[:, 1], cy - radius).unsqueeze(0)
                c_r = torch.min(gt_boxes[:, 2], cx + radius).unsqueeze(0) - x
                c_b = torch.min(gt_boxes[:, 3], cy + radius).unsqueeze(0) - y
                center_reg = torch.stack([c_l, c_t, c_r, c_b], dim=2)
                inside_mask = center_reg.min(dim=2)[0] > 0
            else:
                inside_mask = reg_targets_per_gt.min(dim=2)[0] > 0
            
            # Size constraint: max distance must be within level's range
            max_dist = reg_targets_per_gt.max(dim=2)[0]  # (N, M)
            size_mask = (max_dist >= size_min) & (max_dist <= size_max)
            
            # Combined mask
            valid_mask = inside_mask & size_mask  # (N, M)
            
            if self.overlap_criterion == 'centerness':
                # Centerness-based overlap resolution: assigns contention points to the GT box with highest centerness
                lr_mat = torch.min(reg_targets_per_gt[:, :, 0], reg_targets_per_gt[:, :, 2]) / \
                         torch.max(reg_targets_per_gt[:, :, 0], reg_targets_per_gt[:, :, 2]).clamp(min=1e-7)
                tb_mat = torch.min(reg_targets_per_gt[:, :, 1], reg_targets_per_gt[:, :, 3]) / \
                         torch.max(reg_targets_per_gt[:, :, 1], reg_targets_per_gt[:, :, 3]).clamp(min=1e-7)
                if self.centerness_target_power == 0.5:
                    ctr_matrix = torch.sqrt(lr_mat * tb_mat)
                else:
                    ctr_matrix = (lr_mat * tb_mat).clamp(min=1e-7) ** self.centerness_target_power
                ctr_matrix = ctr_matrix.clone()
                ctr_matrix[~valid_mask] = -1.0
                max_ctr, best_gt_idx = ctr_matrix.max(dim=1)
                pos_mask = max_ctr > 0
            else:
                # Standard FCOS: For each point, find the best GT (smallest area)
                gt_areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])  # (M,)
                gt_areas = gt_areas.unsqueeze(0).expand(num_points, -1)  # (N, M)
                
                # Set invalid areas to very large
                gt_areas = gt_areas.clone()
                gt_areas[~valid_mask] = float('inf')
                
                # Best GT for each point
                min_areas, best_gt_idx = gt_areas.min(dim=1)  # (N,)
                pos_mask = min_areas < float('inf')
            
            # Build targets
            cls_target = torch.zeros(num_points, dtype=torch.long, device=device)
            reg_target = torch.zeros(num_points, 4, dtype=torch.float32, device=device)
            ctr_target = torch.zeros(num_points, dtype=torch.float32, device=device)
            
            if pos_mask.sum() > 0:
                pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                assigned_gt = best_gt_idx[pos_mask]
                
                cls_target[pos_mask] = gt_labels[assigned_gt]
                reg_target[pos_mask] = reg_targets_per_gt[pos_indices, assigned_gt]
                
                if self.overlap_criterion == 'centerness':
                    ctr_target[pos_mask] = max_ctr[pos_mask]
                else:
                    # Centerness: (min(l,r)/max(l,r) * min(t,b)/max(t,b))^power
                    assigned_reg = reg_target[pos_mask]
                    lr = torch.min(assigned_reg[:, 0], assigned_reg[:, 2]) / \
                         torch.max(assigned_reg[:, 0], assigned_reg[:, 2]).clamp(min=1e-7)
                    tb = torch.min(assigned_reg[:, 1], assigned_reg[:, 3]) / \
                         torch.max(assigned_reg[:, 1], assigned_reg[:, 3]).clamp(min=1e-7)
                    if self.centerness_target_power == 0.5:
                        ctr_target[pos_mask] = torch.sqrt(lr * tb)
                    else:
                        ctr_target[pos_mask] = (lr * tb).clamp(min=1e-7) ** self.centerness_target_power
            
            all_cls_targets.append(cls_target)
            all_reg_targets.append(reg_target)
            all_ctr_targets.append(ctr_target)
        
        return (
            torch.cat(all_cls_targets),
            torch.cat(all_reg_targets),
            torch.cat(all_ctr_targets),
        )


class ATSSAssigner:
    """
    Adaptive Training Sample Selection (ATSS) Assigner.
    
    Dynamically assigns positive points based on candidate IoU statistics (mean + std)
    rather than fixed spatial size cutoffs, dramatically improving AP on challenging
    and elongated categories.
    """
    def __init__(self, strides: list[int], topk: int = 9, num_classes: int = 20, scale: float = 4.0):
        self.strides = strides
        self.topk = topk
        self.num_classes = num_classes
        self.scale = scale

    def assign(
        self,
        points_per_level: list[torch.Tensor],
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = gt_boxes.device if gt_boxes.shape[0] > 0 else points_per_level[0].device
        num_gt = gt_boxes.shape[0]
        all_points = torch.cat(points_per_level, dim=0)
        total_points = all_points.shape[0]

        cls_targets = torch.zeros(total_points, dtype=torch.long, device=device)
        reg_targets = torch.zeros(total_points, 4, dtype=torch.float32, device=device)
        ctr_targets = torch.zeros(total_points, dtype=torch.float32, device=device)

        if num_gt == 0:
            return cls_targets, reg_targets, ctr_targets

        gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2.0
        gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2.0

        candidate_indices_list = []
        start_idx = 0
        for l_idx, (stride, pts) in enumerate(zip(self.strides, points_per_level)):
            nl = pts.shape[0]
            dx = pts[:, 0].unsqueeze(1) - gt_cx.unsqueeze(0)
            dy = pts[:, 1].unsqueeze(1) - gt_cy.unsqueeze(0)
            dist = torch.sqrt(dx * dx + dy * dy)
            k = min(self.topk, nl)
            _, topk_idx = dist.topk(k, dim=0, largest=False)
            candidate_indices_list.append(topk_idx + start_idx)
            start_idx += nl

        candidates = torch.cat(candidate_indices_list, dim=0)  # (k*L, M)

        # Build canonical bounding boxes for all points based on stride
        pt_levels = []
        for l_idx, (stride, pts) in enumerate(zip(self.strides, points_per_level)):
            pt_levels.append(torch.full((pts.shape[0],), stride, dtype=torch.float32, device=device))
        pt_strides = torch.cat(pt_levels, dim=0)
        half_w = pt_strides * self.scale / 2.0
        anchor_boxes = torch.stack([
            all_points[:, 0] - half_w,
            all_points[:, 1] - half_w,
            all_points[:, 0] + half_w,
            all_points[:, 1] + half_w,
        ], dim=1)

        cand_anchors = anchor_boxes[candidates]  # (k*L, M, 4)

        # Compute candidate IoUs
        a1 = (cand_anchors[:, :, 2] - cand_anchors[:, :, 0]) * (cand_anchors[:, :, 3] - cand_anchors[:, :, 1])
        a2 = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]).unsqueeze(0)
        ix1 = torch.max(cand_anchors[:, :, 0], gt_boxes[:, 0].unsqueeze(0))
        iy1 = torch.max(cand_anchors[:, :, 1], gt_boxes[:, 1].unsqueeze(0))
        ix2 = torch.min(cand_anchors[:, :, 2], gt_boxes[:, 2].unsqueeze(0))
        iy2 = torch.min(cand_anchors[:, :, 3], gt_boxes[:, 3].unsqueeze(0))
        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
        union = a1 + a2 - inter
        cand_ious = inter / (union + 1e-7)

        iou_mean = cand_ious.mean(dim=0)
        iou_std = cand_ious.std(dim=0)
        iou_thresh = iou_mean + iou_std

        # Center inside GT box check
        cand_pts = all_points[candidates]
        l = cand_pts[:, :, 0] - gt_boxes[:, 0].unsqueeze(0)
        t = cand_pts[:, :, 1] - gt_boxes[:, 1].unsqueeze(0)
        r = gt_boxes[:, 2].unsqueeze(0) - cand_pts[:, :, 0]
        b = gt_boxes[:, 3].unsqueeze(0) - cand_pts[:, :, 1]
        inside = (l > 0) & (t > 0) & (r > 0) & (b > 0)

        is_pos = (cand_ious >= iou_thresh.unsqueeze(0)) & inside

        # Resolve multiple GT assignments per candidate by maximum IoU
        point_best_iou = torch.zeros(total_points, device=device)
        point_assigned_gt = torch.full((total_points,), -1, dtype=torch.long, device=device)

        for m in range(num_gt):
            pos_mask_m = is_pos[:, m]
            if pos_mask_m.sum() == 0:
                continue
            cand_idx = candidates[pos_mask_m, m]
            cand_iou_vals = cand_ious[pos_mask_m, m]
            better = cand_iou_vals > point_best_iou[cand_idx]
            update_idx = cand_idx[better]
            point_best_iou[update_idx] = cand_iou_vals[better]
            point_assigned_gt[update_idx] = m

        fg_mask = point_assigned_gt >= 0
        if fg_mask.sum() > 0:
            fg_indices = fg_mask.nonzero(as_tuple=True)[0]
            fg_gt_idx = point_assigned_gt[fg_mask]
            cls_targets[fg_indices] = gt_labels[fg_gt_idx]

            fg_pts = all_points[fg_indices]
            fg_gts = gt_boxes[fg_gt_idx]

            l = fg_pts[:, 0] - fg_gts[:, 0]
            t = fg_pts[:, 1] - fg_gts[:, 1]
            r = fg_gts[:, 2] - fg_pts[:, 0]
            b = fg_gts[:, 3] - fg_pts[:, 1]
            reg_targets[fg_indices] = torch.stack([l, t, r, b], dim=1)

            ctr = torch.sqrt(
                (torch.min(l, r) / torch.max(l, r).clamp(min=1e-6)) *
                (torch.min(t, b) / torch.max(t, b).clamp(min=1e-6))
            )
            ctr_targets[fg_indices] = ctr

        return cls_targets, reg_targets, ctr_targets


def compute_iou_boxes(b1: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between two sets of boxes (N, 4) and (M, 4)."""
    x1 = torch.max(b1[:, 0].unsqueeze(1), b2[:, 0].unsqueeze(0))
    y1 = torch.max(b1[:, 1].unsqueeze(1), b2[:, 1].unsqueeze(0))
    x2 = torch.min(b1[:, 2].unsqueeze(1), b2[:, 2].unsqueeze(0))
    y2 = torch.min(b1[:, 3].unsqueeze(1), b2[:, 3].unsqueeze(0))
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    a1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    a2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    union = a1.unsqueeze(1) + a2.unsqueeze(0) - inter + 1e-7
    return inter / union


class TaskAlignedAssigner:
    """
    Task-Aligned Sample Selection (TOOD / TAL).
    
    Computes alignment metric t = s^alpha * IoU^beta between model predictions
    and ground-truth boxes to dynamically align classification and localization.
    Supports scale-aware alignment exponent to prevent small object assignment suppression.
    """
    def __init__(
        self,
        topk: int = 13,
        alpha: float = 1.0,
        beta: float = 6.0,
        num_classes: int = 20,
        use_scale_aware: bool = False,
        beta_small: float = 3.5,
        small_area_thresh: float = 4096.0,
    ):
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
        self.use_scale_aware = use_scale_aware
        self.beta_small = beta_small
        self.small_area_thresh = small_area_thresh

    def assign(
        self,
        pred_scores: torch.Tensor,
        pred_boxes: torch.Tensor,
        all_points: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = pred_scores.device
        total_points = pred_scores.shape[0]
        num_gt = gt_boxes.shape[0]

        target_scores = torch.zeros(total_points, self.num_classes, device=device)
        target_boxes = torch.zeros(total_points, 4, device=device)
        pos_mask = torch.zeros(total_points, dtype=torch.bool, device=device)

        if num_gt == 0:
            return target_scores, target_boxes, pos_mask

        # 1. Spatial mask: point must lie inside GT box
        l = all_points[:, 0].unsqueeze(1) - gt_boxes[:, 0].unsqueeze(0)
        t = all_points[:, 1].unsqueeze(1) - gt_boxes[:, 1].unsqueeze(0)
        r = gt_boxes[:, 2].unsqueeze(0) - all_points[:, 0].unsqueeze(1)
        b = gt_boxes[:, 3].unsqueeze(0) - all_points[:, 1].unsqueeze(1)
        is_in_gt = (l > 0) & (t > 0) & (r > 0) & (b > 0)

        # 2. IoU between predicted boxes and GT boxes
        ious = compute_iou_boxes(pred_boxes, gt_boxes)

        # 3. Predicted classification scores for target GT classes
        gt_class_idx = gt_labels - 1
        cls_scores_gt = pred_scores[:, gt_class_idx]

        # 4. Alignment metric: t = s^alpha * IoU^beta
        if self.use_scale_aware:
            gt_w = (gt_boxes[:, 2] - gt_boxes[:, 0]).clamp(min=0)
            gt_h = (gt_boxes[:, 3] - gt_boxes[:, 1]).clamp(min=0)
            gt_areas = gt_w * gt_h
            betas = torch.where(gt_areas < self.small_area_thresh, self.beta_small, self.beta)
            alignment_metric = (cls_scores_gt ** self.alpha) * (ious ** betas.unsqueeze(0))
        else:
            alignment_metric = (cls_scores_gt ** self.alpha) * (ious ** self.beta)
        alignment_metric = alignment_metric * is_in_gt.float()

        # 5. Top-K selection per GT
        k = min(self.topk, total_points)
        topk_metric, topk_indices = alignment_metric.topk(k, dim=0, largest=True)
        is_candidate = torch.zeros_like(is_in_gt)
        is_candidate.scatter_(0, topk_indices, True)
        is_candidate = is_candidate & is_in_gt & (ious > 0)

        # 6. Normalize alignment metric per GT
        max_iou_per_gt = (ious * is_candidate.float()).max(dim=0).values.clamp(min=1e-6)
        max_metric_per_gt = topk_metric[0].clamp(min=1e-6)
        metric_scale = max_iou_per_gt / max_metric_per_gt
        norm_alignment = alignment_metric * metric_scale.unsqueeze(0) * is_candidate.float()

        # 7. Disambiguate points matching multiple GTs (assign to max alignment)
        best_metric_val, best_gt_idx = norm_alignment.max(dim=1)
        assigned_mask = best_metric_val > 0

        if assigned_mask.sum() > 0:
            assigned_points = assigned_mask.nonzero(as_tuple=True)[0]
            assigned_gt = best_gt_idx[assigned_points]
            assigned_scores = norm_alignment[assigned_points, assigned_gt]

            target_boxes[assigned_points] = gt_boxes[assigned_gt]
            pos_mask[assigned_points] = True

            for p_idx, g_idx, score in zip(assigned_points, assigned_gt, assigned_scores):
                c = gt_class_idx[g_idx]
                target_scores[p_idx, c] = score.clamp(max=1.0)

        return target_scores, target_boxes, pos_mask


class Trainer:
    """
    Time-limited training engine for NovaDet.
    
    Supports:
        - Configurable time limits per run (default: 5 min)
        - Automatic checkpoint save/resume
        - Metric logging to JSON
        - FCOS target assignment
    
    Args:
        model: NovaDet model
        train_config: Training configuration
        device: Target device
    """
    
    def __init__(
        self,
        model: NovaDet = None,
        train_config: TrainConfig = None,
        device: str = None,
        use_amp: bool = None,
    ):
        self.config = train_config or TrainConfig()
        self.device = device or get_device()
        self.device_type = torch.device(self.device).type

        # CUDA Automatic Mixed Precision (bf16 on L4/A100, fp16 + GradScaler on T4)
        if use_amp is None:
            self.use_amp = (self.device_type == "cuda")
        else:
            self.use_amp = bool(use_amp) and (self.device_type == "cuda")
        if self.use_amp and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
            self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        else:
            self.amp_dtype = torch.float16
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        
        # Model
        if model is None:
            model = NovaDet(num_classes=ModelConfig().num_classes)
        self.model = model.to(self.device)
        self.num_classes = getattr(self.model, 'num_classes', ModelConfig().num_classes)
        
        # Loss
        self.criterion = CombinedDetectionLoss(
            num_classes=self.num_classes,
            cls_weight=self.config.cls_weight,
            reg_weight=self.config.reg_weight,
            ctr_weight=self.config.ctr_weight,
            focal_alpha=self.config.focal_alpha,
            focal_gamma=self.config.focal_gamma,
            reg_loss_type=getattr(self.config, 'reg_loss_type', 'ciou'),
            use_quality_focal=getattr(self.config, 'use_quality_focal', False),
            use_ctr_reg_weight=getattr(self.config, 'use_ctr_reg_weight', False),
            class_weights=getattr(self.config, 'class_weights', None),
            use_dfl=getattr(self.model, 'use_dfl', False),
        )
        
        # Optimizer with consolidated decoupled weight decay
        backbone_lr_factor = getattr(self.config, 'backbone_lr_factor', 1.0)
        backbone_ids = set()
        if hasattr(self.model, 'backbone'):
            backbone_ids = set(id(p) for p in self.model.backbone.parameters())
        
        decay_params = []
        no_decay_params = []
        scale_params = []
        backbone_decay_params = []
        backbone_no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            is_backbone = id(param) in backbone_ids
            is_scale_scalar = ('gamma' in name or 'alpha' in name or 'beta' in name) and param.numel() <= 16
            is_no_decay = param.ndim <= 1 or name.endswith('.bias') or 'scale' in name
            
            if is_scale_scalar:
                scale_params.append(param)
            elif is_backbone:
                if is_no_decay:
                    backbone_no_decay_params.append(param)
                else:
                    backbone_decay_params.append(param)
            else:
                if is_no_decay:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        scale_lr_factor = getattr(self.config, 'scale_lr_factor', 25.0)
        param_groups = [
            {'params': decay_params, 'lr': self.config.learning_rate, 'weight_decay': self.config.weight_decay},
            {'params': no_decay_params, 'lr': self.config.learning_rate, 'weight_decay': 0.0},
            {'params': scale_params, 'lr': self.config.learning_rate * scale_lr_factor, 'weight_decay': 0.0},
        ]
        if backbone_decay_params:
            param_groups.append({'params': backbone_decay_params, 'lr': self.config.learning_rate * backbone_lr_factor, 'weight_decay': self.config.weight_decay})
        if backbone_no_decay_params:
            param_groups.append({'params': backbone_no_decay_params, 'lr': self.config.learning_rate * backbone_lr_factor, 'weight_decay': 0.0})
        
        self.optimizer = torch.optim.AdamW(param_groups)
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.max_epochs,
            eta_min=self.config.cosine_min_lr,
        )
        
        # Target assigner (TAL, ATSS, or FCOS)
        if getattr(self.config, 'use_tal', False):
            self.target_assigner = TaskAlignedAssigner(
                topk=getattr(self.config, 'tal_topk', 13),
                alpha=getattr(self.config, 'tal_alpha', 1.0),
                beta=getattr(self.config, 'tal_beta', 6.0),
                num_classes=self.num_classes,
                use_scale_aware=getattr(self.config, 'tal_scale_aware', False),
                beta_small=getattr(self.config, 'tal_beta_small', 3.5),
            )
        elif getattr(self.config, 'use_atss', False):
            self.target_assigner = ATSSAssigner(
                strides=FPN_STRIDES,
                topk=getattr(self.config, 'atss_topk', 9),
                num_classes=self.num_classes,
            )
        else:
            self.target_assigner = FCOSTargetAssigner(
                strides=FPN_STRIDES,
                object_sizes=self.config.object_sizes_of_interest,
                num_classes=self.num_classes,
                center_sampling_radius=getattr(self.config, 'center_sampling_radius', 0.0),
                overlap_criterion=getattr(self.config, 'overlap_criterion', 'area'),
                centerness_target_power=getattr(self.config, 'centerness_target_power', 0.5),
            )
        
        # Model EMA
        self.use_ema = getattr(self.config, 'use_ema', False)
        self.ema = ModelEMA(self.model, decay=getattr(self.config, 'ema_decay', 0.995)) if self.use_ema else None
        
        # Distillation loss
        if getattr(self.config, 'use_distillation', False):
            from novadet.losses import CrossBasinDistillationLoss
            self.kd_loss_fn = CrossBasinDistillationLoss(
                num_classes=self.num_classes,
                cls_weight=getattr(self.config, 'kd_cls_weight', 0.5),
                reg_weight=getattr(self.config, 'kd_reg_weight', 0.25),
            )
        else:
            self.kd_loss_fn = None
            
        # State
        self.epoch = 0
        self.global_step = 0
        self.best_map = 0.0
        self.run_history = []
    
    def get_eval_model(self) -> nn.Module:
        """Returns model for evaluation (EMA smoothed copy if enabled, else self.model)."""
        if self.ema is not None:
            return self.ema.ema
        return self.model

    def train_step(self, images: torch.Tensor, targets: list[dict], step_scheduler: bool = False) -> dict[str, float]:
        """Execute one AMP-safe forward + TAL/loss + backward + optimizer step.

        Casts pyramid predictions to FP32 before TAL assignment and CIoU/QFL loss
        to eliminate FP16 overflow while preserving full bf16/fp16 Tensor Core speed
        on backbone, FPN, and decoupled head towers.
        """
        self.model.train()
        images = images.to(self.device, non_blocking=(self.device_type == "cuda"))

        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
            predictions = self.model(images)

        # Cast head outputs to FP32 for numerically stable TAL assignment & CIoU/QFL
        cls_levels = [p.float() for p in predictions["cls_logits"]]
        bbox_levels = [p.float() for p in predictions["bbox_pred"]]
        ctr_levels = [p.float() for p in predictions["centerness"]]
        dist_levels = [p.float() for p in predictions["bbox_dist"]] if "bbox_dist" in predictions else None

        total_batch_loss = torch.tensor(0.0, device=self.device)
        batch_loss_dict = {"cls": 0.0, "reg": 0.0, "ctr": 0.0}

        feature_sizes = [(p.shape[2], p.shape[3]) for p in cls_levels]
        points_per_level = generate_points(feature_sizes, FPN_STRIDES, self.device)
        all_points = torch.cat(points_per_level, dim=0)
        all_strides = torch.cat([
            torch.full((pts.shape[0],), s, dtype=torch.float32, device=self.device)
            for pts, s in zip(points_per_level, FPN_STRIDES)
        ])

        bs = images.shape[0]
        for img_idx in range(bs):
            gt_boxes = targets[img_idx]["boxes"].to(self.device)
            gt_labels = targets[img_idx]["labels"].to(self.device)

            cls_logits = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1]) for p in cls_levels], dim=0)
            bbox_pred = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, 4) for p in bbox_levels], dim=0)
            centerness = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, 1) for p in ctr_levels], dim=0)
            bbox_dist = (
                torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1]) for p in dist_levels], dim=0)
                if dist_levels is not None else None
            )

            pred_boxes = decode_boxes(all_points, bbox_pred)

            if isinstance(self.target_assigner, TaskAlignedAssigner):
                target_scores, target_boxes, _ = self.target_assigner.assign(
                    cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, gt_boxes, gt_labels
                )
                cls_targets = target_scores
                ctr_targets = None
            else:
                cls_targets, reg_targets, ctr_targets = self.target_assigner.assign(
                    points_per_level, gt_boxes, gt_labels
                )
                pos_mask = cls_targets > 0
                target_boxes = decode_boxes(all_points, reg_targets) if pos_mask.sum() > 0 else reg_targets

            target_dist = (
                torch.stack([
                    (all_points[:, 0] - target_boxes[:, 0]) / all_strides,
                    (all_points[:, 1] - target_boxes[:, 1]) / all_strides,
                    (target_boxes[:, 2] - all_points[:, 0]) / all_strides,
                    (target_boxes[:, 3] - all_points[:, 1]) / all_strides,
                ], dim=1)
                if bbox_dist is not None else None
            )

            loss_dict = self.criterion(
                cls_logits, pred_boxes, centerness,
                cls_targets, target_boxes, ctr_targets,
                bbox_dist=bbox_dist, target_dist=target_dist,
            )
            total_batch_loss = total_batch_loss + loss_dict["total"] / bs
            for k in batch_loss_dict:
                batch_loss_dict[k] += loss_dict[k].item() / bs

        self.optimizer.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(total_batch_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip_norm)
            self.optimizer.step()

        if step_scheduler and self.scheduler is not None:
            self.scheduler.step()
        if self.ema is not None:
            self.ema.update(self.model)
        self.global_step += 1

        batch_loss_dict["total"] = float(total_batch_loss.item())
        return batch_loss_dict
    
    def train_one_run(self, dataloader, time_limit: int = None, batch_budget: int = None) -> dict:
        """
        Train for one run bounded by batch_budget or time_limit.
        
        Args:
            dataloader: Training DataLoader
            time_limit: Time limit in seconds (default: from config)
            batch_budget: Exact number of batches to train. When set, overrides time_limit.
        
        Returns:
            Dict with run metrics
        """
        time_limit = time_limit or self.config.time_limit_seconds
        self.model.train()
        
        # Batch budget or time-estimated batches
        if batch_budget is not None and batch_budget > 0:
            est_batches = batch_budget
            warmup_batches = min(30, max(5, int(est_batches * 0.05)))
            budget_mode = "batch"
        else:
            warmup_batches = 30
            est_batches = max(int(time_limit / 0.68), 100)
            budget_mode = "time"
        
        def lr_lambda(step):
            if step < warmup_batches:
                return float(step + 1) / float(warmup_batches)
            progress = float(step - warmup_batches) / float(max(1, est_batches - warmup_batches))
            progress = min(progress, 1.0)
            # Golden 10% cosine decay floor (perfect balance of plasticity and fine convergence)
            return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        
        start_time = time.time()
        last_log_time = start_time
        epoch_losses = []
        batches_processed = 0
        
        print(f"\n{'='*60}")
        if budget_mode == "batch":
            print(f"Training Run | Batch Budget: {batch_budget} | Warmup: {warmup_batches} | Epoch: {self.epoch}")
        else:
            print(f"Training Run | Time Limit: {time_limit}s | Est Batches: {est_batches} | Warmup: {warmup_batches} | Epoch: {self.epoch}")
        print(f"{'='*60}")
        
        while True:
            for batch_idx, (images, targets) in enumerate(dataloader):
                # Check stop condition
                elapsed = time.time() - start_time
                if budget_mode == "batch":
                    if batches_processed >= batch_budget:
                        print(f"\n🎯 Batch budget reached ({batches_processed} batches in {elapsed:.1f}s)")
                        break
                elif elapsed >= time_limit:
                    print(f"\n⏱ Time limit reached ({elapsed:.1f}s)")
                    break
                
                # Check close-mosaic schedule in the final fraction of budget
                if getattr(self.config, 'close_mosaic', False) and not getattr(self, '_mosaic_closed', False):
                    close_ratio = getattr(self.config, 'close_mosaic_ratio', 0.15)
                    should_close = False
                    if budget_mode == "batch":
                        if batches_processed >= int(est_batches * (1.0 - close_ratio)):
                            should_close = True
                    elif elapsed >= time_limit * (1.0 - close_ratio):
                        should_close = True
                        
                    if should_close:
                        if hasattr(dataloader.dataset, 'mosaic_prob'):
                            dataloader.dataset.mosaic_prob = 0.0
                            self._mosaic_closed = True
                            print(f"\n[Close-Mosaic] Budget >= {int((1.0 - close_ratio)*100)}%: zeroed mosaic_prob to 0.0 for clean tail fine-tuning!")
                
                # Move to device first for GPU-accelerated operations
                images = images.to(self.device)
                
                # Multi-scale training jitter: randomly sample resolution every 8 batches
                if getattr(self.config, 'multiscale_training', False):
                    if batches_processed % 8 == 0:
                        self.cur_image_size = random.choice([512, 544, 576, 608, 640])
                    target_sz = getattr(self, 'cur_image_size', images.shape[2])
                    if target_sz != images.shape[2]:
                        scale_factor = float(target_sz) / float(images.shape[2])
                        images = F.interpolate(images, size=(target_sz, target_sz), mode='bilinear', align_corners=False)
                        for t in targets:
                            if t['boxes'].shape[0] > 0:
                                t['boxes'] = t['boxes'] * scale_factor
                
                # Forward pass
                predictions = self.model(images)
                
                # Compute targets and loss for each image in batch
                total_batch_loss = torch.tensor(0.0, device=self.device)
                batch_loss_dict = {'cls': 0.0, 'reg': 0.0, 'ctr': 0.0}
                
                # Compute points once per batch (shared across all images in batch)
                feature_sizes = [
                    (pred.shape[2], pred.shape[3])
                    for pred in predictions['cls_logits']
                ]
                points_per_level = generate_points(feature_sizes, FPN_STRIDES, self.device)
                all_points = torch.cat(points_per_level, dim=0)
                all_strides = torch.cat([
                    torch.full((pts.shape[0],), s, dtype=torch.float32, device=self.device)
                    for pts, s in zip(points_per_level, FPN_STRIDES)
                ])
                
                for img_idx in range(images.shape[0]):
                    gt_boxes = targets[img_idx]['boxes'].to(self.device)
                    gt_labels = targets[img_idx]['labels'].to(self.device)
                    
                    # Flatten predictions for this image
                    cls_logits = torch.cat([
                        p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1])
                        for p in predictions['cls_logits']
                    ], dim=0)
                    
                    bbox_pred = torch.cat([
                        p[img_idx].permute(1, 2, 0).reshape(-1, 4)
                        for p in predictions['bbox_pred']
                    ], dim=0)
                    
                    if 'bbox_dist' in predictions:
                        bbox_dist = torch.cat([
                            p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1])
                            for p in predictions['bbox_dist']
                        ], dim=0)
                    else:
                        bbox_dist = None
                    
                    centerness = torch.cat([
                        p[img_idx].permute(1, 2, 0).reshape(-1, 1)
                        for p in predictions['centerness']
                    ], dim=0)
                    
                    pred_boxes = decode_boxes(all_points, bbox_pred)
                    
                    # Assign targets (TAL vs FCOS/ATSS)
                    if isinstance(self.target_assigner, TaskAlignedAssigner):
                        target_scores, target_boxes, pos_mask = self.target_assigner.assign(
                            cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, gt_boxes, gt_labels
                        )
                        cls_targets = target_scores
                        ctr_targets = None
                    else:
                        cls_targets, reg_targets, ctr_targets = self.target_assigner.assign(
                            points_per_level, gt_boxes, gt_labels
                        )
                        pos_mask = cls_targets > 0
                        if pos_mask.sum() > 0:
                            target_boxes = decode_boxes(all_points, reg_targets)
                        else:
                            target_boxes = reg_targets
                    
                    if bbox_dist is not None:
                        target_dist = torch.stack([
                            (all_points[:, 0] - target_boxes[:, 0]) / all_strides,
                            (all_points[:, 1] - target_boxes[:, 1]) / all_strides,
                            (target_boxes[:, 2] - all_points[:, 0]) / all_strides,
                            (target_boxes[:, 3] - all_points[:, 1]) / all_strides,
                        ], dim=1)
                    else:
                        target_dist = None
                    
                    # Compute loss
                    loss_dict = self.criterion(
                        cls_logits, pred_boxes, centerness,
                        cls_targets, target_boxes, ctr_targets,
                        bbox_dist=bbox_dist, target_dist=target_dist,
                    )
                    
                    # Optional Distillation Loss from Teacher Cache
                    if self.kd_loss_fn is not None and 'teacher_boxes' in targets[img_idx]:
                        t_boxes = targets[img_idx]['teacher_boxes'].to(self.device)
                        t_scores = targets[img_idx]['teacher_scores'].to(self.device)
                        t_labels = targets[img_idx]['teacher_labels'].to(self.device)
                        
                        if t_boxes.shape[0] > 0 and isinstance(self.target_assigner, TaskAlignedAssigner):
                            # Assign teacher targets to student FPN predictions
                            _, assigned_t_boxes, kd_fg_mask = self.target_assigner.assign(
                                cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, t_boxes, t_labels
                            )
                            # Get teacher confidence for each assigned foreground anchor
                            # Note: target_assigner assigns each anchor to the best-matching teacher box
                            # To weight each anchor by teacher box confidence, match assigned_t_boxes to t_boxes
                            if kd_fg_mask.sum() > 0:
                                # Quick IoU or coordinate match to fetch teacher box score
                                diff = (assigned_t_boxes[kd_fg_mask].unsqueeze(1) - t_boxes.unsqueeze(0)).abs().sum(dim=-1)
                                best_t_idx = diff.argmin(dim=-1)
                                assigned_t_scores = torch.zeros(cls_logits.shape[0], device=self.device)
                                assigned_t_labels = torch.zeros(cls_logits.shape[0], dtype=torch.long, device=self.device)
                                assigned_t_scores[kd_fg_mask] = t_scores[best_t_idx]
                                assigned_t_labels[kd_fg_mask] = (t_labels[best_t_idx] - 1).clamp(min=0)  # 0-indexed for logits
                                
                                kd_dict = self.kd_loss_fn(
                                    pred_logits=cls_logits,
                                    pred_bboxes=pred_boxes,
                                    assigned_teacher_boxes=assigned_t_boxes,
                                    assigned_teacher_scores=assigned_t_scores,
                                    assigned_teacher_labels=assigned_t_labels,
                                    fg_mask=kd_fg_mask,
                                )
                                loss_dict['total'] = loss_dict['total'] + kd_dict['total']
                                if 'kd' not in batch_loss_dict:
                                    batch_loss_dict['kd'] = 0.0
                                batch_loss_dict['kd'] += kd_dict['total'].item() / images.shape[0]
                    
                    total_batch_loss = total_batch_loss + loss_dict['total'] / images.shape[0]
                    for k in batch_loss_dict:
                        batch_loss_dict[k] += loss_dict[k].item() / images.shape[0]
                
                # Backward pass
                self.optimizer.zero_grad()
                total_batch_loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip_norm
                )
                
                self.optimizer.step()
                self.scheduler.step()
                if self.ema is not None:
                    self.ema.update(self.model)
                self.global_step += 1
                batches_processed += 1
                
                loss_val = total_batch_loss.item()
                epoch_losses.append(loss_val)
                
                # Log
                if batches_processed % self.config.log_interval == 0:
                    elapsed = time.time() - start_time
                    interval_sec = time.time() - last_log_time
                    sec_per_batch = interval_sec / self.config.log_interval
                    last_log_time = time.time()
                    avg_loss = sum(epoch_losses[-self.config.log_interval:]) / min(len(epoch_losses), self.config.log_interval)
                    cur_lr = self.optimizer.param_groups[0]['lr']
                    print(f"  [{elapsed:5.1f}s | {sec_per_batch:.3f}s/b] batch {batches_processed:4d}/{est_batches} | "
                          f"lr: {cur_lr:.2e} | loss: {loss_val:.4f} | avg: {avg_loss:.4f} | "
                          f"cls: {batch_loss_dict['cls']:.4f} | "
                          f"reg: {batch_loss_dict['reg']:.4f} | "
                          f"ctr: {batch_loss_dict['ctr']:.4f}")
            
            # Check if budget is reached
            if budget_mode == "batch":
                if batches_processed >= batch_budget:
                    break
            elif time.time() - start_time >= time_limit:
                break
            
            self.epoch += 1
        
        # Run summary
        elapsed = time.time() - start_time
        avg_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        
        run_metrics = {
            'run_id': len(self.run_history) + 1,
            'epoch': self.epoch,
            'global_step': self.global_step,
            'batches': batches_processed,
            'duration_seconds': elapsed,
            'avg_loss': avg_loss,
            'final_loss': epoch_losses[-1] if epoch_losses else 0,
            'lr': self.optimizer.param_groups[0]['lr'],
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        
        self.run_history.append(run_metrics)
        
        print(f"\n{'='*60}")
        print(f"Run Complete | Batches: {batches_processed} | Avg Loss: {avg_loss:.4f}")
        print(f"{'='*60}")
        
        return run_metrics
    
    @torch.no_grad()
    def compute_val_loss(self, val_dataloader, max_batches: int = 50) -> float:
        """
        Compute true validation loss in evaluation mode across val_dataloader.
        """
        eval_model = self.get_eval_model()
        eval_model.eval()
        val_losses = []
        
        feature_sizes = None
        all_points = None
        
        for idx, (images, targets) in enumerate(val_dataloader):
            if max_batches and idx >= max_batches:
                break
            images = images.to(self.device)
            predictions = eval_model(images)
            
            if feature_sizes is None:
                feature_sizes = [(p.shape[2], p.shape[3]) for p in predictions['cls_logits']]
                points_per_level = generate_points(feature_sizes, eval_model.strides, self.device)
                all_points = torch.cat(points_per_level, dim=0)
                all_strides = torch.cat([
                    torch.full((pts.shape[0],), s, dtype=torch.float32, device=self.device)
                    for pts, s in zip(points_per_level, eval_model.strides)
                ])
            
            total_batch_loss = 0.0
            for img_idx in range(images.shape[0]):
                gt_boxes = targets[img_idx]['boxes'].to(self.device)
                gt_labels = targets[img_idx]['labels'].to(self.device)
                
                # Flatten predictions for this image
                cls_logits = torch.cat([
                    p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1])
                    for p in predictions['cls_logits']
                ], dim=0)
                
                bbox_pred = torch.cat([
                    p[img_idx].permute(1, 2, 0).reshape(-1, 4)
                    for p in predictions['bbox_pred']
                ], dim=0)
                
                if 'bbox_dist' in predictions:
                    bbox_dist = torch.cat([
                        p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1])
                        for p in predictions['bbox_dist']
                    ], dim=0)
                else:
                    bbox_dist = None
                
                centerness = torch.cat([
                    p[img_idx].permute(1, 2, 0).reshape(-1, 1)
                    for p in predictions['centerness']
                ], dim=0)
                
                pred_boxes = decode_boxes(all_points, bbox_pred)
                
                # Assign targets (TAL vs FCOS/ATSS)
                if isinstance(self.target_assigner, TaskAlignedAssigner):
                    target_scores, target_boxes, pos_mask = self.target_assigner.assign(
                        cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, gt_boxes, gt_labels
                    )
                    cls_targets = target_scores
                    ctr_targets = None
                else:
                    cls_targets, reg_targets, ctr_targets = self.target_assigner.assign(
                        points_per_level, gt_boxes, gt_labels
                    )
                    pos_mask = cls_targets > 0
                    if pos_mask.sum() > 0:
                        target_boxes = decode_boxes(all_points, reg_targets)
                    else:
                        target_boxes = reg_targets
                
                if bbox_dist is not None:
                    target_dist = torch.stack([
                        (all_points[:, 0] - target_boxes[:, 0]) / all_strides,
                        (all_points[:, 1] - target_boxes[:, 1]) / all_strides,
                        (target_boxes[:, 2] - all_points[:, 0]) / all_strides,
                        (target_boxes[:, 3] - all_points[:, 1]) / all_strides,
                    ], dim=1)
                else:
                    target_dist = None
                
                loss_dict = self.criterion(
                    cls_logits, pred_boxes, centerness,
                    cls_targets, target_boxes, ctr_targets,
                    bbox_dist=bbox_dist, target_dist=target_dist,
                )
                total_batch_loss += loss_dict['total'].item() / images.shape[0]
            val_losses.append(total_batch_loss)
            
        return float(sum(val_losses) / max(len(val_losses), 1))
    
    def save_checkpoint(self, path: str = None, metrics: dict = None):
        """Save training checkpoint."""
        if path is None:
            path = str(Path(self.config.checkpoint_dir) / "novadet_latest.pt")
        
        self.model.save_checkpoint(
            path,
            optimizer=self.optimizer,
            epoch=self.epoch,
            metrics=metrics,
        )
        print(f"💾 Checkpoint saved: {path}")
    
    def load_checkpoint(self, path: str):
        """Resume from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.epoch = checkpoint.get('epoch', 0)
        metrics = checkpoint.get('metrics', {})
        self.best_map = metrics.get('mAP', 0.0)
        
        print(f"📂 Resumed from epoch {self.epoch}, best mAP: {self.best_map:.4f}")
    
    def save_run_history(self):
        """Save run history to JSON for plotting."""
        history_path = str(BENCHMARK_FILE)
        
        # Load existing history
        existing = []
        if Path(history_path).exists():
            with open(history_path) as f:
                existing = json.load(f)
        
        # Merge (avoid duplicates by run_id)
        existing_ids = {r.get('run_id') for r in existing}
        for run in self.run_history:
            if run['run_id'] not in existing_ids:
                existing.append(run)
        
        with open(history_path, 'w') as f:
            json.dump(existing, f, indent=2)
