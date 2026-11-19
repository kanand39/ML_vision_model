"""
NovaDet Loss Functions.

Implements:
- Focal Loss: handles class imbalance in dense detection
- GIoU Loss: generalized intersection-over-union for box regression
- Combined Detection Loss: weighted sum of all losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class FocalLoss(nn.Module):
    """
    Focal Loss for dense object detection classification.
    
    Addresses class imbalance by down-weighting well-classified examples,
    focusing training on hard negatives.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor for positive class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'sum', class_weights: torch.Tensor = None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights.float())
        else:
            self.class_weights = None
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            pred: (N, num_classes) raw logits
            target: (N,) integer class labels (0-indexed, -1 for ignore)
                    OR (N, num_classes) binary/one-hot target matrix
        
        Returns:
            Scalar focal loss
        """
        if target.ndim == 2:
            p = torch.sigmoid(pred)
            ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
            # Quality Focal Loss: modulating factor is |y - p|^gamma
            focal_weight = torch.abs(target - p) ** self.gamma
            if self.alpha is not None:
                alpha_t = torch.where(target > 0, self.alpha, 1.0 - self.alpha)
                focal_weight = focal_weight * alpha_t
            loss = focal_weight * ce_loss
            if self.reduction == 'mean':
                return loss.mean()
            elif self.reduction == 'sum':
                return loss.sum()
            return loss
        
        num_classes = pred.shape[1]
        
        # Filter ignored samples
        valid_mask = target >= 0
        if valid_mask.sum() == 0:
            return pred.sum() * 0.0
        
        pred = pred[valid_mask]
        target = target[valid_mask]
        
        # Create one-hot encoding
        target_one_hot = torch.zeros_like(pred)
        target_one_hot.scatter_(1, target.unsqueeze(1), 1.0)
        
        # Compute focal loss
        p = torch.sigmoid(pred)
        ce_loss = F.binary_cross_entropy_with_logits(pred, target_one_hot, reduction='none')
        
        p_t = p * target_one_hot + (1 - p) * (1 - target_one_hot)
        if self.class_weights is not None:
            cw = self.class_weights.to(pred.device).unsqueeze(0)
            alpha_t = (self.alpha * cw) * target_one_hot + (1 - self.alpha) * (1 - target_one_hot)
        else:
            alpha_t = self.alpha * target_one_hot + (1 - self.alpha) * (1 - target_one_hot)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class GIoULoss(nn.Module):
    """
    Generalized Intersection over Union Loss for bounding box regression.
    
    GIoU = IoU - |C \\ (A ∪ B)| / |C|
    Loss = 1 - GIoU
    
    Provides better gradient signal than L1/L2, especially for non-overlapping boxes.
    
    Args:
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute GIoU loss.
        
        Args:
            pred: (N, 4) predicted boxes [x1, y1, x2, y2]
            target: (N, 4) target boxes [x1, y1, x2, y2]
        
        Returns:
            Scalar GIoU loss
        """
        if pred.shape[0] == 0:
            return pred.sum() * 0.0
        
        # Compute areas
        pred_area = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
        target_area = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
        
        # Intersection
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])
        
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        
        # Union
        union_area = pred_area + target_area - inter_area + 1e-7
        
        # IoU
        iou = inter_area / union_area
        
        # Enclosing box
        enclose_x1 = torch.min(pred[:, 0], target[:, 0])
        enclose_y1 = torch.min(pred[:, 1], target[:, 1])
        enclose_x2 = torch.max(pred[:, 2], target[:, 2])
        enclose_y2 = torch.max(pred[:, 3], target[:, 3])
        
        enclose_area = (enclose_x2 - enclose_x1).clamp(min=0) * (enclose_y2 - enclose_y1).clamp(min=0) + 1e-7
        
        # GIoU
        giou = iou - (enclose_area - union_area) / enclose_area
        loss = 1 - giou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class CIoULoss(nn.Module):
    """
    Complete Intersection over Union (CIoU) Loss for bounding box regression.
    
    Considers overlap area, normalized distance between center points,
    and aspect ratio consistency:
    
    CIoU = IoU - (rho^2(b, b_gt) / c^2) - alpha * v
    Loss = 1 - CIoU
    
    Args:
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute CIoU loss.
        
        Args:
            pred: (N, 4) predicted boxes [x1, y1, x2, y2]
            target: (N, 4) target boxes [x1, y1, x2, y2]
        
        Returns:
            Scalar CIoU loss
        """
        if pred.shape[0] == 0:
            return pred.sum() * 0.0
        
        # Centers
        cx_pred = (pred[:, 0] + pred[:, 2]) * 0.5
        cy_pred = (pred[:, 1] + pred[:, 3]) * 0.5
        cx_gt = (target[:, 0] + target[:, 2]) * 0.5
        cy_gt = (target[:, 1] + target[:, 3]) * 0.5
        rho2 = (cx_pred - cx_gt) ** 2 + (cy_pred - cy_gt) ** 2
        
        # Enclosing box diagonal squared
        enc_x1 = torch.min(pred[:, 0], target[:, 0])
        enc_y1 = torch.min(pred[:, 1], target[:, 1])
        enc_x2 = torch.max(pred[:, 2], target[:, 2])
        enc_y2 = torch.max(pred[:, 3], target[:, 3])
        c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7
        
        # Widths and heights
        w_pred = (pred[:, 2] - pred[:, 0]).clamp(min=1e-6)
        h_pred = (pred[:, 3] - pred[:, 1]).clamp(min=1e-6)
        w_gt = (target[:, 2] - target[:, 0]).clamp(min=1e-6)
        h_gt = (target[:, 3] - target[:, 1]).clamp(min=1e-6)
        
        # IoU
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])
        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        union = w_pred * h_pred + w_gt * h_gt - inter + 1e-7
        iou = inter / union
        
        # Aspect ratio consistency term
        v = (4.0 / (math.pi ** 2)) * torch.pow(torch.atan(w_gt / h_gt) - torch.atan(w_pred / h_pred), 2)
        with torch.no_grad():
            alpha = v / ((1.0 - iou) + v + 1e-7)
        
        ciou = iou - (rho2 / c2) - alpha * v
        loss = 1.0 - ciou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class EIoULoss(nn.Module):
    """
    Efficient IoU (EIoU) Loss for bounding box regression (Zhang et al., 2022).
    
    Decomposes the aspect ratio loss into the explicit difference between predicted
    width/height and target width/height, eliminating the gradient-fighting problem
    inherent in CIoU:
    
    EIoU = IoU - (rho^2(b, b_gt) / c^2) - (rho^2(w, w_gt) / C_w^2) - (rho^2(h, h_gt) / C_h^2)
    Loss = 1 - EIoU
    
    Args:
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape[0] == 0:
            return pred.sum() * 0.0
            
        cx_p = (pred[:, 0] + pred[:, 2]) * 0.5
        cy_p = (pred[:, 1] + pred[:, 3]) * 0.5
        cx_g = (target[:, 0] + target[:, 2]) * 0.5
        cy_g = (target[:, 1] + target[:, 3]) * 0.5
        
        w_p = (pred[:, 2] - pred[:, 0]).clamp(min=1e-6)
        h_p = (pred[:, 3] - pred[:, 1]).clamp(min=1e-6)
        w_g = (target[:, 2] - target[:, 0]).clamp(min=1e-6)
        h_g = (target[:, 3] - target[:, 1]).clamp(min=1e-6)
        
        # Intersection
        x1 = torch.max(pred[:, 0], target[:, 0])
        y1 = torch.max(pred[:, 1], target[:, 1])
        x2 = torch.min(pred[:, 2], target[:, 2])
        y2 = torch.min(pred[:, 3], target[:, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        union = w_p * h_p + w_g * h_g - inter + 1e-7
        iou = inter / union
        
        # Enclosing box
        enc_x1 = torch.min(pred[:, 0], target[:, 0])
        enc_y1 = torch.min(pred[:, 1], target[:, 1])
        enc_x2 = torch.max(pred[:, 2], target[:, 2])
        enc_y2 = torch.max(pred[:, 3], target[:, 3])
        cw = (enc_x2 - enc_x1).clamp(min=1e-6)
        ch = (enc_y2 - enc_y1).clamp(min=1e-6)
        c2 = cw ** 2 + ch ** 2 + 1e-7
        
        rho2 = (cx_p - cx_g) ** 2 + (cy_p - cy_g) ** 2
        rho_w2 = (w_p - w_g) ** 2
        rho_h2 = (h_p - h_g) ** 2
        
        eiou = iou - (rho2 / c2) - (rho_w2 / (cw ** 2 + 1e-7)) - (rho_h2 / (ch ** 2 + 1e-7))
        loss = 1.0 - eiou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class DIoULoss(nn.Module):
    """
    Distance-IoU (DIoU) Loss for bounding box regression.
    
    Considers overlap area and normalized distance between center points:
    DIoU = IoU - (rho^2(b, b_gt) / c^2)
    Loss = 1 - DIoU
    
    Args:
        reduction: Loss reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.shape[0] == 0:
            return pred.sum() * 0.0
        
        # Centers
        cx_pred = (pred[:, 0] + pred[:, 2]) * 0.5
        cy_pred = (pred[:, 1] + pred[:, 3]) * 0.5
        cx_gt = (target[:, 0] + target[:, 2]) * 0.5
        cy_gt = (target[:, 1] + target[:, 3]) * 0.5
        rho2 = (cx_pred - cx_gt) ** 2 + (cy_pred - cy_gt) ** 2
        
        # Enclosing box diagonal squared
        enc_x1 = torch.min(pred[:, 0], target[:, 0])
        enc_y1 = torch.min(pred[:, 1], target[:, 1])
        enc_x2 = torch.max(pred[:, 2], target[:, 2])
        enc_y2 = torch.max(pred[:, 3], target[:, 3])
        c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7
        
        # Widths and heights
        w_pred = (pred[:, 2] - pred[:, 0]).clamp(min=1e-6)
        h_pred = (pred[:, 3] - pred[:, 1]).clamp(min=1e-6)
        w_gt = (target[:, 2] - target[:, 0]).clamp(min=1e-6)
        h_gt = (target[:, 3] - target[:, 1]).clamp(min=1e-6)
        
        # IoU
        inter_x1 = torch.max(pred[:, 0], target[:, 0])
        inter_y1 = torch.max(pred[:, 1], target[:, 1])
        inter_x2 = torch.min(pred[:, 2], target[:, 2])
        inter_y2 = torch.min(pred[:, 3], target[:, 3])
        inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        union = w_pred * h_pred + w_gt * h_gt - inter + 1e-7
        iou = inter / union
        
        diou = iou - (rho2 / c2)
        loss = 1.0 - diou
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class DFLLoss(nn.Module):
    """
    Distribution Focal Loss (DFL) for bounding box boundary uncertainty modeling.
    Proposed in Generalized Focal Loss (Li et al., NeurIPS 2020).
    """
    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max
        
    def forward(self, pred_logits: torch.Tensor, target_dist: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            pred_logits: (N, 4, reg_max) or (N, 4*reg_max) raw distribution logits
            target_dist: (N, 4) target continuous distance in grid units
            weights: (N,) optional alignment / foreground weights
        """
        if pred_logits.ndim == 2:
            pred_logits = pred_logits.view(-1, 4, self.reg_max)
            
        target = target_dist.clamp(0, self.reg_max - 1.01)
        target_left = target.long()
        target_right = target_left + 1
        
        weight_left = target_right.float() - target
        weight_right = target - target_left.float()
        
        log_prob = F.log_softmax(pred_logits, dim=-1)
        loss_left = -log_prob.gather(-1, target_left.unsqueeze(-1)).squeeze(-1) * weight_left
        loss_right = -log_prob.gather(-1, target_right.unsqueeze(-1)).squeeze(-1) * weight_right
        
        dfl_loss = (loss_left + loss_right).sum(dim=-1)
        if weights is not None:
            return (dfl_loss * weights).sum() / weights.sum().clamp(min=1e-4)
        return dfl_loss.mean()


class CombinedDetectionLoss(nn.Module):
    """
    Combined loss for object detection: classification + regression + centerness.
    
    Total Loss = λ_cls * FocalLoss + λ_reg * (CIoULoss or DIoULoss or GIoULoss) + λ_ctr * CenternessLoss
    
    Args:
        num_classes: Number of object classes
        cls_weight: Weight for classification loss (default: 1.0)
        reg_weight: Weight for regression loss (default: 1.0)
        ctr_weight: Weight for centerness loss (default: 1.0)
        focal_alpha: Focal loss alpha (default: 0.25)
        focal_gamma: Focal loss gamma (default: 2.0)
        reg_loss_type: 'ciou', 'diou', or 'giou' (default: 'ciou')
        use_dfl: Whether to compute Distribution Focal Loss (default: False)
        dfl_weight: Weight for DFL regression loss (default: 0.5)
        reg_max: Number of discrete bins per coordinate for DFL (default: 16)
    """
    
    def __init__(
        self,
        num_classes: int = 20,
        cls_weight: float = 1.0,
        reg_weight: float = 1.0,
        ctr_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        reg_loss_type: str = 'ciou',
        use_quality_focal: bool = False,
        use_ctr_reg_weight: bool = False,
        class_weights: torch.Tensor = None,
        use_dfl: bool = False,
        dfl_weight: float = 0.5,
        reg_max: int = 16,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.ctr_weight = ctr_weight
        self.reg_loss_type = reg_loss_type
        self.use_quality_focal = use_quality_focal
        self.use_ctr_reg_weight = use_ctr_reg_weight
        self.use_dfl = use_dfl
        self.dfl_weight = dfl_weight
        if use_dfl:
            self.dfl_loss_fn = DFLLoss(reg_max=reg_max)
        
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction='sum', class_weights=class_weights)
        if reg_loss_type == 'ciou':
            self.reg_loss_fn = CIoULoss(reduction='sum')
            self.reg_loss_fn_none = CIoULoss(reduction='none')
        elif reg_loss_type == 'eiou':
            self.reg_loss_fn = EIoULoss(reduction='sum')
            self.reg_loss_fn_none = EIoULoss(reduction='none')
        elif reg_loss_type == 'diou':
            self.reg_loss_fn = DIoULoss(reduction='sum')
            self.reg_loss_fn_none = DIoULoss(reduction='none')
        else:
            self.reg_loss_fn = GIoULoss(reduction='sum')
            self.reg_loss_fn_none = GIoULoss(reduction='none')
        self.giou_loss = self.reg_loss_fn  # Backward compatibility
        self.centerness_loss = nn.BCEWithLogitsLoss(reduction='sum')
    
    def forward(
        self,
        cls_logits: torch.Tensor,
        bbox_pred: torch.Tensor,
        centerness: torch.Tensor,
        cls_targets: torch.Tensor,
        bbox_targets: torch.Tensor,
        centerness_targets: torch.Tensor,
        bbox_dist: torch.Tensor = None,
        target_dist: torch.Tensor = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute combined detection loss.
        
        Args:
            cls_logits: (N, num_classes) classification logits
            bbox_pred: (N, 4) predicted boxes [x1, y1, x2, y2]
            centerness: (N, 1) centerness logits
            cls_targets: (N,) class labels (-1 for ignore, 0 for background)
            bbox_targets: (N, 4) target boxes
            centerness_targets: (N,) centerness targets [0, 1]
            bbox_dist: (N, 4*reg_max) predicted distribution logits (optional)
            target_dist: (N, 4) target distances in grid units (optional)
        
        Returns:
            Dict with 'total', 'cls', 'reg', 'ctr' losses
        """
        # Handle 2D continuous targets (Task-Aligned Learning / Quality Focal Loss)
        if cls_targets.ndim == 2:
            pos_weights = cls_targets.max(dim=-1).values
            pos_mask = pos_weights > 0
            num_pos = max(pos_weights.sum().item(), 1.0)
            
            cls_loss = self.focal_loss(cls_logits, cls_targets) / num_pos
            
            if pos_mask.sum() > 0:
                fg_weights = pos_weights[pos_mask]
                per_box_loss = self.reg_loss_fn_none(bbox_pred[pos_mask], bbox_targets[pos_mask])
                reg_loss = (per_box_loss * fg_weights).sum() / fg_weights.sum().clamp(min=1e-4)
                
                # Distribution Focal Loss
                if self.use_dfl and bbox_dist is not None and target_dist is not None:
                    dfl_loss = self.dfl_loss_fn(bbox_dist[pos_mask], target_dist[pos_mask], fg_weights)
                    reg_loss = reg_loss + self.dfl_weight * dfl_loss
            else:
                reg_loss = bbox_pred.sum() * 0.0
                
            ctr_loss = torch.tensor(0.0, device=cls_logits.device)
            total_loss = self.cls_weight * cls_loss + self.reg_weight * reg_loss
            return {
                'total': total_loss,
                'cls': cls_loss.detach(),
                'reg': reg_loss.detach(),
                'ctr': ctr_loss.detach(),
            }
            
        # Standard 1D integer targets
        pos_mask = cls_targets > 0
        num_pos = max(pos_mask.sum().item(), 1)
        
        # Classification loss (on all valid samples: background is target 0, foreground is 1..num_classes)
        valid_mask = cls_targets >= 0
        if valid_mask.sum() > 0:
            target_valid = cls_targets[valid_mask]
            pred_valid = cls_logits[valid_mask]
            target_one_hot = torch.zeros_like(pred_valid)
            pos_valid = target_valid > 0
            if pos_valid.sum() > 0:
                pos_classes = target_valid[pos_valid] - 1
                if self.use_quality_focal and centerness_targets is not None:
                    # Soft centerness quality target: aligns classification score with localization quality
                    ctr_soft = centerness_targets[valid_mask][pos_valid].clamp(min=0.01, max=1.0)
                    target_one_hot[pos_valid, pos_classes] = ctr_soft
                else:
                    target_one_hot[pos_valid, pos_classes] = 1.0
            cls_loss = self.focal_loss(pred_valid, target_one_hot) / num_pos
        else:
            cls_loss = cls_logits.sum() * 0.0
        
        # Regression loss (only on positive samples)
        if pos_mask.sum() > 0:
            if self.use_ctr_reg_weight and centerness_targets is not None:
                pos_ctr = centerness_targets[pos_mask]
                ctr_sum = pos_ctr.sum().clamp(min=1e-4)
                per_box_loss = self.reg_loss_fn_none(bbox_pred[pos_mask], bbox_targets[pos_mask])
                reg_loss = (per_box_loss * pos_ctr).sum() / ctr_sum
            else:
                reg_loss = self.giou_loss(bbox_pred[pos_mask], bbox_targets[pos_mask]) / num_pos
        else:
            reg_loss = bbox_pred.sum() * 0.0
        
        # Centerness loss (only on positive samples)
        if pos_mask.sum() > 0:
            ctr_loss = self.centerness_loss(
                centerness[pos_mask].squeeze(-1),
                centerness_targets[pos_mask]
            ) / num_pos
        else:
            ctr_loss = centerness.sum() * 0.0
        
        total_loss = (
            self.cls_weight * cls_loss +
            self.reg_weight * reg_loss +
            self.ctr_weight * ctr_loss
        )
        
        return {
            'total': total_loss,
            'cls': cls_loss.detach(),
            'reg': reg_loss.detach(),
            'ctr': ctr_loss.detach(),
        }


class CrossBasinDistillationLoss(nn.Module):
    """
    Cross-Basin Distillation Loss: transfers 4-view 2-basin ensemble consensus into student.

    Combines:
    1. QFL-KD: Smooth Quality Focal Loss matching student sigmoid logits against teacher
       confidence-scaled continuous targets.
    2. CIoU-KD: Bounding box localization regression against teacher consensus boxes,
       weighted by teacher detection confidence.
    """

    def __init__(
        self,
        num_classes: int = 20,
        cls_weight: float = 0.5,
        reg_weight: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.gamma = gamma
        self.ciou_loss_none = CIoULoss(reduction='none')

    def forward(
        self,
        pred_logits: torch.Tensor,
        pred_bboxes: torch.Tensor,
        assigned_teacher_boxes: torch.Tensor,
        assigned_teacher_scores: torch.Tensor,
        assigned_teacher_labels: torch.Tensor,
        fg_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute distillation loss.

        Args:
            pred_logits: (N, num_classes) Student classification raw logits
            pred_bboxes: (N, 4) Student decoded bounding boxes [x1, y1, x2, y2]
            assigned_teacher_boxes: (N, 4) Matched teacher target boxes
            assigned_teacher_scores: (N,) Teacher detection confidence scores in [0, 1]
            assigned_teacher_labels: (N,) Teacher class labels (0 to num_classes-1)
            fg_mask: (N,) Boolean foreground mask

        Returns:
            Dict containing 'total', 'cls_kd', and 'reg_kd'
        """
        device = pred_logits.device
        N = pred_logits.shape[0]

        # 1. Soft Classification Distillation (QFL-KD)
        # Target matrix starts at 0.0 (soft negative background penalty)
        soft_targets = torch.zeros_like(pred_logits)
        num_fg = fg_mask.sum().item()

        if num_fg > 0:
            fg_idx = torch.where(fg_mask)[0]
            fg_labels = assigned_teacher_labels[fg_mask].long()
            fg_scores = assigned_teacher_scores[fg_mask].clamp(min=0.01, max=1.0)
            soft_targets[fg_idx, fg_labels] = fg_scores

            # Quality Focal Loss formulation: |target - sigmoid(logits)|^gamma * BCEWithLogits
            p = torch.sigmoid(pred_logits)
            focal_mod = torch.abs(soft_targets - p) ** self.gamma
            bce = F.binary_cross_entropy_with_logits(pred_logits, soft_targets, reduction='none')
            cls_kd = (focal_mod * bce).sum() / max(num_fg, 1)

            # 2. Regression Distillation (CIoU-KD on foreground anchors)
            ciou_per_box = self.ciou_loss_none(
                pred_bboxes[fg_mask],
                assigned_teacher_boxes[fg_mask],
            )
            reg_weights = assigned_teacher_scores[fg_mask]
            weight_sum = reg_weights.sum().clamp(min=1e-4)
            reg_kd = (ciou_per_box * reg_weights).sum() / weight_sum
        else:
            cls_kd = pred_logits.sum() * 0.0
            reg_kd = pred_bboxes.sum() * 0.0

        total = self.cls_weight * cls_kd + self.reg_weight * reg_kd
        return {
            'total': total,
            'cls_kd': cls_kd,
            'reg_kd': reg_kd,
        }

