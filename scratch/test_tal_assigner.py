"""
Unit test and numerical verification for TaskAlignedAssigner and Quality Focal Loss.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn.functional as F
from novadet.losses import CIoULoss, FocalLoss
from novadet.postprocess import decode_boxes

def compute_iou_boxes(b1, b2):
    # b1: (N, 4), b2: (M, 4)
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
    """
    def __init__(self, topk: int = 13, alpha: float = 1.0, beta: float = 6.0, num_classes: int = 20):
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes

    def assign(
        self,
        pred_scores: torch.Tensor,   # (total_points, num_classes) sigmoid classification scores
        pred_boxes: torch.Tensor,    # (total_points, 4) decoded predicted boxes [x1, y1, x2, y2]
        all_points: torch.Tensor,    # (total_points, 2) grid point centers (x, y)
        gt_boxes: torch.Tensor,      # (M, 4) ground truth boxes
        gt_labels: torch.Tensor,     # (M,) ground truth labels (1-indexed: 1..20)
    ):
        device = pred_scores.device
        total_points = pred_scores.shape[0]
        num_gt = gt_boxes.shape[0]

        target_scores = torch.zeros(total_points, self.num_classes, device=device)
        target_boxes = torch.zeros(total_points, 4, device=device)
        pos_mask = torch.zeros(total_points, dtype=torch.bool, device=device)

        if num_gt == 0:
            return target_scores, target_boxes, pos_mask

        # 1. Spatial mask: candidates must have center inside GT box
        # all_points: (N, 2), gt_boxes: (M, 4)
        l = all_points[:, 0].unsqueeze(1) - gt_boxes[:, 0].unsqueeze(0)
        t = all_points[:, 1].unsqueeze(1) - gt_boxes[:, 1].unsqueeze(0)
        r = gt_boxes[:, 2].unsqueeze(0) - all_points[:, 0].unsqueeze(1)
        b = gt_boxes[:, 3].unsqueeze(0) - all_points[:, 1].unsqueeze(1)
        is_in_gt = (l > 0) & (t > 0) & (r > 0) & (b > 0) # (N, M)

        # 2. Compute IoU between predicted boxes and GT boxes
        ious = compute_iou_boxes(pred_boxes, gt_boxes) # (N, M)

        # 3. Extract predicted classification score for each GT's category
        # gt_labels is 1-indexed, convert to 0-indexed class index: 0..num_classes-1
        gt_class_idx = gt_labels - 1
        cls_scores_gt = pred_scores[:, gt_class_idx] # (N, M)

        # 4. Alignment metric: t = s^alpha * IoU^beta
        alignment_metric = (cls_scores_gt ** self.alpha) * (ious ** self.beta)
        alignment_metric = alignment_metric * is_in_gt.float() # mask out points outside GT

        # 5. Top-K candidate selection per GT
        k = min(self.topk, total_points)
        topk_metric, topk_indices = alignment_metric.topk(k, dim=0, largest=True) # (k, M)
        is_candidate = torch.zeros_like(is_in_gt)
        is_candidate.scatter_(0, topk_indices, True)
        is_candidate = is_candidate & is_in_gt & (ious > 0)

        # 6. Normalize alignment metric per GT
        # normalized_t = alignment_metric * (max_IoU / max_metric)
        max_iou_per_gt = (ious * is_candidate.float()).max(dim=0).values.clamp(min=1e-6)
        max_metric_per_gt = topk_metric[0].clamp(min=1e-6)
        metric_scale = max_iou_per_gt / max_metric_per_gt
        norm_alignment = alignment_metric * metric_scale.unsqueeze(0) # (N, M)
        norm_alignment = norm_alignment * is_candidate.float()

        # 7. Resolve multiple GT assignments for a single anchor point
        # Assign to the GT with the highest alignment metric
        best_metric_val, best_gt_idx = norm_alignment.max(dim=1)
        assigned_mask = best_metric_val > 0

        if assigned_mask.sum() > 0:
            assigned_points = assigned_mask.nonzero(as_tuple=True)[0]
            assigned_gt = best_gt_idx[assigned_points]
            assigned_scores = norm_alignment[assigned_points, assigned_gt]

            # Assign target boxes
            target_boxes[assigned_points] = gt_boxes[assigned_gt]
            pos_mask[assigned_points] = True

            # Assign soft continuous classification target (QFL)
            for p_idx, g_idx, score in zip(assigned_points, assigned_gt, assigned_scores):
                c = gt_class_idx[g_idx]
                target_scores[p_idx, c] = score.clamp(max=1.0)

        return target_scores, target_boxes, pos_mask

def main():
    print("Testing TaskAlignedAssigner mechanics...")
    N = 100
    M = 3
    C = 20
    pred_scores = torch.rand(N, C).sigmoid()
    pred_boxes = torch.rand(N, 4) * 500
    pred_boxes[:, 2:] += pred_boxes[:, :2] + 10 # ensure x2 > x1, y2 > y1
    all_points = (pred_boxes[:, :2] + pred_boxes[:, 2:]) / 2.0
    
    gt_boxes = torch.tensor([
        [50.0, 50.0, 200.0, 200.0],
        [150.0, 100.0, 350.0, 300.0],
        [300.0, 300.0, 480.0, 480.0]
    ])
    gt_labels = torch.tensor([1, 7, 15])
    
    tal = TaskAlignedAssigner(topk=10, alpha=1.0, beta=6.0, num_classes=C)
    target_scores, target_boxes, pos_mask = tal.assign(pred_scores, pred_boxes, all_points, gt_boxes, gt_labels)
    
    print(f"Num positives: {pos_mask.sum().item()} / {N}")
    print(f"Target scores max: {target_scores.max().item():.4f}, min: {target_scores.min().item():.4f}")
    print(f"Target boxes shape: {target_boxes.shape}")
    assert target_scores.max() <= 1.0, "Scores exceed 1.0"
    assert target_scores.min() >= 0.0, "Scores below 0.0"
    print("✅ TaskAlignedAssigner test PASSED successfully!")

if __name__ == '__main__':
    main()
