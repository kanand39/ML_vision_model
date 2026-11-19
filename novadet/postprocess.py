"""
NovaDet Post-Processing.

Decodes raw model outputs into final detection results:
- Decode FCOS-style (l, t, r, b) distances to (x1, y1, x2, y2) boxes
- Apply centerness-weighted confidence scoring
- Batched NMS for removing duplicate detections
- Top-K filtering for inference speed
"""

import torch
import torchvision


def generate_points(feature_sizes: list[tuple[int, int]], strides: list[int],
                    device: torch.device) -> list[torch.Tensor]:
    """
    Generate grid points (pixel centers) for each FPN level.
    
    Args:
        feature_sizes: [(H, W)] for each FPN level
        strides: Stride at each FPN level [8, 16, 32, 64, 128]
        device: Target device
    
    Returns:
        List of (Hi*Wi, 2) tensors with (x, y) coordinates per level
    """
    all_points = []
    for (h, w), stride in zip(feature_sizes, strides):
        shifts_x = torch.arange(0, w * stride, stride, dtype=torch.float32, device=device) + stride // 2
        shifts_y = torch.arange(0, h * stride, stride, dtype=torch.float32, device=device) + stride // 2
        shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
        points = torch.stack([shift_x.reshape(-1), shift_y.reshape(-1)], dim=1)
        all_points.append(points)
    return all_points


def decode_boxes(points: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    """
    Decode FCOS distances (l, t, r, b) to boxes (x1, y1, x2, y2).
    
    Args:
        points: (N, 2) pixel center coordinates (x, y)
        distances: (N, 4) distances [left, top, right, bottom]
    
    Returns:
        (N, 4) decoded boxes [x1, y1, x2, y2]
    """
    x1 = points[:, 0] - distances[:, 0]
    y1 = points[:, 1] - distances[:, 1]
    x2 = points[:, 0] + distances[:, 2]
    y2 = points[:, 1] + distances[:, 3]
    
    return torch.stack([x1, y1, x2, y2], dim=1)


def batched_soft_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    method: str = "gaussian",
    iou_threshold: float = 0.5,
    sigma: float = 0.5,
    min_score: float = 0.001,
    max_detections: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Class-aware Soft-NMS (Bodla et al., ICCV 2017).
    
    Rather than hard-deleting overlapping proposals, decays their confidence scores:
    - 'gaussian': s_i = s_i * exp(- iou^2 / sigma)
    - 'linear': s_i = s_i * (1 - iou) if iou >= iou_threshold else s_i
    
    Args:
        boxes: (N, 4) in [x1, y1, x2, y2]
        scores: (N,) confidence scores
        labels: (N,) class labels
        method: 'gaussian' or 'linear'
        iou_threshold: Threshold for linear decay
        sigma: Variance parameter for gaussian decay (typically 0.3 - 0.7)
        min_score: Filter out candidates decayed below this threshold
        max_detections: Maximum detections to return
        
    Returns:
        (keep_boxes, keep_scores, keep_labels)
    """
    if boxes.numel() == 0:
        return boxes, scores, labels

    unique_labels = torch.unique(labels)
    final_boxes = []
    final_scores = []
    final_labels = []

    for cls in unique_labels:
        cls_mask = labels == cls
        cls_boxes = boxes[cls_mask].clone()
        cls_scores = scores[cls_mask].clone()

        # Sort descending by score
        order = cls_scores.argsort(descending=True)
        cls_boxes = cls_boxes[order]
        cls_scores = cls_scores[order]

        selected_boxes = []
        selected_scores = []

        # Iterate through detections of this class
        while cls_boxes.shape[0] > 0 and len(selected_boxes) < max_detections:
            # Pick highest score
            b_top = cls_boxes[0:1]
            s_top = cls_scores[0]
            selected_boxes.append(b_top)
            selected_scores.append(s_top)

            if cls_boxes.shape[0] == 1:
                break

            # Compute IoU with remaining boxes
            remaining_boxes = cls_boxes[1:]
            remaining_scores = cls_scores[1:]

            area_top = (b_top[:, 2] - b_top[:, 0]) * (b_top[:, 3] - b_top[:, 1])
            area_rem = (remaining_boxes[:, 2] - remaining_boxes[:, 0]) * (remaining_boxes[:, 3] - remaining_boxes[:, 1])

            inter_x1 = torch.max(b_top[:, 0], remaining_boxes[:, 0])
            inter_y1 = torch.max(b_top[:, 1], remaining_boxes[:, 1])
            inter_x2 = torch.min(b_top[:, 2], remaining_boxes[:, 2])
            inter_y2 = torch.min(b_top[:, 3], remaining_boxes[:, 3])

            inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
            union_area = area_top + area_rem - inter_area
            ious = inter_area / (union_area + 1e-7)

            if method == "gaussian":
                weights = torch.exp(-(ious ** 2) / max(sigma, 1e-5))
                remaining_scores = remaining_scores * weights
            elif method == "linear":
                weights = torch.where(ious >= iou_threshold, 1.0 - ious, torch.ones_like(ious))
                remaining_scores = remaining_scores * weights
            else:
                raise ValueError(f"Unknown soft-NMS method: {method}")

            # Filter low scores
            valid_mask = remaining_scores > min_score
            if not valid_mask.any():
                break

            cls_boxes = remaining_boxes[valid_mask]
            cls_scores = remaining_scores[valid_mask]

            # Re-sort remaining by updated score
            new_order = cls_scores.argsort(descending=True)
            cls_boxes = cls_boxes[new_order]
            cls_scores = cls_scores[new_order]

        if len(selected_boxes) > 0:
            final_boxes.append(torch.cat(selected_boxes, dim=0))
            final_scores.append(torch.stack(selected_scores, dim=0))
            final_labels.append(torch.full((len(selected_scores),), cls.item(), dtype=labels.dtype, device=labels.device))

    if len(final_boxes) == 0:
        return (
            torch.zeros((0, 4), device=boxes.device),
            torch.zeros((0,), device=scores.device),
            torch.zeros((0,), dtype=torch.long, device=labels.device),
        )

    cat_boxes = torch.cat(final_boxes, dim=0)
    cat_scores = torch.cat(final_scores, dim=0)
    cat_labels = torch.cat(final_labels, dim=0)

    # Sort across all classes and truncate to max_detections
    final_order = cat_scores.argsort(descending=True)[:max_detections]
    return cat_boxes[final_order], cat_scores[final_order], cat_labels[final_order]


def postprocess_detections(
    cls_logits_list: list[torch.Tensor],
    bbox_pred_list: list[torch.Tensor],
    centerness_list: list[torch.Tensor] = None,
    image_sizes: list[tuple[int, int]] = None,
    strides: list[int] = None,
    score_threshold: float = 0.05,
    nms_threshold: float = 0.5,
    max_detections: int = 100,
    pre_nms_top_k: int = 1000,
    centerness_power: float = 0.25,
    nms_mode: str = "hard",
    soft_nms_sigma: float = 0.5,
    soft_nms_min_score: float = 0.001,
) -> list[dict[str, torch.Tensor]]:
    """
    Post-process model outputs into final detections.
    
    Args:
        cls_logits_list: Per-level cls logits [(B, C, Hi, Wi), ...]
        bbox_pred_list: Per-level box predictions [(B, 4, Hi, Wi), ...]
        centerness_list: Per-level centerness [(B, 1, Hi, Wi), ...]
        image_sizes: [(H, W)] original image sizes per batch item
        strides: FPN strides (default: [8, 16, 32, 64, 128])
        score_threshold: Minimum confidence for detection
        nms_threshold: IoU threshold for NMS
        max_detections: Maximum number of detections per image
        pre_nms_top_k: Max candidates before NMS
        centerness_power: Exponent for centerness weighting (default: 0.25, cls_power = 1 - centerness_power)
        nms_mode: "hard" (default torchvision batched_nms), "soft_gaussian", or "soft_linear"
        soft_nms_sigma: Variance parameter for gaussian soft-NMS (default: 0.5)
        soft_nms_min_score: Minimum post-decay score cutoff for soft-NMS
    
    Returns:
        List of dicts per image with 'boxes', 'scores', 'labels'
    """
    if strides is None:
        strides = [8, 16, 32, 64, 128]
    
    device = cls_logits_list[0].device
    batch_size = cls_logits_list[0].shape[0]
    num_classes = cls_logits_list[0].shape[1]
    
    # Get feature sizes and generate points
    feature_sizes = [(c.shape[2], c.shape[3]) for c in cls_logits_list]
    points_per_level = generate_points(feature_sizes, strides, device)
    
    results = []
    
    for batch_idx in range(batch_size):
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for level_idx in range(len(cls_logits_list)):
            # Get predictions for this level
            cls_logits = cls_logits_list[level_idx][batch_idx]  # (C, H, W)
            bbox_pred = bbox_pred_list[level_idx][batch_idx]    # (4, H, W)
            
            h, w = cls_logits.shape[1], cls_logits.shape[2]
            points = points_per_level[level_idx]  # (H*W, 2)
            
            # Reshape: (C, H, W) -> (H*W, C)
            cls_scores = cls_logits.permute(1, 2, 0).reshape(-1, num_classes).sigmoid()
            bbox_pred = bbox_pred.permute(1, 2, 0).reshape(-1, 4)
            
            # Calibrated centerness weighting (if centerness is enabled)
            if centerness_list is not None and centerness_power > 0:
                ctr_pred = centerness_list[level_idx][batch_idx]
                ctr_scores = ctr_pred.permute(1, 2, 0).reshape(-1).sigmoid()
                cls_power = 1.0 - centerness_power
                cls_scores = (cls_scores ** cls_power) * (ctr_scores.unsqueeze(1) ** centerness_power)
            
            # Pre-NMS top-K per level
            max_scores, _ = cls_scores.max(dim=1)
            if max_scores.shape[0] > pre_nms_top_k:
                topk_scores, topk_indices = max_scores.topk(pre_nms_top_k)
                cls_scores = cls_scores[topk_indices]
                bbox_pred = bbox_pred[topk_indices]
                points = points[topk_indices]
            
            # Decode boxes
            boxes = decode_boxes(points, bbox_pred)
            
            # Clamp to image boundaries
            if batch_idx < len(image_sizes):
                img_h, img_w = image_sizes[batch_idx]
                boxes[:, 0].clamp_(min=0, max=img_w)
                boxes[:, 1].clamp_(min=0, max=img_h)
                boxes[:, 2].clamp_(min=0, max=img_w)
                boxes[:, 3].clamp_(min=0, max=img_h)
            
            # Vectorized candidate selection across all classes (replaces 20-iteration Python loop)
            keep_mask = cls_scores > score_threshold
            box_indices, class_indices = torch.nonzero(keep_mask, as_tuple=True)
            if box_indices.numel() > 0:
                all_boxes.append(boxes[box_indices])
                all_scores.append(cls_scores[box_indices, class_indices])
                all_labels.append(class_indices)
        
        if len(all_boxes) == 0:
            results.append({
                'boxes': torch.zeros((0, 4), device=device),
                'scores': torch.zeros((0,), device=device),
                'labels': torch.zeros((0,), dtype=torch.long, device=device),
            })
            continue
        
        all_boxes = torch.cat(all_boxes, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        
        # NMS dispatch
        if nms_mode in ("soft_gaussian", "soft_linear"):
            method = "gaussian" if nms_mode == "soft_gaussian" else "linear"
            k_boxes, k_scores, k_labels = batched_soft_nms(
                all_boxes,
                all_scores,
                all_labels,
                method=method,
                iou_threshold=nms_threshold,
                sigma=soft_nms_sigma,
                min_score=soft_nms_min_score,
                max_detections=max_detections,
            )
            results.append({
                'boxes': k_boxes,
                'scores': k_scores,
                'labels': k_labels,
            })
        else:
            # Default: Batched hard NMS (class-aware)
            keep = torchvision.ops.batched_nms(all_boxes, all_scores, all_labels, nms_threshold)
            keep = keep[:max_detections]
            results.append({
                'boxes': all_boxes[keep],
                'scores': all_scores[keep],
                'labels': all_labels[keep],
            })
    
    return results
