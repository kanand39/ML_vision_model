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
        
        # Batched NMS (class-aware)
        keep = torchvision.ops.batched_nms(all_boxes, all_scores, all_labels, nms_threshold)
        
        # Keep top-K
        keep = keep[:max_detections]
        
        results.append({
            'boxes': all_boxes[keep],
            'scores': all_scores[keep],
            'labels': all_labels[keep],
        })
    
    return results
