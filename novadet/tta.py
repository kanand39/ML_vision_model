"""
NovaDet Test-Time Augmentation (TTA) Engine.

Applies multi-scale inference and horizontal flip augmentation, followed by
Weighted Box Fusion (WBF) or soft box voting to merge multi-view predictions.

Standard SOTA practice in YOLO, Co-DETR, DINO for peak benchmark reporting.
"""

import torch
import torch.nn.functional as F
import torchvision


def hflip_boxes(boxes: torch.Tensor, width: int) -> torch.Tensor:
    """Flip bounding boxes horizontally: x1_new = width - x2_old, x2_new = width - x1_old."""
    if boxes.numel() == 0:
        return boxes
    flipped = boxes.clone()
    flipped[:, 0] = width - boxes[:, 2]
    flipped[:, 2] = width - boxes[:, 0]
    return flipped


def weighted_box_fusion(
    boxes_list: list[torch.Tensor],
    scores_list: list[torch.Tensor],
    labels_list: list[torch.Tensor],
    iou_threshold: float = 0.55,
    score_threshold: float = 0.035,
    max_detections: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Weighted Box Fusion (WBF) across multi-scale/flipped predictions.
    Clusters overlapping boxes of the same class and computes score-weighted coordinate averages.
    """
    valid_boxes, valid_scores, valid_labels = [], [], []
    for b, s, l in zip(boxes_list, scores_list, labels_list):
        if b.numel() > 0:
            mask = s >= score_threshold
            if mask.any():
                valid_boxes.append(b[mask])
                valid_scores.append(s[mask])
                valid_labels.append(l[mask])

    if len(valid_boxes) == 0:
        device = boxes_list[0].device if len(boxes_list) > 0 else torch.device("cpu")
        return (
            torch.zeros((0, 4), device=device),
            torch.zeros((0,), device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
        )

    all_boxes = torch.cat(valid_boxes, dim=0)
    all_scores = torch.cat(valid_scores, dim=0)
    all_labels = torch.cat(valid_labels, dim=0)

    unique_labels = torch.unique(all_labels)
    fused_boxes = []
    fused_scores = []
    fused_labels = []

    for cls in unique_labels:
        cls_mask = all_labels == cls
        c_boxes = all_boxes[cls_mask]
        c_scores = all_scores[cls_mask]

        order = c_scores.argsort(descending=True)
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]

        used = torch.zeros(c_boxes.shape[0], dtype=torch.bool, device=c_boxes.device)

        for i in range(c_boxes.shape[0]):
            if used[i]:
                continue
            base_box = c_boxes[i:i+1]

            # Compute IoU with other unmerged boxes
            area_base = (base_box[:, 2] - base_box[:, 0]) * (base_box[:, 3] - base_box[:, 1])
            area_other = (c_boxes[:, 2] - c_boxes[:, 0]) * (c_boxes[:, 3] - c_boxes[:, 1])

            inter_x1 = torch.max(base_box[:, 0], c_boxes[:, 0])
            inter_y1 = torch.max(base_box[:, 1], c_boxes[:, 1])
            inter_x2 = torch.min(base_box[:, 2], c_boxes[:, 2])
            inter_y2 = torch.min(base_box[:, 3], c_boxes[:, 3])

            inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
            union_area = area_base + area_other - inter_area
            ious = inter_area / (union_area + 1e-7)

            cluster_mask = (ious >= iou_threshold) & (~used)
            cluster_mask[i] = True
            used[cluster_mask] = True

            cluster_boxes = c_boxes[cluster_mask]
            cluster_scores = c_scores[cluster_mask]

            # Weighted coordinate average
            total_score = cluster_scores.sum()
            avg_box = (cluster_boxes * cluster_scores.unsqueeze(1)).sum(dim=0) / max(total_score.item(), 1e-6)

            # Cluster confidence: scaled by model agreement
            num_models_tested = max(len(boxes_list), 1)
            cluster_conf = total_score / float(num_models_tested)

            fused_boxes.append(avg_box.unsqueeze(0))
            fused_scores.append(cluster_conf.unsqueeze(0))
            fused_labels.append(torch.tensor([cls.item()], dtype=torch.long, device=c_boxes.device))

    if len(fused_boxes) == 0:
        device = all_boxes.device
        return (
            torch.zeros((0, 4), device=device),
            torch.zeros((0,), device=device),
            torch.zeros((0,), dtype=torch.long, device=device),
        )

    cat_boxes = torch.cat(fused_boxes, dim=0)
    cat_scores = torch.cat(fused_scores, dim=0)
    cat_labels = torch.cat(fused_labels, dim=0)

    final_order = cat_scores.argsort(descending=True)[:max_detections]
    return cat_boxes[final_order], cat_scores[final_order], cat_labels[final_order]


class TTAModel(torch.nn.Module):
    """
    Wraps NovaDet model with Multi-Scale Flip Test-Time Augmentation (TTA).
    """
    def __init__(
        self,
        base_model: torch.nn.Module,
        scales: list[int] = (512, 576, 640),
        flips: bool = True,
        iou_threshold: float = 0.55,
        score_threshold: float = 0.035,
        nms_mode: str = "hard",
        soft_nms_sigma: float = 0.5,
    ):
        super().__init__()
        self.base_model = base_model
        self.scales = scales
        self.flips = flips
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.nms_mode = nms_mode
        self.soft_nms_sigma = soft_nms_sigma

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        image_sizes: list[tuple[int, int]] = None,
        score_threshold: float = None,
        nms_threshold: float = None,
        centerness_power: float = None,
        nms_mode: str = None,
        soft_nms_sigma: float = None,
        soft_nms_min_score: float = None,
        max_detections: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        """Run multi-scale flip inference on batch."""
        self.base_model.eval()
        B = images.shape[0]
        device = images.device

        if image_sizes is None:
            image_sizes = [(images.shape[2], images.shape[3])] * B

        batch_fused_results = []

        for b in range(B):
            single_img = images[b:b+1]  # (1, 3, H, W)
            orig_h, orig_w = image_sizes[b]

            candidate_boxes = []
            candidate_scores = []
            candidate_labels = []

            for sz in self.scales:
                # Jointly process original and horizontally flipped images in a single batch
                scaled_img = F.interpolate(single_img, size=(sz, sz), mode="bilinear", align_corners=False)
                if self.flips:
                    flipped_img = torch.flip(scaled_img, dims=[3])
                    input_pair = torch.cat([scaled_img, flipped_img], dim=0)
                    dets = self.base_model.predict(
                        input_pair,
                        image_sizes=[(sz, sz), (sz, sz)],
                        score_threshold=self.score_threshold,
                        nms_threshold=self.iou_threshold,
                        centerness_power=centerness_power,
                        nms_mode=self.nms_mode,
                        soft_nms_sigma=self.soft_nms_sigma,
                        max_detections=max_detections,
                    )
                    det_orig = dets[0]
                    det_flip = dets[1]
                else:
                    det_orig = self.base_model.predict(
                        scaled_img,
                        image_sizes=[(sz, sz)],
                        score_threshold=self.score_threshold,
                        nms_threshold=self.iou_threshold,
                        centerness_power=centerness_power,
                        nms_mode=self.nms_mode,
                        soft_nms_sigma=self.soft_nms_sigma,
                        max_detections=max_detections,
                    )[0]
                    det_flip = None

                if det_orig['boxes'].numel() > 0:
                    b_norm = det_orig['boxes'].clone()
                    b_norm[:, [0, 2]] *= (orig_w / float(sz))
                    b_norm[:, [1, 3]] *= (orig_h / float(sz))
                    candidate_boxes.append(b_norm.cpu())
                    candidate_scores.append(det_orig['scores'].cpu())
                    candidate_labels.append(det_orig['labels'].cpu())

                if det_flip is not None and det_flip['boxes'].numel() > 0:
                    unflipped = hflip_boxes(det_flip['boxes'], width=sz)
                    unflipped[:, [0, 2]] *= (orig_w / float(sz))
                    unflipped[:, [1, 3]] *= (orig_h / float(sz))
                    candidate_boxes.append(unflipped.cpu())
                    candidate_scores.append(det_flip['scores'].cpu())
                    candidate_labels.append(det_flip['labels'].cpu())

            # Merge via Weighted Box Fusion
            wbf_boxes, wbf_scores, wbf_labels = weighted_box_fusion(
                candidate_boxes,
                candidate_scores,
                candidate_labels,
                iou_threshold=self.iou_threshold,
                score_threshold=self.score_threshold,
                max_detections=max_detections,
            )

            # Clamp coordinates and place back on target device
            if wbf_boxes.numel() > 0:
                wbf_boxes[:, 0].clamp_(min=0, max=orig_w)
                wbf_boxes[:, 1].clamp_(min=0, max=orig_h)
                wbf_boxes[:, 2].clamp_(min=0, max=orig_w)
                wbf_boxes[:, 3].clamp_(min=0, max=orig_h)

            batch_fused_results.append({
                'boxes': wbf_boxes.to(device),
                'scores': wbf_scores.to(device),
                'labels': wbf_labels.to(device),
            })

        return batch_fused_results
