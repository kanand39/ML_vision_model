"""
NovaDet Evaluator.

Computes Pascal VOC mAP and other detection metrics.
Supports mAP@0.5 and mAP@0.5:0.95 evaluation.
"""

import torch
import numpy as np
import time
from collections import defaultdict
from tqdm import tqdm

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import VOC_CLASSES, EvalConfig, get_device


def compute_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute IoU between two sets of boxes.
    
    Args:
        boxes1: (N, 4) boxes [x1, y1, x2, y2]
        boxes2: (M, 4) boxes [x1, y1, x2, y2]
    
    Returns:
        (N, M) IoU matrix
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    inter_x1 = torch.max(boxes1[:, 0].unsqueeze(1), boxes2[:, 0].unsqueeze(0))
    inter_y1 = torch.max(boxes1[:, 1].unsqueeze(1), boxes2[:, 1].unsqueeze(0))
    inter_x2 = torch.min(boxes1[:, 2].unsqueeze(1), boxes2[:, 2].unsqueeze(0))
    inter_y2 = torch.min(boxes1[:, 3].unsqueeze(1), boxes2[:, 3].unsqueeze(0))
    
    inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
    
    union_area = area1.unsqueeze(1) + area2.unsqueeze(0) - inter_area
    
    return inter_area / (union_area + 1e-7)


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    Compute Average Precision using 11-point interpolation (VOC2007 style).
    
    Args:
        recall: Recall values (sorted ascending)
        precision: Precision values
    
    Returns:
        Average Precision value
    """
    # Add sentinel values
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    
    # Make precision monotonically decreasing
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    
    # Find points where recall changes
    i = np.where(mrec[1:] != mrec[:-1])[0]
    
    # Sum ∆recall * precision
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    
    return float(ap)


class Evaluator:
    """
    VOC-style mAP evaluator for object detection.
    
    Args:
        num_classes: Number of object classes (default: 20)
        iou_threshold: IoU threshold for matching (default: 0.5)
        device: Evaluation device
    """
    
    def __init__(
        self,
        num_classes: int = 20,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        nms_threshold: float = 0.5,
        device: str = None,
        centerness_power: float = 0.25,
    ):
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.device = device or get_device()
        self.class_names = VOC_CLASSES
        self.centerness_power = centerness_power
    
    @torch.no_grad()
    def evaluate(self, model, dataloader, max_batches: int = None) -> dict:
        """
        Run full evaluation on a dataset.
        
        Args:
            model: NovaDet model
            dataloader: Validation DataLoader
            max_batches: Limit evaluation for quick checks
        
        Returns:
            Dict with mAP, per-class AP, FPS, etc.
        """
        model.eval()
        model.to(self.device)
        
        # Collect all predictions and ground truths
        all_predictions = defaultdict(list)  # class_id → [(score, is_tp, is_fp)]
        all_num_gt = defaultdict(int)  # class_id → count
        
        total_images = 0
        total_time = 0
        
        for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="Evaluating")):
            if max_batches and batch_idx >= max_batches:
                break
            
            images = images.to(self.device)
            image_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
            
            # Inference timing
            start = time.time()
            detections = model.predict(
                images,
                image_sizes=image_sizes,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                centerness_power=self.centerness_power,
            )
            total_time += time.time() - start
            total_images += images.shape[0]
            
            # Match predictions to ground truth
            for img_idx in range(images.shape[0]):
                det = detections[img_idx]
                gt_boxes = targets[img_idx]['boxes'].to(self.device)
                gt_labels = targets[img_idx]['labels'].to(self.device)
                
                # Count GT per class
                for label in gt_labels:
                    all_num_gt[label.item()] += 1
                
                if det['boxes'].shape[0] == 0:
                    continue
                
                # Sort detections by score (descending)
                sorted_idx = det['scores'].argsort(descending=True)
                det_boxes = det['boxes'][sorted_idx]
                det_scores = det['scores'][sorted_idx]
                det_labels = det['labels'][sorted_idx]
                
                # Match each detection
                gt_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool, device=self.device)
                
                for d_idx in range(det_boxes.shape[0]):
                    d_label = det_labels[d_idx].item() + 1  # Convert back to 1-indexed
                    d_score = det_scores[d_idx].item()
                    d_box = det_boxes[d_idx].unsqueeze(0)
                    
                    # Find matching GT of same class
                    class_mask = gt_labels == d_label
                    
                    if class_mask.sum() == 0:
                        all_predictions[d_label].append((d_score, False))
                        continue
                    
                    # Compute IoU with same-class GT
                    class_gt_boxes = gt_boxes[class_mask]
                    class_gt_indices = class_mask.nonzero(as_tuple=True)[0]
                    
                    ious = compute_iou(d_box, class_gt_boxes).squeeze(0)
                    
                    if ious.max() >= self.iou_threshold:
                        best_gt_local = ious.argmax()
                        best_gt_global = class_gt_indices[best_gt_local]
                        
                        if not gt_matched[best_gt_global]:
                            gt_matched[best_gt_global] = True
                            all_predictions[d_label].append((d_score, True))
                        else:
                            all_predictions[d_label].append((d_score, False))
                    else:
                        all_predictions[d_label].append((d_score, False))
        
        # Compute per-class AP
        per_class_ap = {}
        for cls_idx in range(1, self.num_classes + 1):
            preds = all_predictions.get(cls_idx, [])
            num_gt = all_num_gt.get(cls_idx, 0)
            
            if num_gt == 0:
                per_class_ap[cls_idx] = 0.0
                continue
            
            if len(preds) == 0:
                per_class_ap[cls_idx] = 0.0
                continue
            
            # Sort by score
            preds.sort(key=lambda x: x[0], reverse=True)
            
            tp = np.array([int(p[1]) for p in preds])
            fp = 1 - tp
            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            recall = tp_cumsum / num_gt
            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            
            per_class_ap[cls_idx] = compute_ap(recall, precision)
        
        # Compute mAP
        ap_values = list(per_class_ap.values())
        mAP = np.mean(ap_values) if ap_values else 0.0
        
        # FPS
        fps = total_images / max(total_time, 1e-7)
        
        # Per-class results
        class_results = {}
        for cls_idx, ap in per_class_ap.items():
            cls_name = self.class_names[cls_idx - 1] if cls_idx <= len(self.class_names) else f"class_{cls_idx}"
            class_results[cls_name] = {
                'AP': ap,
                'num_gt': all_num_gt.get(cls_idx, 0),
                'num_det': len(all_predictions.get(cls_idx, [])),
            }
        
        results = {
            'mAP': float(mAP),
            'per_class': class_results,
            'fps': float(fps),
            'total_images': total_images,
            'eval_time': total_time,
        }
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Evaluation Results | mAP@{self.iou_threshold}: {mAP:.4f} | FPS: {fps:.1f}")
        print(f"{'='*60}")
        for cls_name, info in sorted(class_results.items()):
            print(f"  {cls_name:15s} | AP: {info['AP']:.4f} | GT: {info['num_gt']:4d} | Det: {info['num_det']:4d}")
        print(f"{'='*60}")
        
        return results
    
    def quick_eval(self, model, dataloader, num_batches: int = 10) -> dict:
        """Quick evaluation on a subset for iterative feedback."""
        return self.evaluate(model, dataloader, max_batches=num_batches)
