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


def compute_ap_11point(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    Compute Average Precision using 11-point interpolation (official PASCAL VOC 2007 metric).
    Evaluates maximum precision at recall levels [0.0, 0.1, 0.2, ..., 1.0].
    """
    ap = 0.0
    for t in np.arange(0.0, 1.1, 0.1):
        if np.sum(recall >= t) == 0:
            p = 0.0
        else:
            p = np.max(precision[recall >= t])
        ap += p / 11.0
    return float(ap)


def compute_ap_continuous(recall: np.ndarray, precision: np.ndarray) -> float:
    """
    Compute Average Precision using continuous/all-point interpolation (VOC2010+ / COCO style).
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


def compute_ap(recall: np.ndarray, precision: np.ndarray, use_07_metric: bool = True) -> float:
    """
    Compute Average Precision.
    
    Args:
        recall: Recall values (sorted ascending)
        precision: Precision values
        use_07_metric: If True, uses official 11-point interpolation (VOC2007);
                       if False, uses continuous all-point interpolation (VOC2010+).
    """
    if use_07_metric:
        return compute_ap_11point(recall, precision)
    return compute_ap_continuous(recall, precision)


class Evaluator:
    """
    VOC-style mAP evaluator for object detection.
    
    Args:
        num_classes: Number of object classes (default: 20)
        iou_threshold: IoU threshold for matching (default: 0.5)
        device: Evaluation device
        use_07_metric: Whether to use official VOC2007 11-point interpolation (default: True)
    """
    
    def __init__(
        self,
        num_classes: int = 20,
        iou_threshold: float = 0.5,
        score_threshold: float = 0.05,
        nms_threshold: float = 0.5,
        device: str = None,
        centerness_power: float = 0.25,
        use_07_metric: bool = True,
        nms_mode: str = "hard",
        soft_nms_sigma: float = 0.5,
        soft_nms_min_score: float = 0.001,
    ):
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.device = torch.device(device or get_device())
        self.class_names = VOC_CLASSES
        self.centerness_power = centerness_power
        self.use_07_metric = use_07_metric
        self.nms_mode = nms_mode
        self.soft_nms_sigma = soft_nms_sigma
        self.soft_nms_min_score = soft_nms_min_score
    
    @torch.no_grad()
    def evaluate(self, model, dataloader, max_batches: int = None) -> dict:
        """
        Run full evaluation on a dataset conforming to the PASCAL VOC protocol.
        
        Args:
            model: NovaDet model
            dataloader: Validation/Test DataLoader
            max_batches: Limit evaluation for quick checks
        
        Returns:
            Dict with mAP, mAP_11point, mAP_continuous, per-class AP, FPS, etc.
        """
        model.eval()
        model.to(self.device)
        
        # Warm up device
        warmup_x = torch.zeros((1, 3, 512, 512), device=self.device)
        try:
            _ = model(warmup_x)
            if self.device.type == 'mps':
                torch.mps.synchronize()
            elif self.device.type == 'cuda':
                torch.cuda.synchronize()
        except Exception:
            pass
        
        # Collect all predictions and ground truths
        all_predictions = defaultdict(list)  # class_id → [(score, is_tp)]
        all_num_gt = defaultdict(int)         # class_id → count (excluding difficult)
        
        total_images = 0
        total_time = 0.0
        
        for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="Evaluating")):
            if max_batches and batch_idx >= max_batches:
                break
            
            images = images.to(self.device)
            image_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
            
            # Synchronized inference timing
            if self.device.type == 'mps':
                torch.mps.synchronize()
            elif self.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            
            detections = model.predict(
                images,
                image_sizes=image_sizes,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                centerness_power=self.centerness_power,
                nms_mode=self.nms_mode,
                soft_nms_sigma=self.soft_nms_sigma,
                soft_nms_min_score=self.soft_nms_min_score,
            )
            
            if self.device.type == 'mps':
                torch.mps.synchronize()
            elif self.device.type == 'cuda':
                torch.cuda.synchronize()
            total_time += time.perf_counter() - start
            total_images += images.shape[0]
            
            # Match predictions to ground truth
            for img_idx in range(images.shape[0]):
                det = detections[img_idx]
                gt_boxes = targets[img_idx]['boxes'].to(self.device)
                gt_labels = targets[img_idx]['labels'].to(self.device)
                gt_diff = targets[img_idx].get('difficult', None)
                if gt_diff is not None:
                    gt_diff = gt_diff.to(self.device)
                    is_difficult = (gt_diff == 1)
                else:
                    is_difficult = torch.zeros(gt_boxes.shape[0], dtype=torch.bool, device=self.device)
                
                # Count non-difficult GT per class
                for cls_idx in range(1, self.num_classes + 1):
                    class_mask = (gt_labels == cls_idx)
                    num_valid_gt = (class_mask & (~is_difficult)).sum().item()
                    all_num_gt[cls_idx] += num_valid_gt
                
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
                    class_mask = (gt_labels == d_label)
                    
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
                        
                        # Official VOC protocol for difficult boxes:
                        # Detections matching difficult boxes are ignored (neither TP nor FP).
                        if is_difficult[best_gt_global]:
                            if not gt_matched[best_gt_global]:
                                gt_matched[best_gt_global] = True
                                # Ignored detection - do not count as TP or FP
                            else:
                                # Duplicate match to already matched difficult box counts as FP
                                all_predictions[d_label].append((d_score, False))
                        else:
                            if not gt_matched[best_gt_global]:
                                gt_matched[best_gt_global] = True
                                all_predictions[d_label].append((d_score, True))
                            else:
                                # Duplicate match counts as FP
                                all_predictions[d_label].append((d_score, False))
                    else:
                        all_predictions[d_label].append((d_score, False))
        
        # Compute per-class AP (both 11-point and continuous)
        per_class_ap_11p = {}
        per_class_ap_cont = {}
        for cls_idx in range(1, self.num_classes + 1):
            preds = all_predictions.get(cls_idx, [])
            num_gt = all_num_gt.get(cls_idx, 0)
            
            if num_gt == 0 or len(preds) == 0:
                per_class_ap_11p[cls_idx] = 0.0
                per_class_ap_cont[cls_idx] = 0.0
                continue
            
            # Sort by score descending
            preds.sort(key=lambda x: x[0], reverse=True)
            
            tp = np.array([int(p[1]) for p in preds])
            fp = 1 - tp
            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            recall = tp_cumsum / num_gt
            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            
            per_class_ap_11p[cls_idx] = compute_ap_11point(recall, precision)
            per_class_ap_cont[cls_idx] = compute_ap_continuous(recall, precision)
        
        # Compute mAPs
        mAP_11p = float(np.mean(list(per_class_ap_11p.values())))
        mAP_cont = float(np.mean(list(per_class_ap_cont.values())))
        headline_mAP = mAP_11p if self.use_07_metric else mAP_cont
        
        # FPS
        fps = total_images / max(total_time, 1e-7)
        
        # Per-class results summary
        class_results = {}
        for cls_idx in range(1, self.num_classes + 1):
            cls_name = self.class_names[cls_idx - 1] if cls_idx <= len(self.class_names) else f"class_{cls_idx}"
            class_results[cls_name] = {
                'AP': per_class_ap_11p[cls_idx],
                'AP_11p': per_class_ap_11p[cls_idx],
                'AP_cont': per_class_ap_cont[cls_idx],
                'num_gt': all_num_gt.get(cls_idx, 0),
                'num_det': len(all_predictions.get(cls_idx, [])),
            }
        
        results = {
            'mAP': headline_mAP,
            'mAP_11point': mAP_11p,
            'mAP_continuous': mAP_cont,
            'per_class': class_results,
            'fps': float(fps),
            'total_images': total_images,
            'eval_time': total_time,
        }
        
        # Print summary
        metric_name = "VOC2007 11-point" if self.use_07_metric else "Continuous"
        print(f"\n{'='*65}")
        print(f"Evaluation Results | mAP@{self.iou_threshold} ({metric_name}): {headline_mAP:.4f} | FPS: {fps:.1f}")
        print(f"  [Metric Breakdown] 11-point: {mAP_11p:.4f} | Continuous Area: {mAP_cont:.4f}")
        print(f"{'='*65}")
        for cls_name, info in sorted(class_results.items()):
            print(f"  {cls_name:15s} | 11p: {info['AP_11p']:.4f} | Cont: {info['AP_cont']:.4f} | GT: {info['num_gt']:4d} | Det: {info['num_det']:4d}")
        print(f"{'='*65}")
        
        return results
    
    def quick_eval(self, model, dataloader, num_batches: int = 10) -> dict:
        """Quick evaluation on a subset for iterative feedback."""
        return self.evaluate(model, dataloader, max_batches=num_batches)


class COCOEvaluator:
    """Official MS COCO evaluator (AP@[.50:.95], AP50, AP75, AP_S/M/L) via pycocotools."""

    def __init__(
        self,
        ann_file: str,
        score_threshold: float = 0.005,
        nms_threshold: float = 0.55,
        device: str = None,
        centerness_power: float = 0.0,
        max_detections: int = 100,
    ):
        self.ann_file = ann_file
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.device = torch.device(device or get_device())
        self.centerness_power = centerness_power
        self.max_detections = max_detections

    @torch.no_grad()
    def evaluate(self, model, dataloader, max_batches: int = None) -> dict:
        """Run model over COCO val loader and compute official pycocotools COCOeval metrics."""
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        from novadet.data.coco_dataset import CONTIGUOUS_TO_COCO_CAT_ID

        model.eval()
        coco_gt = COCO(self.ann_file)
        coco_results = []
        evaluated_img_ids = []
        total_images = 0
        total_time = 0.0

        for batch_idx, (images, targets) in enumerate(tqdm(dataloader, desc="COCO Evaluating")):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(self.device)
            batch_size = images.shape[0]
            h_in, w_in = images.shape[2], images.shape[3]
            image_sizes = [(h_in, w_in)] * batch_size

            t0 = time.time()
            predictions = model.predict(
                images,
                image_sizes=image_sizes,
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                max_detections=self.max_detections,
                centerness_power=self.centerness_power,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            elif self.device.type == "mps":
                torch.mps.synchronize()
            total_time += time.time() - t0
            total_images += batch_size

            for pred, target in zip(predictions, targets):
                img_id = int(target["image_id"])
                evaluated_img_ids.append(img_id)
                orig_h, orig_w = target.get("orig_size", (h_in, w_in))
                # get_val_transform uses aspect-preserving top-left letterbox scaling:
                # scale = min(w_in / orig_w, h_in / orig_h)
                lb_scale = min(float(w_in) / float(orig_w), float(h_in) / float(orig_h))
                inv_scale = 1.0 / max(lb_scale, 1e-9)

                boxes = pred["boxes"].detach().cpu().numpy()
                scores = pred["scores"].detach().cpu().numpy()
                labels = pred["labels"].detach().cpu().numpy()

                for box, score, label in zip(boxes, scores, labels):
                    x1 = float(box[0]) * inv_scale
                    y1 = float(box[1]) * inv_scale
                    bw = max(0.0, float(box[2] - box[0]) * inv_scale)
                    bh = max(0.0, float(box[3] - box[1]) * inv_scale)
                    # Model outputs 0-indexed class labels (0..79) -> contiguous 1..80 -> COCO cat_id
                    cat_id = CONTIGUOUS_TO_COCO_CAT_ID.get(int(label) + 1)
                    if cat_id is None or bw <= 0.0 or bh <= 0.0:
                        continue
                    coco_results.append(
                        {
                            "image_id": img_id,
                            "category_id": cat_id,
                            "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                            "score": round(float(score), 5),
                        }
                    )

        fps = total_images / max(total_time, 1e-6)
        if not coco_results:
            return {
                "AP": 0.0, "AP50": 0.0, "AP75": 0.0,
                "AP_S": 0.0, "AP_M": 0.0, "AP_L": 0.0,
                "AR100": 0.0, "fps": float(fps), "total_images": total_images,
            }

        coco_dt = coco_gt.loadRes(coco_results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = evaluated_img_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        return {
            "AP": float(stats[0]),
            "AP50": float(stats[1]),
            "AP75": float(stats[2]),
            "AP_S": float(stats[3]),
            "AP_M": float(stats[4]),
            "AP_L": float(stats[5]),
            "AR100": float(stats[8]),
            "fps": float(fps),
            "total_images": total_images,
        }
