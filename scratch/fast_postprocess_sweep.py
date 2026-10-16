"""
Fast In-Memory Post-Processing Sweep on Champion Checkpoint Predictions.
Caches raw model forward outputs once, then sweeps postprocess_detections in seconds.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
from collections import defaultdict
import numpy as np
import torch

from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.postprocess import postprocess_detections
from novadet.engine.evaluator import compute_iou, compute_ap, VOC_CLASSES
from config import get_device


def main():
    device = get_device()
    print(f"Using device: {device}")

    model, ckpt = NovaDet.load_checkpoint('checkpoints/novadet_best.pt', device=device)
    model.eval()

    val_loader = create_val_dataloader(image_size=576, batch_size=8, num_workers=0)

    print("Step 1: Caching 50 batches of raw model forward predictions...")
    cached_batches = []
    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(val_loader):
            if batch_idx >= 50:
                break
            images = images.to(device)
            preds = model(images)
            # Move predictions and targets to CPU to free device memory
            cls_logits = [p.cpu() for p in preds['cls_logits']]
            bbox_pred = [p.cpu() for p in preds['bbox_pred']]
            centerness = [p.cpu() for p in preds['centerness']]
            img_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
            
            cpu_targets = []
            for t in targets:
                cpu_targets.append({
                    'boxes': t['boxes'].cpu(),
                    'labels': t['labels'].cpu()
                })
                
            cached_batches.append((cls_logits, bbox_pred, centerness, img_sizes, cpu_targets))

    print(f"Cached {len(cached_batches)} batches in {time.time() - t0:.1f}s!")

    def evaluate_cached(score_threshold: float, centerness_power: float, nms_threshold: float) -> float:
        all_predictions = defaultdict(list)
        all_num_gt = defaultdict(int)
        
        for cls_logits, bbox_pred, centerness, img_sizes, targets in cached_batches:
            detections = postprocess_detections(
                cls_logits_list=cls_logits,
                bbox_pred_list=bbox_pred,
                centerness_list=centerness,
                image_sizes=img_sizes,
                strides=[8, 16, 32, 64, 128],
                score_threshold=score_threshold,
                nms_threshold=nms_threshold,
                centerness_power=centerness_power,
                max_detections=100,
            )
            
            for img_idx in range(len(targets)):
                det = detections[img_idx]
                gt_boxes = targets[img_idx]['boxes']
                gt_labels = targets[img_idx]['labels']
                
                for label in gt_labels:
                    all_num_gt[label.item()] += 1
                    
                if det['boxes'].shape[0] == 0:
                    continue
                    
                sorted_idx = det['scores'].argsort(descending=True)
                det_boxes = det['boxes'][sorted_idx]
                det_scores = det['scores'][sorted_idx]
                det_labels = det['labels'][sorted_idx]
                
                gt_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
                for d_idx in range(det_boxes.shape[0]):
                    d_label = det_labels[d_idx].item() + 1
                    d_score = det_scores[d_idx].item()
                    d_box = det_boxes[d_idx].unsqueeze(0)
                    
                    class_mask = gt_labels == d_label
                    if class_mask.sum() == 0:
                        all_predictions[d_label].append((d_score, False))
                        continue
                        
                    class_gt_boxes = gt_boxes[class_mask]
                    class_gt_indices = class_mask.nonzero(as_tuple=True)[0]
                    ious = compute_iou(d_box, class_gt_boxes).squeeze(0)
                    
                    if ious.max() >= 0.5:
                        best_gt_local = ious.argmax()
                        best_gt_global = class_gt_indices[best_gt_local]
                        if not gt_matched[best_gt_global]:
                            gt_matched[best_gt_global] = True
                            all_predictions[d_label].append((d_score, True))
                        else:
                            all_predictions[d_label].append((d_score, False))
                    else:
                        all_predictions[d_label].append((d_score, False))
                        
        per_class_ap = {}
        for cls_idx in range(1, 21):
            num_gt = all_num_gt.get(cls_idx, 0)
            preds = all_predictions.get(cls_idx, [])
            if num_gt == 0:
                continue
            if len(preds) == 0:
                per_class_ap[cls_idx] = 0.0
                continue
                
            preds.sort(key=lambda x: x[0], reverse=True)
            tp = np.array([int(p[1]) for p in preds])
            fp = 1 - tp
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            recall = tp_cumsum / num_gt
            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            per_class_ap[cls_idx] = compute_ap(recall, precision)
            
        return float(np.mean(list(per_class_ap.values())))

    base_map = evaluate_cached(0.04, 0.28, 0.50)
    print(f"Step 2: Base mAP at th=0.04, cp=0.28, nms=0.50: {base_map:.6f}")

    best_map = base_map
    best_cfg = (0.04, 0.28, 0.50)

    th_list = [0.03, 0.035, 0.04, 0.045, 0.05, 0.055]
    cp_list = [0.22, 0.25, 0.28, 0.30, 0.32, 0.35]
    nms_list = [0.45, 0.50, 0.55]

    print(f"\nStep 3: Evaluating {len(th_list)*len(cp_list)*len(nms_list)} parameter combinations...")
    for th in th_list:
        for cp in cp_list:
            for nms in nms_list:
                if (th, cp, nms) == (0.04, 0.28, 0.50):
                    continue
                m = evaluate_cached(th, cp, nms)
                if m > best_map:
                    diff = (m - base_map) * 100
                    print(f"🌟 NEW BEST: mAP={m:.6f} ({diff:+.2f}%) at th={th}, cp={cp}, nms={nms}!")
                    best_map = m
                    best_cfg = (th, cp, nms)

    print("\n" + "="*60)
    print(f"SWEEP RESULT: Best mAP={best_map:.6f} (baseline: {base_map:.6f})")
    print(f"Optimal Configuration: score_thresh={best_cfg[0]}, ctr_power={best_cfg[1]}, nms_thresh={best_cfg[2]}")
    print("="*60)


if __name__ == '__main__':
    main()
