"""
Cached Decoder Parameter Sweep on Clean Dev Set (VOC2007 val, 2,510 images).
Runs model forward pass ONCE, caches raw feature outputs in CPU memory,
then sweeps score_threshold, nms_threshold, and nms_mode in seconds.
"""

import sys
import time
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.postprocess import postprocess_detections
from novadet.engine.evaluator import compute_iou, compute_ap_11point, compute_ap_continuous
from config import VOC_CLASSES, get_device

def match_and_eval(detections_all, targets_all, num_classes=20, iou_threshold=0.5):
    all_predictions = defaultdict(list)
    all_num_gt = defaultdict(int)

    for img_idx in range(len(detections_all)):
        det = detections_all[img_idx]
        tgt = targets_all[img_idx]

        gt_boxes = tgt['boxes']
        gt_labels = tgt['labels']
        gt_diff = tgt.get('difficult', None)
        if gt_diff is not None:
            is_difficult = (gt_diff == 1)
        else:
            is_difficult = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)

        for cls_idx in range(1, num_classes + 1):
            class_mask = (gt_labels == cls_idx)
            all_num_gt[cls_idx] += (class_mask & (~is_difficult)).sum().item()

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

            class_mask = (gt_labels == d_label)
            if class_mask.sum() == 0:
                all_predictions[d_label].append((d_score, False))
                continue

            class_gt_boxes = gt_boxes[class_mask]
            class_gt_indices = class_mask.nonzero(as_tuple=True)[0]
            ious = compute_iou(d_box, class_gt_boxes).squeeze(0)

            if ious.max() >= iou_threshold:
                best_gt_local = ious.argmax()
                best_gt_global = class_gt_indices[best_gt_local]

                if is_difficult[best_gt_global]:
                    if not gt_matched[best_gt_global]:
                        gt_matched[best_gt_global] = True
                    else:
                        all_predictions[d_label].append((d_score, False))
                else:
                    if not gt_matched[best_gt_global]:
                        gt_matched[best_gt_global] = True
                        all_predictions[d_label].append((d_score, True))
                    else:
                        all_predictions[d_label].append((d_score, False))
            else:
                all_predictions[d_label].append((d_score, False))

    ap_11p = []
    ap_cont = []
    for cls_idx in range(1, num_classes + 1):
        preds = all_predictions.get(cls_idx, [])
        num_gt = all_num_gt.get(cls_idx, 0)
        if num_gt == 0 or len(preds) == 0:
            ap_11p.append(0.0)
            ap_cont.append(0.0)
            continue

        preds.sort(key=lambda x: x[0], reverse=True)
        tp = np.array([1 if p[1] else 0 for p in preds])
        fp = np.array([0 if p[1] else 1 for p in preds])
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / num_gt
        prec = cum_tp / (cum_tp + cum_fp)

        ap_11p.append(compute_ap_11point(rec, prec))
        ap_cont.append(compute_ap_continuous(rec, prec))

    return float(np.mean(ap_11p)), float(np.mean(ap_cont))


def main():
    device = torch.device(get_device())
    ckpt_path = PROJECT_ROOT / "checkpoints" / "novadet_v2_best.pt"
    print(f"\n{'='*75}")
    print(f"🚀 FAST CACHED DECODER GRID SWEEP (VOC2007 val, 2,510 images)")
    print(f"Device: {device} | Checkpoint: {ckpt_path.name}")
    print(f"{'='*75}\n")

    model, ckpt_meta = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()

    val_loader = create_val_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )

    print("Phase 1: Running single forward pass and caching raw logits...")
    t0 = time.time()
    cached_batches = []
    all_targets = []

    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Forward pass"):
            images = images.to(device)
            preds = model(images)
            # Store logits and preds on CPU to prevent GPU memory pressure
            cls_logits_cpu = [p.cpu() for p in preds['cls_logits']]
            bbox_pred_cpu = [p.cpu() for p in preds['bbox_pred']]
            img_sizes = [(images.shape[2], images.shape[3])] * images.shape[0]
            cached_batches.append((cls_logits_cpu, bbox_pred_cpu, img_sizes))

            for t in targets:
                all_targets.append({
                    'boxes': t['boxes'].cpu(),
                    'labels': t['labels'].cpu(),
                    'difficult': t.get('difficult', None).cpu() if t.get('difficult', None) is not None else None,
                })

    print(f"Cached {len(all_targets)} images in {time.time() - t0:.1f}s!\n")

    # Phase 2: Rapid sweep across decoder configurations
    scores = [0.035, 0.020, 0.010, 0.005, 0.002]
    nms_thresholds = [0.50, 0.55, 0.60, 0.65]
    modes = ["hard", "soft_gaussian"]

    results = []
    print(f"{'Score Thresh':<12} | {'NMS IoU':<10} | {'NMS Mode':<15} | {'11p mAP':<10} | {'Cont mAP':<10} | {'Time'}")
    print("-" * 75)

    for mode in modes:
        for nms_iou in nms_thresholds:
            for s_thresh in scores:
                t_dec = time.time()
                detections_all = []
                for cls_logits, bbox_pred, img_sizes in cached_batches:
                    dets = postprocess_detections(
                        cls_logits_list=cls_logits,
                        bbox_pred_list=bbox_pred,
                        centerness_list=None,
                        image_sizes=img_sizes,
                        strides=[8, 16, 32, 64, 128],
                        score_threshold=s_thresh,
                        nms_threshold=nms_iou,
                        max_detections=100,
                        centerness_power=0.0,
                        nms_mode=mode,
                        soft_nms_sigma=0.5,
                        soft_nms_min_score=0.001,
                    )
                    detections_all.extend(dets)

                m11p, mcont = match_and_eval(detections_all, all_targets)
                dt = time.time() - t_dec
                results.append((m11p, mcont, s_thresh, nms_iou, mode))
                print(f"{s_thresh:<12.4f} | {nms_iou:<10.2f} | {mode:<15} | {m11p*100:6.2f}%   | {mcont*100:6.2f}%   | {dt:4.1f}s")

    print("\n" + "="*75)
    results.sort(key=lambda x: x[0], reverse=True)
    best_11p = results[0]
    print(f"🏆 BEST 11-POINT mAP: {best_11p[0]*100:.2f}% (Cont: {best_11p[1]*100:.2f}%)")
    print(f"   Settings: score_threshold={best_11p[2]}, nms_threshold={best_11p[3]}, mode={best_11p[4]}")

    results.sort(key=lambda x: x[1], reverse=True)
    best_cont = results[0]
    print(f"\n🏆 BEST CONTINUOUS mAP: {best_cont[1]*100:.2f}% (11p: {best_cont[0]*100:.2f}%)")
    print(f"   Settings: score_threshold={best_cont[2]}, nms_threshold={best_cont[3]}, mode={best_cont[4]}")
    print("="*75 + "\n")

if __name__ == "__main__":
    main()

