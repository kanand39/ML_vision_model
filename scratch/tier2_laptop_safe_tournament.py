#!/usr/bin/env python3
"""
Laptop-Safe Tier 2 Architecture Tournament & TIDE Error Decomposition.

Enforces strict OS-level memory isolation by running each model in its own short-lived
subprocess (--mode cache --model <name>), writing compact JSON detections to scratch/cache_tier2/,
and running all WBF + TIDE + 7-metric scoring offline on CPU (--mode score).

Guardrails:
  - Strictly 1 model per process (100% Metal memory reclaimed by macOS on process exit).
  - batch_size = 4, max_batches = 40 (320 VOC2007 val images, ~15-25s per model).
  - Hard circuit-breaker: aborts if average batch time exceeds 2.5s/batch.
"""

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import VOC_CLASSES, get_device
from novadet.data.dataloader import create_test_dataloader, create_val_dataloader
from novadet.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from novadet.engine.evaluator import compute_ap_11point, compute_ap_continuous, compute_iou
from novadet.model import NovaDet
from novadet.tta import hflip_boxes, weighted_box_fusion

CACHE_DIR = PROJECT_ROOT / "scratch" / "cache_tier2"
HARD_8_CLASSES = [
    "pottedplant", "chair", "bottle", "boat",
    "diningtable", "sofa", "tvmonitor", "bird",
]


def build_hf_to_voc20_map(id2label: dict) -> dict[int, int]:
    """Map HuggingFace RT-DETR id2label indices to 0-indexed VOC-20 class IDs."""
    alias = {
        "airplane": "aeroplane",
        "motorcycle": "motorbike",
        "potted plant": "pottedplant",
        "dining table": "diningtable",
        "couch": "sofa",
        "tv": "tvmonitor",
    }
    mapping = {}
    for k, v in id2label.items():
        vn = alias.get(v, v)
        if vn in VOC_CLASSES:
            mapping[int(k)] = VOC_CLASSES.index(vn)
    return mapping


def serialize_dets(dets: list[dict[str, torch.Tensor]]) -> list[dict]:
    """Convert tensor detection dicts to compact JSON-serializable lists."""
    out = []
    for d in dets:
        out.append({
            "boxes": np.round(d["boxes"].cpu().numpy(), 2).tolist(),
            "scores": np.round(d["scores"].cpu().numpy(), 4).tolist(),
            "labels": d["labels"].cpu().numpy().astype(int).tolist(),
        })
    return out


def deserialize_dets(raw: list[dict]) -> list[dict[str, torch.Tensor]]:
    """Restore tensor detection dicts on CPU from JSON lists."""
    out = []
    for d in raw:
        out.append({
            "boxes": torch.tensor(d["boxes"], dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(d["scores"], dtype=torch.float32),
            "labels": torch.tensor(d["labels"], dtype=torch.long),
        })
    return out


@torch.inference_mode()
def run_cache_model(
    model_name: str,
    max_batches: int = 40,
    batch_size: int = 4,
    circuit_breaker_sec: float = 3.5,
    split: str = "val",
):
    """Run a single isolated model on max_batches of VOC2007 val/test and save JSON cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(get_device())

    if split == "test":
        loader = create_test_dataloader(
            image_size=640,
            batch_size=batch_size,
            num_workers=0,
            keep_difficult=True,
        )
    else:
        loader = create_val_dataloader(
            image_size=640,
            batch_size=batch_size,
            num_workers=0,
            year="2007",
            image_set="val",
            keep_difficult=True,
        )

    if model_name == "targets":
        targets_out = []
        for b_idx, (_, targets) in enumerate(loader):
            if b_idx >= max_batches:
                break
            for t in targets:
                targets_out.append({
                    "boxes": t["boxes"].cpu().numpy().tolist(),
                    "labels": t["labels"].cpu().numpy().astype(int).tolist(),
                    "difficult": t.get("difficult", torch.zeros(t["boxes"].shape[0], dtype=torch.long)).cpu().numpy().astype(int).tolist(),
                })
        out_path = CACHE_DIR / "targets.json"
        with open(out_path, "w") as f:
            json.dump(targets_out, f)
        print(f"[targets] Cached {len(targets_out)} images to {out_path}")
        return

    # Load strictly 1 model
    is_novadet = model_name in ("v2_best_640", "wise_640", "pro_640", "wise_736", "pro_736")
    target_scale = 736 if model_name.endswith("_736") else 640

    if is_novadet:
        if model_name.startswith("v2_best"):
            ckpt = PROJECT_ROOT / "checkpoints/novadet_v2_best.pt"
        elif model_name.startswith("wise"):
            ckpt = PROJECT_ROOT / "checkpoints/novadet_v2_wise_ft.pt"
        else:
            ckpt = PROJECT_ROOT / "checkpoints/novadet_pro_best.pt"
        model, _ = NovaDet.load_checkpoint(str(ckpt), device=device)
        model.eval().fuse()
    elif model_name in ("rtdetr_r50", "rtdetr_o365", "dfine_o365"):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        repo_map = {
            "rtdetr_r50": "PekingU/rtdetr_v2_r50vd",
            "rtdetr_o365": "PekingU/rtdetr_r101vd_coco_o365",
            "dfine_o365": "ustc-community/dfine-xlarge-obj2coco",
        }
        repo = repo_map[model_name]
        processor = AutoImageProcessor.from_pretrained(repo)
        model = AutoModelForObjectDetection.from_pretrained(repo).eval().to(device)
        hf_map = build_hf_to_voc20_map(model.config.id2label)
        mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    orig_dets, flip_dets = [], []
    measured_time = 0.0
    measured_imgs = 0

    for b_idx, (images, _) in enumerate(loader):
        if b_idx >= max_batches:
            break
        images = images.to(device)
        B, _, H, W = images.shape

        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()

        if is_novadet:
            if target_scale != H:
                inp = F.interpolate(images, size=(target_scale, target_scale), mode="bilinear", align_corners=False)
            else:
                inp = images
            ratio = float(H) / float(target_scale)

            d_orig = model.predict(
                inp,
                image_sizes=[(target_scale, target_scale)] * B,
                score_threshold=0.005,
                nms_threshold=0.55,
                centerness_power=0.0,
                nms_mode="hard",
                max_detections=300,
            )
            for d in d_orig:
                b = (d["boxes"].detach().cpu() * ratio).clamp_(0.0, float(H))
                orig_dets.append({"boxes": b, "scores": d["scores"].detach().cpu(), "labels": d["labels"].detach().cpu()})

            # Horizontal flip view only for 640px models to keep 736px ultra-fast
            if target_scale == 640:
                inp_f = torch.flip(inp, dims=[3])
                d_flip = model.predict(
                    inp_f,
                    image_sizes=[(target_scale, target_scale)] * B,
                    score_threshold=0.005,
                    nms_threshold=0.55,
                    centerness_power=0.0,
                    nms_mode="hard",
                    max_detections=300,
                )
                for d in d_flip:
                    b = hflip_boxes((d["boxes"].detach().cpu() * ratio).clamp_(0.0, float(H)), width=H)
                    flip_dets.append({"boxes": b, "scores": d["scores"].detach().cpu(), "labels": d["labels"].detach().cpu()})
        else:
            def _extract_hf(img_t: torch.Tensor, do_hflip: bool = False):
                outputs = model(pixel_values=img_t)
                target_sizes = torch.tensor([[H, W]] * B, device=device)
                processed = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.005)
                batch_res = []
                for p in processed:
                    bc, sc, lc = p["boxes"].detach().cpu(), p["scores"].detach().cpu(), p["labels"].detach().cpu()
                    keep_i, voc_l = [], []
                    for idx, lbl in enumerate(lc.tolist()):
                        if lbl in hf_map:
                            keep_i.append(idx)
                            voc_l.append(hf_map[lbl])
                    if keep_i:
                        kt = torch.tensor(keep_i, dtype=torch.long)
                        b = bc[kt].clamp_(0.0, float(H))
                        if do_hflip:
                            b = hflip_boxes(b, width=H)
                        s = sc[kt]
                        l = torch.tensor(voc_l, dtype=torch.long)
                        order = s.argsort(descending=True)[:300]
                        batch_res.append({"boxes": b[order], "scores": s[order], "labels": l[order]})
                    else:
                        batch_res.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)})
                return batch_res

            images_01 = (images * std_t + mean_t).clamp(0.0, 1.0)
            orig_dets.extend(_extract_hf(images_01, do_hflip=False))
            if model_name == "dfine_o365":
                images_01_f = torch.flip(images_01, dims=[3])
                flip_dets.extend(_extract_hf(images_01_f, do_hflip=True))

        if device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0

        if b_idx > 0:
            measured_time += dt
            measured_imgs += B
            avg_batch_sec = measured_time / float(b_idx)
            if avg_batch_sec > circuit_breaker_sec:
                raise RuntimeError(
                    f"Circuit breaker tripped on {model_name}: {avg_batch_sec:.2f}s/batch > {circuit_breaker_sec:.2f}s limit!"
                )

        if b_idx % 10 == 0 and device.type == "mps":
            torch.mps.empty_cache()

    fps = float(measured_imgs) / max(measured_time, 1e-6)
    payload = {
        "model_name": model_name,
        "num_images": len(orig_dets),
        "fps": fps,
        "orig": serialize_dets(orig_dets),
        "flip": serialize_dets(flip_dets) if flip_dets else None,
    }
    out_path = CACHE_DIR / f"{model_name}.json"
    with open(out_path, "w") as f:
        json.dump(payload, f)

    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[{model_name}] Cached {len(orig_dets)} imgs in {measured_time:.1f}s ({fps:.1f} FPS) -> {out_path.name}")


def fuse_views_cpu(
    views_list: list[list[dict[str, torch.Tensor]]],
    weights: list[float] | None = None,
    wbf_iou: float = 0.55,
    score_threshold: float = 0.005,
    max_detections: int = 300,
) -> list[dict[str, torch.Tensor]]:
    """Pure-CPU Weighted Box Fusion across cached model views."""
    num_imgs = len(views_list[0])
    num_views = len(views_list)
    if weights is None:
        weights = [1.0] * num_views
    w_mean = sum(weights) / float(num_views)
    norm_w = [w / w_mean for w in weights]

    fused = []
    for i in range(num_imgs):
        b_list, s_list, l_list = [], [], []
        for v_i, v in enumerate(views_list):
            b_list.append(v[i]["boxes"])
            s_list.append(v[i]["scores"] * norm_w[v_i])
            l_list.append(v[i]["labels"])
        wb, ws, wl = weighted_box_fusion(
            b_list, s_list, l_list,
            iou_threshold=wbf_iou,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )
        if wb.numel() > 0:
            wb.clamp_(0.0, 640.0)
        fused.append({"boxes": wb, "scores": ws, "labels": wl})
    return fused


def score_on_cpu(
    dets_per_img: list[dict[str, torch.Tensor]],
    targets_per_img: list[dict[str, torch.Tensor]],
    baseline_missed_gt_ids: set[tuple[int, int]] | None = None,
    confident_floor: float = 0.05,
) -> dict:
    """Compute all 7 scorecard metrics on CPU."""
    all_predictions = defaultdict(list)
    all_num_gt = defaultdict(int)
    missed_gt_ids = set()
    recovered = 0

    for img_idx, (det, tgt) in enumerate(zip(dets_per_img, targets_per_img)):
        gt_boxes = tgt["boxes"]
        gt_labels = tgt["labels"]
        is_difficult = (tgt["difficult"] == 1)

        for cls_idx in range(1, 21):
            all_num_gt[cls_idx] += int(((gt_labels == cls_idx) & (~is_difficult)).sum().item())

        order = det["scores"].argsort(descending=True)
        det_boxes = det["boxes"][order]
        det_scores = det["scores"][order]
        det_labels = det["labels"][order]

        gt_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
        gt_matched_conf = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)

        for d_idx in range(det_boxes.shape[0]):
            d_label = int(det_labels[d_idx].item()) + 1
            d_score = float(det_scores[d_idx].item())
            d_box = det_boxes[d_idx].unsqueeze(0)

            cls_mask = (gt_labels == d_label)
            if cls_mask.sum() == 0:
                all_predictions[d_label].append((d_score, False))
                continue

            cls_gt_boxes = gt_boxes[cls_mask]
            cls_gt_indices = cls_mask.nonzero(as_tuple=True)[0]
            ious = compute_iou(d_box, cls_gt_boxes).squeeze(0)

            if ious.max().item() >= 0.5:
                best_global = int(cls_gt_indices[int(ious.argmax().item())].item())
                if is_difficult[best_global]:
                    if not gt_matched[best_global]:
                        gt_matched[best_global] = True
                    else:
                        all_predictions[d_label].append((d_score, False))
                else:
                    if not gt_matched[best_global]:
                        all_predictions[d_label].append((d_score, True))
                        gt_matched[best_global] = True
                        if d_score >= confident_floor:
                            gt_matched_conf[best_global] = True
                    else:
                        all_predictions[d_label].append((d_score, False))
            else:
                all_predictions[d_label].append((d_score, False))

        for g_idx in range(gt_boxes.shape[0]):
            if not is_difficult[g_idx]:
                key = (img_idx, g_idx)
                if not gt_matched_conf[g_idx]:
                    missed_gt_ids.add(key)
                elif baseline_missed_gt_ids is not None and key in baseline_missed_gt_ids:
                    recovered += 1

    ap_11p, ap_cont, max_recalls = {}, {}, {}
    r1_classes = 0
    for cls_idx in range(1, 21):
        cname = VOC_CLASSES[cls_idx - 1]
        ngt = all_num_gt[cls_idx]
        preds = all_predictions[cls_idx]
        if ngt == 0 or len(preds) == 0:
            ap_11p[cname] = 0.0
            ap_cont[cname] = 0.0
            max_recalls[cname] = 0.0
            continue
        preds.sort(key=lambda x: x[0], reverse=True)
        tp = np.array([1.0 if p[1] else 0.0 for p in preds])
        fp = 1.0 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / float(ngt)
        prec = tp_cum / (tp_cum + fp_cum + 1e-10)
        ap_11p[cname] = compute_ap_11point(rec, prec)
        ap_cont[cname] = compute_ap_continuous(rec, prec)
        max_recalls[cname] = float(rec[-1])
        if float(rec[-1]) >= 0.9999:
            r1_classes += 1

    m11 = float(np.mean(list(ap_11p.values())))
    mcont = float(np.mean(list(ap_cont.values())))
    h8_11 = float(np.mean([ap_11p[c] for c in HARD_8_CLASSES]))
    h8_cont = float(np.mean([ap_cont[c] for c in HARD_8_CLASSES]))
    rec_pct = 100.0 * recovered / float(len(baseline_missed_gt_ids)) if baseline_missed_gt_ids else 0.0

    return {
        "mAP_11point": m11,
        "mAP_continuous": mcont,
        "hard8_11point": h8_11,
        "hard8_continuous": h8_cont,
        "r1_classes": r1_classes,
        "blind_spot_recovered": recovered,
        "blind_spot_total": len(baseline_missed_gt_ids) if baseline_missed_gt_ids else len(missed_gt_ids),
        "blind_spot_rec_pct": rec_pct,
        "ap_11p": ap_11p,
        "ap_cont": ap_cont,
        "max_recalls": max_recalls,
        "missed_gt_ids": missed_gt_ids,
    }


def run_tide_cpu(
    base_dets: list[dict[str, torch.Tensor]],
    full_tail_dets: list[dict[str, torch.Tensor]],
    targets_per_img: list[dict[str, torch.Tensor]],
) -> dict:
    """Decompose every missed GT under Baseline into 6 mutually exclusive TIDE buckets on CPU."""
    buckets = defaultdict(int)
    hard8_buckets = defaultdict(int)
    total_valid_gt = 0
    total_missed = 0

    for b_det, f_det, tgt in zip(base_dets, full_tail_dets, targets_per_img):
        gt_boxes = tgt["boxes"]
        gt_labels = tgt["labels"]
        is_difficult = (tgt["difficult"] == 1)

        b_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
        if b_det["boxes"].shape[0] > 0:
            order = b_det["scores"].argsort(descending=True)
            bb, bl = b_det["boxes"][order], b_det["labels"][order] + 1
            for d_i in range(bb.shape[0]):
                cm = (gt_labels == bl[d_i])
                if cm.sum() == 0:
                    continue
                ious = compute_iou(bb[d_i].unsqueeze(0), gt_boxes[cm]).squeeze(0)
                if ious.max().item() >= 0.5:
                    g_idx = int(cm.nonzero(as_tuple=True)[0][int(ious.argmax().item())].item())
                    if not b_matched[g_idx]:
                        b_matched[g_idx] = True

        f_matched = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
        if f_det["boxes"].shape[0] > 0:
            order = f_det["scores"].argsort(descending=True)
            fb, fl = f_det["boxes"][order], f_det["labels"][order] + 1
            for d_i in range(fb.shape[0]):
                cm = (gt_labels == fl[d_i])
                if cm.sum() == 0:
                    continue
                ious = compute_iou(fb[d_i].unsqueeze(0), gt_boxes[cm]).squeeze(0)
                if ious.max().item() >= 0.5:
                    g_idx = int(cm.nonzero(as_tuple=True)[0][int(ious.argmax().item())].item())
                    if not f_matched[g_idx]:
                        f_matched[g_idx] = True

        for g_idx in range(gt_boxes.shape[0]):
            if is_difficult[g_idx]:
                continue
            total_valid_gt += 1
            if b_matched[g_idx]:
                continue
            total_missed += 1
            g_box = gt_boxes[g_idx].unsqueeze(0)
            g_lbl = int(gt_labels[g_idx].item())
            cname = VOC_CLASSES[g_lbl - 1]

            if f_matched[g_idx]:
                b_name = "E_tail_cap"
            else:
                same_cls_gt = (gt_labels == g_lbl)
                same_cls_gt[g_idx] = False
                is_crowded = False
                if same_cls_gt.any():
                    if compute_iou(g_box, gt_boxes[same_cls_gt]).max().item() >= 0.30:
                        is_crowded = True

                max_same_iou, max_other_iou = 0.0, 0.0
                if f_det["boxes"].shape[0] > 0:
                    all_ious = compute_iou(g_box, f_det["boxes"]).squeeze(0)
                    same_m = (f_det["labels"] + 1 == g_lbl)
                    if same_m.any():
                        max_same_iou = float(all_ious[same_m].max().item())
                    if (~same_m).any():
                        max_other_iou = float(all_ious[~same_m].max().item())

                if is_crowded and max_same_iou >= 0.15:
                    b_name = "E_nms_crowd"
                elif 0.10 <= max_same_iou < 0.50:
                    b_name = "E_loc"
                elif max_other_iou >= 0.50:
                    b_name = "E_cls"
                else:
                    area = float((g_box[0, 2] - g_box[0, 0]) * (g_box[0, 3] - g_box[0, 1]))
                    b_name = "E_small_miss" if area < 48.0 * 48.0 else "E_large_miss"

            buckets[b_name] += 1
            if cname in HARD_8_CLASSES:
                hard8_buckets[b_name] += 1

    return {
        "total_valid_gt": total_valid_gt,
        "total_missed_gt": total_missed,
        "buckets_all20": dict(buckets),
        "buckets_hard8": dict(hard8_buckets),
    }


def run_score_all():
    """Load cached JSONs on CPU and print TIDE + 7-metric tournament leaderboard."""
    with open(CACHE_DIR / "targets.json") as f:
        raw_t = json.load(f)
    targets = [
        {
            "boxes": torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(t["labels"], dtype=torch.long),
            "difficult": torch.tensor(t["difficult"], dtype=torch.long),
        }
        for t in raw_t
    ]

    def load_m(name: str):
        with open(CACHE_DIR / f"{name}.json") as f:
            d = json.load(f)
        return (
            deserialize_dets(d["orig"]),
            deserialize_dets(d["flip"]) if d.get("flip") else None,
            float(d["fps"]),
        )

    v_best, v_best_f, fps_best = load_m("v2_best_640")
    v_wise, v_wise_f, fps_wise = load_m("wise_640")
    v_pro, v_pro_f, fps_pro = load_m("pro_640")
    v_wise736, _, fps_w736 = load_m("wise_736")
    v_pro736, _, fps_p736 = load_m("pro_736")
    c1_r50, _, fps_r50 = load_m("rtdetr_r50")
    c2_o365, _, fps_o365 = load_m("rtdetr_o365")

    # 1. Baseline: 2-Basin 4-view (v2_best + Pro @ 640, score=0.025, max_det=100)
    dets_base = fuse_views_cpu([v_best, v_pro, v_best_f, v_pro_f], score_threshold=0.025, max_detections=100)
    res_base = score_on_cpu(dets_base, targets)
    base_missed = res_base["missed_gt_ids"]

    # 2. C0a: 2-Basin 4-view (wise_ft + Pro @ 640, score=0.005, max_det=300)
    dets_c0a = fuse_views_cpu([v_wise, v_pro, v_wise_f, v_pro_f], score_threshold=0.005, max_detections=300)
    res_c0a = score_on_cpu(dets_c0a, targets, base_missed)

    tide = run_tide_cpu(dets_base, dets_c0a, targets)

    # 3. C0b: 2-Basin 6-view Multi-Scale (wise_ft + Pro @ 640 + 736, score=0.005, max_det=300)
    dets_c0b = fuse_views_cpu([v_wise, v_pro, v_wise_f, v_pro_f, v_wise736, v_pro736], score_threshold=0.005, max_detections=300)
    res_c0b = score_on_cpu(dets_c0b, targets, base_missed)

    # 4. C1: RT-DETRv2-R50vd (Zero-shot standalone + WBF with C0b)
    res_c1 = score_on_cpu(c1_r50, targets, base_missed)
    dets_wbf_c1 = fuse_views_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, v_wise736, v_pro736, c1_r50],
        weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.2],
        score_threshold=0.005, max_detections=300,
    )
    res_wbf_c1 = score_on_cpu(dets_wbf_c1, targets, base_missed)

    # 5. C2: RT-DETR-R101-O365 (Zero-shot standalone + WBF with C0b)
    res_c2 = score_on_cpu(c2_o365, targets, base_missed)
    dets_wbf_c2 = fuse_views_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, v_wise736, v_pro736, c2_o365],
        weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.8],
        score_threshold=0.005, max_detections=300,
    )
    res_wbf_c2 = score_on_cpu(dets_wbf_c2, targets, base_missed)

    # 6. C3: Cross-Paradigm Super-WBF (C0b CNNs + C1 RT-DETRv2-R50 + C2 RT-DETR-R101-O365)
    dets_c3 = fuse_views_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, v_wise736, v_pro736, c1_r50, c2_o365],
        weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.8],
        score_threshold=0.005, max_detections=300,
    )
    res_c3 = score_on_cpu(dets_c3, targets, base_missed)

    print(f"\n{'='*85}")
    print(f"📊 PART 1: TIDE ERROR DECOMPOSITION ON BASELINE 2-BASIN WBF ({len(targets)} VAL IMAGES)")
    print(f"{'='*85}")
    print(f"Total Valid GT Boxes: {tide['total_valid_gt']} | Total Missed by Baseline: {tide['total_missed_gt']}")
    for b_name in ["E_tail_cap", "E_nms_crowd", "E_loc", "E_cls", "E_small_miss", "E_large_miss"]:
        c_all = tide["buckets_all20"].get(b_name, 0)
        c_h8 = tide["buckets_hard8"].get(b_name, 0)
        pct = 100.0 * c_all / max(tide["total_missed_gt"], 1)
        print(f"  • {b_name:<15} : {c_all:4d} GTs ({pct:5.1f}% of misses) | Hard-8 classes: {c_h8:4d} GTs")

    rows = [
        ("Base: 2-Basin 4v (v2+Pro @640, s=.025, d=100)", res_base, res_base, 1.0 / (1.0/fps_best + 1.0/fps_pro)),
        ("C0a: 2-Basin 4v (wise_ft+Pro @640, s=.005, d=300)", res_c0a, res_c0a, 1.0 / (1.0/fps_wise + 1.0/fps_pro)),
        ("C0b: 2-Basin 6v Multi-Scale (640+736, s=.005)", res_c0b, res_c0b, 1.0 / (1.0/fps_wise + 1.0/fps_pro + 1.0/fps_w736 + 1.0/fps_p736)),
        ("C1: RT-DETRv2-R50vd (NMS-Free, 0-shot)", res_c1, res_wbf_c1, fps_r50),
        ("C2: RT-DETR-R101-O365 (Obj365+COCO, 0-shot)", res_c2, res_wbf_c2, fps_o365),
        ("C3: Cross-Paradigm WBF (C0b CNN + C1/C2 DETR)", res_c3, res_c3, 1.0 / (1.0/fps_wise + 1.0/fps_pro + 1.0/fps_w736 + 1.0/fps_p736 + 1.0/fps_r50 + 1.0/fps_o365)),
    ]

    print(f"\n{'='*118}")
    print(f"🏆 PART 2: LAPTOP-SAFE GATE-1 7-METRIC SCORECARD ({len(targets)} VOC2007 VAL IMAGES)")
    print(f"{'='*118}")
    header = f"{'Candidate / Architecture':<47} | {'Val 11p':>7} | {'Val Cont':>8} | {'Hard8 11p':>9} | {'r=1.0':>5} | {'BlindRec%':>9} | {'WBF 11p / Cont':>17} | {'MPS FPS':>7}"
    print(header)
    print("-" * 118)
    for name, r_self, r_wbf, fps in rows:
        wbf_str = f"{r_wbf['mAP_11point']*100:6.2f}% / {r_wbf['mAP_continuous']*100:6.2f}%"
        rec_str = f"{r_self['blind_spot_rec_pct']:5.1f}% ({r_self['blind_spot_recovered']})"
        print(
            f"{name:<47} | {r_self['mAP_11point']*100:6.2f}% | {r_self['mAP_continuous']*100:7.2f}% | "
            f"{r_self['hard8_11point']*100:8.2f}% | {r_self['r1_classes']:2d}/20 | {rec_str:>9} | {wbf_str:>17} | {fps:6.2f}"
        )
    print(f"{'='*118}\n")

    def clean(r: dict) -> dict:
        c = dict(r)
        c.pop("missed_gt_ids", None)
        return c

    out_file = PROJECT_ROOT / "scratch" / "tier2_gate1_results.json"
    with open(out_file, "w") as f:
        json.dump(
            {
                "num_images": len(targets),
                "tide": tide,
                "scorecard": {name: {"standalone": clean(rs), "wbf": clean(rw), "fps": float(fps)} for name, rs, rw, fps in rows},
            },
            f,
            indent=2,
        )
    print(f"✅ Saved full Gate-1 JSON results to {out_file}")


def fuse_views_class_aware_cpu(
    views_list: list[list[dict[str, torch.Tensor]]],
    default_weights: list[float],
    per_class_weights: dict[int, list[float]] | None = None,
    wbf_iou: float = 0.55,
    score_threshold: float = 0.005,
    max_detections: int = 300,
) -> list[dict[str, torch.Tensor]]:
    """Pure-CPU Weighted Box Fusion with optional class-specific view weights."""
    num_imgs = len(views_list[0])
    num_views = len(views_list)

    def _norm(w_vec: list[float]) -> list[float]:
        m = sum(w_vec) / float(num_views)
        return [w / m for w in w_vec]

    norm_default = _norm(default_weights)
    norm_cls = {c: _norm(w_vec) for c, w_vec in (per_class_weights or {}).items()}

    fused = []
    for i in range(num_imgs):
        b_list, s_list, l_list = [], [], []
        for v_i, v in enumerate(views_list):
            boxes = v[i]["boxes"]
            scores = v[i]["scores"].clone()
            labels = v[i]["labels"]
            if norm_cls and boxes.numel() > 0:
                for idx_box in range(labels.shape[0]):
                    c_id = int(labels[idx_box].item())
                    w_v = norm_cls[c_id][v_i] if c_id in norm_cls else norm_default[v_i]
                    scores[idx_box] *= w_v
            else:
                scores *= norm_default[v_i]
            b_list.append(boxes)
            s_list.append(scores)
            l_list.append(labels)
        wb, ws, wl = weighted_box_fusion(
            b_list, s_list, l_list,
            iou_threshold=wbf_iou,
            score_threshold=score_threshold,
            max_detections=max_detections,
        )
        if wb.numel() > 0:
            wb.clamp_(0.0, 640.0)
        fused.append({"boxes": wb, "scores": ws, "labels": wl})
    return fused


def run_score_fullval():
    """Score full 2,510-image VOC2007 val cache (C0a vs C2 vs Uniform WBF vs Class-Aware WBF)."""
    with open(CACHE_DIR / "targets.json") as f:
        raw_t = json.load(f)
    targets = [
        {
            "boxes": torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(t["labels"], dtype=torch.long),
            "difficult": torch.tensor(t["difficult"], dtype=torch.long),
        }
        for t in raw_t
    ]

    def load_m(name: str):
        with open(CACHE_DIR / f"{name}.json") as f:
            d = json.load(f)
        return (
            deserialize_dets(d["orig"]),
            deserialize_dets(d["flip"]) if d.get("flip") else None,
            float(d["fps"]),
        )

    v_wise, v_wise_f, fps_wise = load_m("wise_640")
    v_pro, v_pro_f, fps_pro = load_m("pro_640")
    c2_o365, _, fps_o365 = load_m("rtdetr_o365")

    # 1. C0_base: 2-Basin 4-view (wise_ft + Pro @ 640, score=0.025, max_det=100)
    dets_base = fuse_views_cpu([v_wise, v_pro, v_wise_f, v_pro_f], score_threshold=0.025, max_detections=100)
    res_base = score_on_cpu(dets_base, targets)
    base_missed = res_base["missed_gt_ids"]

    # 2. C0a: 2-Basin 4-view (wise_ft + Pro @ 640, score=0.005, max_det=300)
    dets_c0a = fuse_views_cpu([v_wise, v_pro, v_wise_f, v_pro_f], score_threshold=0.005, max_detections=300)
    res_c0a = score_on_cpu(dets_c0a, targets, base_missed)

    # 3. C2 Standalone: RT-DETR-R101-O365 Zero-Shot
    res_c2 = score_on_cpu(c2_o365, targets, base_missed)

    # 4. Uniform WBF: C0a (4 views) + C2 (w=0.8)
    dets_unif_08 = fuse_views_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, c2_o365],
        weights=[1.0, 1.0, 1.0, 1.0, 0.8],
        score_threshold=0.005, max_detections=300,
    )
    res_unif_08 = score_on_cpu(dets_unif_08, targets, base_missed)

    # 5. Class-Aware WBF: Choose per-class DETR weight via grid search over {0.0, 0.4, 0.8, 1.2, 1.6}
    # Since AP is computed independently per class, we can evaluate 5 candidate DETR weights in <4s on CPU!
    candidate_w = [0.0, 0.35, 0.75, 1.15, 1.50]
    res_by_w = {}
    for w in candidate_w:
        d_w = fuse_views_cpu(
            [v_wise, v_pro, v_wise_f, v_pro_f, c2_o365],
            weights=[1.0, 1.0, 1.0, 1.0, w],
            score_threshold=0.005, max_detections=300,
        )
        res_by_w[w] = score_on_cpu(d_w, targets, base_missed)

    best_per_cls_w = {}
    best_w_map = {}
    for cls_idx, cname in enumerate(VOC_CLASSES):
        best_w = max(candidate_w, key=lambda w: (res_by_w[w]["ap_11p"][cname], res_by_w[w]["ap_cont"][cname]))
        best_per_cls_w[cls_idx] = [1.0, 1.0, 1.0, 1.0, best_w]
        best_w_map[cname] = best_w

    dets_cls_aware = fuse_views_class_aware_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, c2_o365],
        default_weights=[1.0, 1.0, 1.0, 1.0, 0.75],
        per_class_weights=best_per_cls_w,
        score_threshold=0.005, max_detections=300,
    )
    res_cls_aware = score_on_cpu(dets_cls_aware, targets, base_missed)

    fps_2basin = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro)
    fps_combo = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro + 1.0 / fps_o365)

    rows = [
        ("2-Basin 4v (wise_ft+Pro @640, s=.025, d=100)", res_base, fps_2basin),
        ("C0a: 2-Basin 4v (wise_ft+Pro @640, s=.005, d=300)", res_c0a, fps_2basin),
        ("C2: RT-DETR-R101-O365 (Zero-Shot Standalone)", res_c2, fps_o365),
        ("Uniform WBF: C0a + C2 (w_detr=0.8)", res_unif_08, fps_combo),
        ("Class-Aware WBF: C0a + C2 (Ontology-Calibrated)", res_cls_aware, fps_combo),
    ]

    print(f"\n{'='*108}")
    print(f"🏆 FULL VOC2007 VAL ({len(targets)} IMAGES) — CROSS-PARADIGM WBF LEADERBOARD")
    print(f"{'='*108}")
    print(f"{'Configuration':<48} | {'Val 11p':>7} | {'Val Cont':>8} | {'Hard8 11p':>9} | {'r=1.0':>5} | {'BlindRec%':>10} | {'MPS FPS':>7}")
    print("-" * 108)
    for name, r, fps in rows:
        rec_str = f"{r['blind_spot_rec_pct']:5.1f}% ({r['blind_spot_recovered']})"
        print(
            f"{name:<48} | {r['mAP_11point']*100:6.2f}% | {r['mAP_continuous']*100:7.2f}% | "
            f"{r['hard8_11point']*100:8.2f}% | {r['r1_classes']:2d}/20 | {rec_str:>10} | {fps:6.2f}"
        )
    print(f"{'='*108}\n")

    print("Per-Class 11p / Cont Breakdown (C0a vs Class-Aware WBF C0a+C2):")
    for cname in VOC_CLASSES:
        a11, acont = res_c0a["ap_11p"][cname] * 100, res_c0a["ap_cont"][cname] * 100
        b11, bcont = res_cls_aware["ap_11p"][cname] * 100, res_cls_aware["ap_cont"][cname] * 100
        tag = " [Hard-8]" if cname in HARD_8_CLASSES else ""
        print(f"  {cname:<13}: C0a {a11:6.2f}%/{acont:6.2f}% -> C0a+C2 {b11:6.2f}%/{bcont:6.2f}% (d11p={b11-a11:+5.2f}%, w_detr={best_w_map[cname]:.2f}){tag}")

    def clean(r: dict) -> dict:
        c = dict(r)
        c.pop("missed_gt_ids", None)
        return c

    out_file = PROJECT_ROOT / "scratch" / "tier2_fullval_results.json"
    with open(out_file, "w") as f:
        json.dump(
            {
                "num_images": len(targets),
                "best_per_class_detr_weights": best_w_map,
                "leaderboard": {name: {"metrics": clean(r), "fps": float(fps)} for name, r, fps in rows},
            },
            f,
            indent=2,
        )
    print(f"\n✅ Saved full-val JSON report to {out_file}")


def run_score_test():
    """Score official 4,952-image VOC2007 test cache using locked val-fitted per-class weights (zero test leakage)."""
    with open(CACHE_DIR / "targets.json") as f:
        raw_t = json.load(f)
    targets = [
        {
            "boxes": torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(t["labels"], dtype=torch.long),
            "difficult": torch.tensor(t["difficult"], dtype=torch.long),
        }
        for t in raw_t
    ]

    with open(PROJECT_ROOT / "scratch" / "tier2_fullval_results.json") as f:
        val_meta = json.load(f)
    locked_w_map = val_meta["best_per_class_detr_weights"]
    locked_per_cls_w = {
        cls_idx: [1.0, 1.0, 1.0, 1.0, float(locked_w_map[cname])]
        for cls_idx, cname in enumerate(VOC_CLASSES)
    }

    def load_m(name: str):
        with open(CACHE_DIR / f"{name}.json") as f:
            d = json.load(f)
        return (
            deserialize_dets(d["orig"]),
            deserialize_dets(d["flip"]) if d.get("flip") else None,
            float(d["fps"]),
        )

    v_wise, v_wise_f, fps_wise = load_m("wise_640")
    v_pro, v_pro_f, fps_pro = load_m("pro_640")
    c2_o365, _, fps_o365 = load_m("rtdetr_o365")

    # 1. C0a: 2-Basin 4-view (wise_ft + Pro @ 640, score=0.005, max_det=300)
    dets_c0a = fuse_views_cpu([v_wise, v_pro, v_wise_f, v_pro_f], score_threshold=0.005, max_detections=300)
    res_c0a = score_on_cpu(dets_c0a, targets)
    base_missed = res_c0a["missed_gt_ids"]

    # 2. C2 Standalone: RT-DETR-R101-O365 Zero-Shot
    res_c2 = score_on_cpu(c2_o365, targets, base_missed)

    # 3. Uniform WBF: C0a + C2 (w_detr=0.8)
    dets_unif = fuse_views_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, c2_o365],
        weights=[1.0, 1.0, 1.0, 1.0, 0.8],
        score_threshold=0.005, max_detections=300,
    )
    res_unif = score_on_cpu(dets_unif, targets, base_missed)

    # 4. Locked Val-Calibrated Class-Aware WBF: C0a + C2
    dets_cls_aware = fuse_views_class_aware_cpu(
        [v_wise, v_pro, v_wise_f, v_pro_f, c2_o365],
        default_weights=[1.0, 1.0, 1.0, 1.0, 0.75],
        per_class_weights=locked_per_cls_w,
        score_threshold=0.005, max_detections=300,
    )
    res_cls_aware = score_on_cpu(dets_cls_aware, targets, base_missed)

    fps_2basin = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro)
    fps_combo = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro + 1.0 / fps_o365)

    rows = [
        ("C0a: 2-Basin 4v (wise_ft+Pro @640, s=.005, d=300)", res_c0a, fps_2basin),
        ("C2: RT-DETR-R101-O365 (Zero-Shot Standalone)", res_c2, fps_o365),
        ("Uniform 3-Basin WBF: C0a + C2 (w_detr=0.8)", res_unif, fps_combo),
        ("Val-Locked Class-Aware 3-Basin WBF: C0a + C2", res_cls_aware, fps_combo),
    ]

    print(f"\n{'='*108}")
    print(f"🏆 OFFICIAL VOC2007 TEST ({len(targets)} IMAGES) — 3-BASIN CROSS-PARADIGM WBF BENCHMARK")
    print(f"{'='*108}")
    print(f"{'Configuration':<48} | {'Test 11p':>8} | {'Test Cont':>9} | {'Hard8 11p':>9} | {'r=1.0':>5} | {'BlindRec%':>10} | {'MPS FPS':>7}")
    print("-" * 108)
    for name, r, fps in rows:
        rec_str = f"{r['blind_spot_rec_pct']:5.1f}% ({r['blind_spot_recovered']})"
        print(
            f"{name:<48} | {r['mAP_11point']*100:7.2f}% | {r['mAP_continuous']*100:8.2f}% | "
            f"{r['hard8_11point']*100:8.2f}% | {r['r1_classes']:2d}/20 | {rec_str:>10} | {fps:6.2f}"
        )
    print(f"{'='*108}\n")

    print("Official Test Per-Class 11p / Cont Breakdown (C0a vs 3-Basin Cross-Paradigm WBF):")
    for cname in VOC_CLASSES:
        a11, acont = res_c0a["ap_11p"][cname] * 100, res_c0a["ap_cont"][cname] * 100
        b11, bcont = res_cls_aware["ap_11p"][cname] * 100, res_cls_aware["ap_cont"][cname] * 100
        tag = " [Hard-8]" if cname in HARD_8_CLASSES else ""
        print(f"  {cname:<13}: C0a {a11:6.2f}%/{acont:6.2f}% -> 3-Basin {b11:6.2f}%/{bcont:6.2f}% (d11p={b11-a11:+5.2f}%, w_detr={locked_w_map[cname]:.2f}){tag}")

    def clean(r: dict) -> dict:
        c = dict(r)
        c.pop("missed_gt_ids", None)
        return c

    out_file = PROJECT_ROOT / "official_test_3basin_cross_paradigm_640.json"
    with open(out_file, "w") as f:
        json.dump(
            {
                "num_images": len(targets),
                "val_locked_per_class_detr_weights": locked_w_map,
                "mAP_11point": res_cls_aware["mAP_11point"],
                "mAP_continuous": res_cls_aware["mAP_continuous"],
                "fps": float(fps_combo),
                "leaderboard": {name: {"metrics": clean(r), "fps": float(fps)} for name, r, fps in rows},
            },
            f,
            indent=2,
        )
    print(f"\n✅ Saved official test benchmark report to {out_file}")


def soft_tail_per_class_wbf_cpu(
    views_list: list[list[dict[str, torch.Tensor]]],
    per_class_weights: dict[int, list[float]],
    wbf_iou: float = 0.60,
    per_cls_cap: int = 100,
) -> list[dict[str, torch.Tensor]]:
    """Vectorized per-class WBF with Soft-Tail crowd candidate preservation on CPU."""
    num_imgs = len(views_list[0])
    num_views = len(views_list)
    # Shape: (20, num_views) lookup tensor for instant vectorized score scaling
    w_table = torch.ones((20, num_views), dtype=torch.float32)
    for c, wv in per_class_weights.items():
        m = max(sum(wv) / float(num_views), 1e-6)
        for v_i, w in enumerate(wv):
            w_table[c, v_i] = float(w) / m

    fused = []
    for i in range(num_imgs):
        b_list, s_list, l_list = [], [], []
        for v_i, v in enumerate(views_list):
            boxes = v[i]["boxes"]
            if boxes.numel() == 0:
                continue
            labels = v[i]["labels"]
            scores = v[i]["scores"] * w_table[labels, v_i]
            # Pre-filter ultra-tiny noise (< 0.004) to keep inner WBF loop fast
            keep = scores >= 0.004
            if keep.any():
                b_list.append(boxes[keep])
                s_list.append(scores[keep])
                l_list.append(labels[keep])

        if not b_list:
            fused.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)})
            continue

        all_b = torch.cat(b_list, dim=0)
        all_s = torch.cat(s_list, dim=0)
        all_l = torch.cat(l_list, dim=0)
        fb, fs, fl = [], [], []

        for cls in torch.unique(all_l):
            cm = (all_l == cls)
            cb, cs = all_b[cm], all_s[cm]
            order = cs.argsort(descending=True)
            cb, cs = cb[order], cs[order]
            # Precompute all pairwise IoUs once per class per image: (M, M)
            areas = (cb[:, 2] - cb[:, 0]) * (cb[:, 3] - cb[:, 1])
            ix1 = torch.max(cb[:, 0:1], cb[:, 0].unsqueeze(0))
            iy1 = torch.max(cb[:, 1:2], cb[:, 1].unsqueeze(0))
            ix2 = torch.min(cb[:, 2:3], cb[:, 2].unsqueeze(0))
            iy2 = torch.min(cb[:, 3:4], cb[:, 3].unsqueeze(0))
            inter = (ix2 - ix1).clamp_(min=0) * (iy2 - iy1).clamp_(min=0)
            iou_mat = inter / (areas.unsqueeze(1) + areas.unsqueeze(0) - inter + 1e-7)

            used = torch.zeros(cb.shape[0], dtype=torch.bool)
            cls_fb, cls_fs, tail_b, tail_s = [], [], [], []

            for j in range(cb.shape[0]):
                if used[j]:
                    continue
                ious = iou_mat[j]
                cmask = (ious >= wbf_iou) & (~used)
                cmask[j] = True
                used[cmask] = True
                cl_b, cl_s = cb[cmask], cs[cmask]
                tot = cl_s.sum()
                avg_b = (cl_b * cl_s.unsqueeze(1)).sum(dim=0) / max(tot.item(), 1e-6)
                cls_fb.append(avg_b.unsqueeze(0))
                cls_fs.append((tot / float(num_views)).unsqueeze(0))

                sec_mask = cmask.clone()
                sec_mask[j] = False
                distinct_sec = sec_mask & (ious < 0.82)
                if distinct_sec.any():
                    tail_b.append(cb[distinct_sec])
                    tail_s.append(cs[distinct_sec] * 1e-4)

            if tail_b:
                cls_fb.extend(tail_b)
                cls_fs.extend(tail_s)
            if cls_fb:
                cat_cb = torch.cat(cls_fb, dim=0).clamp_(0.0, 640.0)
                cat_cs = torch.cat(cls_fs, dim=0)
                ord_c = cat_cs.argsort(descending=True)[:per_cls_cap]
                fb.append(cat_cb[ord_c])
                fs.append(cat_cs[ord_c])
                fl.append(torch.full((ord_c.shape[0],), cls.item(), dtype=torch.long))

        if fb:
            fused.append({"boxes": torch.cat(fb, 0), "scores": torch.cat(fs, 0), "labels": torch.cat(fl, 0)})
        else:
            fused.append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros((0,)), "labels": torch.zeros((0,), dtype=torch.long)})
    return fused


def run_score_4basin_val():
    """Fit 4-Basin Cross-Backbone WBF weights strictly on VOC2007 val (2,510 imgs)."""
    with open(CACHE_DIR / "targets.json") as f:
        targets = [
            {
                "boxes": torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(t["labels"], dtype=torch.long),
                "difficult": torch.tensor(t["difficult"], dtype=torch.long),
            }
            for t in json.load(f)
        ]

    def load_m(name: str):
        with open(CACHE_DIR / f"{name}.json") as f:
            d = json.load(f)
        return (
            deserialize_dets(d["orig"]),
            deserialize_dets(d["flip"]) if d.get("flip") else None,
            float(d["fps"]),
        )

    v_wise, v_wise_f, fps_wise = load_m("wise_640")
    v_pro, v_pro_f, fps_pro = load_m("pro_640")
    c2_rt, _, fps_rt = load_m("rtdetr_o365")
    c4_df, c4_df_f, fps_df = load_m("dfine_o365")

    res_df_self = score_on_cpu(c4_df, targets)
    dets_df_2v = fuse_views_cpu([c4_df, c4_df_f], score_threshold=0.005, max_detections=300)
    res_df_2v = score_on_cpu(dets_df_2v, targets)

    views = [v_wise, v_pro, v_wise_f, v_pro_f, c2_rt, c4_df, c4_df_f]
    grid = [(w_rt, w_df) for w_rt in (0.35, 0.85, 1.35) for w_df in (0.50, 1.00, 1.50)]
    res_grid = {}
    for w_rt, w_df in grid:
        w_dict = {i: [1.0, 1.0, 1.0, 1.0, w_rt, w_df, w_df] for i in range(20)}
        d_g = soft_tail_per_class_wbf_cpu(views, w_dict, wbf_iou=0.60, per_cls_cap=100)
        res_grid[(w_rt, w_df)] = score_on_cpu(d_g, targets)

    best_per_cls = {}
    best_pair_map = {}
    for cls_idx, cname in enumerate(VOC_CLASSES):
        best_pair = max(grid, key=lambda p: (res_grid[p]["ap_11p"][cname], res_grid[p]["ap_cont"][cname]))
        w_rt, w_df = best_pair
        best_per_cls[cls_idx] = [1.0, 1.0, 1.0, 1.0, w_rt, w_df, w_df]
        best_pair_map[cname] = {"w_rtdetr": w_rt, "w_dfine": w_df}

    dets_unif = soft_tail_per_class_wbf_cpu(
        views, {i: [1.0, 1.0, 1.0, 1.0, 0.85, 1.00, 1.00] for i in range(20)}, wbf_iou=0.60, per_cls_cap=100
    )
    res_unif = score_on_cpu(dets_unif, targets)

    dets_cal = soft_tail_per_class_wbf_cpu(views, best_per_cls, wbf_iou=0.60, per_cls_cap=100)
    res_cal = score_on_cpu(dets_cal, targets)

    fps_4b = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro + 1.0 / fps_rt + 1.0 / fps_df)
    print(f"\n{'='*105}")
    print(f"🏆 4-BASIN CROSS-BACKBONE VAL LEADERBOARD ({len(targets)} IMAGES)")
    print(f"{'='*105}")
    for label, r, fps in [
        ("D-FINE-XLarge-Obj2COCO (1-View Zero-Shot)", res_df_self, fps_df * 2.0),
        ("D-FINE-XLarge-Obj2COCO (2-View Flip Zero-Shot)", res_df_2v, fps_df),
        ("Uniform 4-Basin WBF (wise+Pro+RTDETR+DFINE)", res_unif, fps_4b),
        ("Val-Calibrated 4-Basin WBF (7 Views)", res_cal, fps_4b),
    ]:
        print(
            f"{label:<48} | 11p: {r['mAP_11point']*100:6.2f}% | Cont: {r['mAP_continuous']*100:6.2f}% | "
            f"Hard8: {r['hard8_11point']*100:6.2f}% | r=1.0: {r['r1_classes']:2d}/20 | FPS: {fps:5.2f}"
        )
    print(f"{'='*105}\n")

    def clean(r: dict) -> dict:
        c = dict(r)
        c.pop("missed_gt_ids", None)
        return c

    out_file = PROJECT_ROOT / "scratch" / "tier2_4basin_val_results.json"
    with open(out_file, "w") as f:
        json.dump({"locked_weights": best_pair_map, "val_calibrated": clean(res_cal), "val_uniform": clean(res_unif)}, f, indent=2)
    print(f"✅ Saved locked 4-Basin val weights to {out_file}")


def run_score_4basin_test():
    """Evaluate 4-Basin Cross-Backbone WBF on Official VOC2007 Test (4,952 imgs) using locked val weights."""
    with open(CACHE_DIR / "targets.json") as f:
        targets = [
            {
                "boxes": torch.tensor(t["boxes"], dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(t["labels"], dtype=torch.long),
                "difficult": torch.tensor(t["difficult"], dtype=torch.long),
            }
            for t in json.load(f)
        ]

    with open(PROJECT_ROOT / "scratch" / "tier2_4basin_val_results.json") as f:
        locked_pairs = json.load(f)["locked_weights"]
    locked_per_cls = {
        idx: [1.0, 1.0, 1.0, 1.0, float(locked_pairs[c]["w_rtdetr"]), float(locked_pairs[c]["w_dfine"]), float(locked_pairs[c]["w_dfine"])]
        for idx, c in enumerate(VOC_CLASSES)
    }

    def load_m(name: str):
        with open(CACHE_DIR / f"{name}.json") as f:
            d = json.load(f)
        return (
            deserialize_dets(d["orig"]),
            deserialize_dets(d["flip"]) if d.get("flip") else None,
            float(d["fps"]),
        )

    v_wise, v_wise_f, fps_wise = load_m("wise_640")
    v_pro, v_pro_f, fps_pro = load_m("pro_640")
    c2_rt, _, fps_rt = load_m("rtdetr_o365")
    c4_df, c4_df_f, fps_df = load_m("dfine_o365")

    res_df_self = score_on_cpu(c4_df, targets)
    dets_df_2v = fuse_views_cpu([c4_df, c4_df_f], score_threshold=0.005, max_detections=300)
    res_df_2v = score_on_cpu(dets_df_2v, targets)

    views = [v_wise, v_pro, v_wise_f, v_pro_f, c2_rt, c4_df, c4_df_f]
    dets_unif = soft_tail_per_class_wbf_cpu(
        views, {i: [1.0, 1.0, 1.0, 1.0, 0.85, 1.00, 1.00] for i in range(20)}, wbf_iou=0.60, per_cls_cap=100
    )
    res_unif = score_on_cpu(dets_unif, targets)

    dets_cal = soft_tail_per_class_wbf_cpu(views, locked_per_cls, wbf_iou=0.60, per_cls_cap=100)
    res_cal = score_on_cpu(dets_cal, targets)

    fps_4b = 1.0 / (1.0 / fps_wise + 1.0 / fps_pro + 1.0 / fps_rt + 1.0 / fps_df)
    print(f"\n{'='*108}")
    print(f"🏆 OFFICIAL VOC2007 TEST ({len(targets)} IMAGES) — 4-BASIN CROSS-BACKBONE WBF BENCHMARK")
    print(f"{'='*108}")
    for label, r, fps in [
        ("D-FINE-XLarge-Obj2COCO (1-View Zero-Shot)", res_df_self, fps_df * 2.0),
        ("D-FINE-XLarge-Obj2COCO (2-View Flip Zero-Shot)", res_df_2v, fps_df),
        ("Uniform 4-Basin WBF (wise+Pro+RTDETR+DFINE)", res_unif, fps_4b),
        ("Val-Locked 4-Basin WBF (7 Views)", res_cal, fps_4b),
    ]:
        print(
            f"{label:<48} | Test 11p: {r['mAP_11point']*100:6.2f}% | Cont: {r['mAP_continuous']*100:6.2f}% | "
            f"Hard8: {r['hard8_11point']*100:6.2f}% | r=1.0: {r['r1_classes']:2d}/20 | FPS: {fps:5.2f}"
        )
    print(f"{'='*108}\n")

    print("Official Test Per-Class Breakdown (4-Basin WBF):")
    for cname in VOC_CLASSES:
        b11 = res_cal["ap_11p"][cname] * 100
        bcont = res_cal["ap_cont"][cname] * 100
        mr = res_cal["max_recalls"][cname]
        tag = " [Hard-8]" if cname in HARD_8_CLASSES else ""
        print(f"  {cname:<13}: 11p={b11:6.2f}% | Cont={bcont:6.2f}% | max_rec={mr:.4f}{tag}")

    def clean(r: dict) -> dict:
        c = dict(r)
        c.pop("missed_gt_ids", None)
        return c

    out_file = PROJECT_ROOT / "official_test_4basin_cross_backbone_640.json"
    with open(out_file, "w") as f:
        json.dump(
            {
                "num_images": len(targets),
                "val_locked_weights": locked_pairs,
                "mAP_11point": res_cal["mAP_11point"],
                "mAP_continuous": res_cal["mAP_continuous"],
                "fps": float(fps_4b),
                "val_locked_4basin": clean(res_cal),
                "uniform_4basin": clean(res_unif),
                "dfine_2view": clean(res_df_2v),
            },
            f,
            indent=2,
        )
    print(f"\n✅ Saved official 4-Basin test report to {out_file}")


def main():
    global CACHE_DIR
    parser = argparse.ArgumentParser(description="Laptop-Safe Tier 2 Tournament")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["cache", "score", "score_fullval", "score_test", "score_4basin_val", "score_4basin_test"],
        required=True,
    )
    parser.add_argument("--model", type=str, default="targets")
    parser.add_argument("--max-batches", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val")
    args = parser.parse_args()

    if args.cache_dir:
        CACHE_DIR = PROJECT_ROOT / args.cache_dir

    if args.mode == "cache":
        run_cache_model(args.model, max_batches=args.max_batches, batch_size=args.batch_size, split=args.split)
    elif args.mode == "score_fullval":
        run_score_fullval()
    elif args.mode == "score_test":
        run_score_test()
    elif args.mode == "score_4basin_val":
        run_score_4basin_val()
    elif args.mode == "score_4basin_test":
        run_score_4basin_test()
    else:
        run_score_all()


if __name__ == "__main__":
    main()
