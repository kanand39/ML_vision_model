#!/usr/bin/env python3
"""
Phase 1 Sweep: Evaluate and Calibrate NMS & TTA on VOC2007 Development Set (val).

Strict Protocol:
- Sweeps ONLY on VOC2007 'val' (2,510 images).
- Compares:
  1. Baseline (Hard Batched NMS, IoU=0.50)
  2. Soft-NMS Gaussian (sigma=0.3, 0.5, 0.7)
  3. Soft-NMS Linear (threshold=0.5)
  4. Test-Time Augmentation (TTA multi-scale 512, 576, 640 + flips + WBF)
- Identifies the optimal dev-set configuration without contaminating the test set.
- Then runs a SINGLE final validation test on official VOC2007 'test' (4,952 images).
"""

import sys
import time
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from config import CHECKPOINT_DIR, get_device
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader, create_test_dataloader
from novadet.engine.evaluator import Evaluator
from novadet.tta import TTAModel


def evaluate_config(model, loader, nms_mode="hard", sigma=0.5, score_thresh=0.035, iou_thresh=0.5, is_tta=False, tta_scales=[512, 576, 640], device=None):
    if is_tta:
        eval_model = TTAModel(
            base_model=model,
            scales=tta_scales,
            flips=True,
            iou_threshold=iou_thresh,
            score_threshold=score_thresh,
            nms_mode=nms_mode,
            soft_nms_sigma=sigma,
        )
    else:
        eval_model = model

    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=score_thresh,
        nms_threshold=iou_thresh,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
        nms_mode=nms_mode,
        soft_nms_sigma=sigma,
    )
    t0 = time.time()
    results = evaluator.evaluate(eval_model, loader)
    elapsed = time.time() - t0
    return results, elapsed


def main():
    device = torch.device(get_device())
    ckpt_path = Path(CHECKPOINT_DIR) / "novadet_best.pt"

    print("=" * 80)
    print("🔬 PHASE 1: NMS & TTA ZERO-TRAINING SWEEP ON VOC2007 DEV (VAL) SET")
    print(f"Device: {device} | Checkpoint: {ckpt_path.name}")
    print("=" * 80)

    val_loader = create_val_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )

    model, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()

    configs = [
        {"name": "Baseline (Hard NMS, IoU 0.50)", "nms_mode": "hard", "sigma": 0.5, "is_tta": False},
        {"name": "Soft-NMS Gaussian (sigma 0.3)", "nms_mode": "soft_gaussian", "sigma": 0.3, "is_tta": False},
        {"name": "Soft-NMS Gaussian (sigma 0.5)", "nms_mode": "soft_gaussian", "sigma": 0.5, "is_tta": False},
        {"name": "Soft-NMS Gaussian (sigma 0.7)", "nms_mode": "soft_gaussian", "sigma": 0.7, "is_tta": False},
        {"name": "Soft-NMS Linear", "nms_mode": "soft_linear", "sigma": 0.5, "is_tta": False},
        {"name": "TTA (Multi-Scale 512,576,640 + Flips + WBF)", "nms_mode": "hard", "sigma": 0.5, "is_tta": True},
    ]

    sweep_results = []

    for cfg in configs:
        print(f"\n▶ Evaluating: {cfg['name']}...")
        res, el = evaluate_config(
            model=model,
            loader=val_loader,
            nms_mode=cfg["nms_mode"],
            sigma=cfg["sigma"],
            is_tta=cfg["is_tta"],
            device=device,
        )
        print(f"  • Dev 11-point mAP:  {res['mAP_11point']:.4f}")
        print(f"  • Dev All-Point mAP: {res['mAP_continuous']:.4f}")
        print(f"  • Throughput:        {res['fps']:.2f} FPS")

        sweep_results.append({
            "name": cfg["name"],
            "11p_map": res["mAP_11point"],
            "cont_map": res["mAP_continuous"],
            "fps": res["fps"],
            "per_class": {k: v["AP_11p"] for k, v in res["per_class"].items()},
        })

    # Save dev sweep report
    out_dir = Path(PROJECT_ROOT) / "scratch"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "phase1_dev_sweep.json", "w") as f:
        json.dump(sweep_results, f, indent=2)

    print("\n" + "=" * 80)
    print("📊 PHASE 1 DEV SWEEP SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Configuration':<42} | {'11-pt mAP':<10} | {'Cont. mAP':<10} | {'FPS':<8} | {'Δ vs Base'}")
    print("-" * 80)
    base_11p = sweep_results[0]["11p_map"]
    for r in sweep_results:
        diff = (r["11p_map"] - base_11p) * 100
        print(f"{r['name']:<42} | {r['11p_map']:10.4f} | {r['cont_map']:10.4f} | {r['fps']:8.2f} | {diff:+5.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    main()
