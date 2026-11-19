#!/usr/bin/env python3
"""
WiSE-FT Weight-Space Interpolation Evaluator for NovaDet.

Evaluates linear weight interpolation between same-basin checkpoints
(novadet_v2_best.pt and novadet_v2_kd_pass_7.pt) on VOC2007 val (clean dev split).
Saves the best interpolated checkpoint if it exceeds the baseline dev record.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from config import get_device
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator


def interpolate_state_dicts(sd_a: dict, sd_b: dict, alpha: float) -> dict:
    """Compute (1 - alpha) * sd_a + alpha * sd_b for floating-point tensors."""
    merged = {}
    for k, v_a in sd_a.items():
        v_b = sd_b[k]
        if v_a.is_floating_point():
            merged[k] = (1.0 - alpha) * v_a.float() + alpha * v_b.float()
            merged[k] = merged[k].to(dtype=v_a.dtype)
        else:
            merged[k] = v_a.clone()
    return merged


def main():
    parser = argparse.ArgumentParser(description="WiSE-FT Weight-Space Interpolation Sweep")
    parser.add_argument("--ckpt-a", type=str, default="checkpoints/novadet_v2_best.pt")
    parser.add_argument("--ckpt-b", type=str, default="checkpoints/novadet_v2_kd_pass_7.pt")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.50])
    parser.add_argument("--image-size", type=int, default=576)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.035)
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--save-best-to", type=str, default="checkpoints/novadet_v2_wise_ft.pt")
    parser.add_argument("--baseline-dev-11p", type=float, default=0.8567)
    args = parser.parse_args()

    device = torch.device(get_device())
    print(f"Device: {device}")
    print(f"Base A (alpha=0.0): {args.ckpt_a}")
    print(f"Base B (alpha=1.0): {args.ckpt_b}")
    print(f"Alphas: {args.alphas}\n")

    ckpt_a = torch.load(args.ckpt_a, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(args.ckpt_b, map_location="cpu", weights_only=False)
    sd_a = ckpt_a["model_state_dict"]
    sd_b = ckpt_b["model_state_dict"]

    # Build model shell once from ckpt_a
    model, _ = NovaDet.load_checkpoint(args.ckpt_a, device=device)
    model.eval()

    loader = create_val_dataloader(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )

    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
        nms_mode="hard",
    )

    summary = []
    best_alpha = None
    best_11p = args.baseline_dev_11p
    best_sd = None

    for alpha in args.alphas:
        print(f"\n{'='*65}")
        print(f"Testing WiSE-FT alpha={alpha:.2f} ((1-{alpha:.2f})*v2_best + {alpha:.2f}*kd_pass7)")
        print(f"{'='*65}")
        merged_sd = interpolate_state_dicts(sd_a, sd_b, alpha)
        model.load_state_dict(merged_sd, strict=True)
        model.eval()

        t0 = time.time()
        res = evaluator.evaluate(model, loader)
        elapsed = time.time() - t0

        m11 = float(res["mAP_11point"])
        mcont = float(res["mAP_continuous"])
        print(f"alpha={alpha:.2f} -> Dev 11p: {m11:.4f} | Cont: {mcont:.4f} | Time: {elapsed:.1f}s")

        entry = {
            "alpha": alpha,
            "dev_mAP_11point": m11,
            "dev_mAP_continuous": mcont,
            "fps": float(res["fps"]),
            "ap_per_class_11p": {k: float(v) for k, v in res.get("ap_per_class", {}).items()},
            "ap_per_class_cont": {k: float(v) for k, v in res.get("ap_per_class_continuous", {}).items()},
        }
        summary.append(entry)

        if m11 > best_11p:
            best_11p = m11
            best_alpha = alpha
            best_sd = merged_sd

        if device.type == "mps":
            torch.mps.empty_cache()

    out_json = PROJECT_ROOT / "scratch" / "wise_ft_dev_results.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved sweep results to {out_json}")

    if best_sd is not None:
        out_ckpt = copy.deepcopy(ckpt_a)
        out_ckpt["model_state_dict"] = best_sd
        out_ckpt["metrics"] = {
            "wise_ft_alpha": best_alpha,
            "dev_mAP_11point": best_11p,
        }
        torch.save(out_ckpt, args.save_best_to)
        print(f"NEW DEV RECORD! alpha={best_alpha:.2f} ({best_11p:.4f} > {args.baseline_dev_11p:.4f})")
        print(f"Saved interpolated checkpoint to {args.save_best_to}")
    else:
        print(f"No alpha exceeded baseline Dev 11p ({args.baseline_dev_11p:.4f}). Retaining {args.ckpt_a}.")


if __name__ == "__main__":
    main()
