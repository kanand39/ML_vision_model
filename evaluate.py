#!/usr/bin/env python3
"""
NovaDet Evaluation Script.

Evaluates the champion NovaDet detector on Pascal VOC 2007 (test or val split).

Usage:
    python evaluate.py                        # Evaluate champion on VOC2007 val (dev set)
    python evaluate.py --split test           # Evaluate champion on official VOC2007 test set (4,952 images)
    python evaluate.py --checkpoint path.pt   # Evaluate a custom checkpoint
    python evaluate.py --max-batches 20       # Fast sanity check on 20 batches
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from config import CHECKPOINT_DIR, get_device
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader, create_test_dataloader
from novadet.engine.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description="NovaDet Evaluation")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (.pt)")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="val", help="Dataset split: 'val' (dev, 2,510 img) or 'test' (official, 4,952 img)")
    parser.add_argument("--image-size", type=int, default=576, help="Evaluation input resolution (default: 576)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation")
    parser.add_argument("--score-threshold", type=float, default=0.035, help="Confidence threshold before NMS")
    parser.add_argument("--nms-threshold", type=float, default=0.5, help="IoU threshold for NMS")
    parser.add_argument("--nms-mode", type=str, choices=["hard", "soft_gaussian", "soft_linear"], default="hard", help="NMS mode")
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5, help="Sigma variance for gaussian soft-NMS")
    parser.add_argument("--soft-nms-min-score", type=float, default=0.001, help="Min score cutoff after soft-NMS decay")
    parser.add_argument("--tta", action="store_true", help="Enable Test-Time Augmentation (multi-scale flip + WBF)")
    parser.add_argument("--tta-scales", type=int, nargs="+", default=[512, 576, 640], help="Scales for TTA")
    parser.add_argument("--max-batches", type=int, default=None, help="Limit number of evaluation batches")
    args = parser.parse_args()

    device = torch.device(get_device())

    # Find checkpoint (prioritize v2 champion, fallback to legacy best or latest)
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        v2_best = Path(CHECKPOINT_DIR) / "novadet_v2_best.pt"
        best = Path(CHECKPOINT_DIR) / "novadet_best.pt"
        latest = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
        if v2_best.exists():
            ckpt_path = v2_best
        elif best.exists():
            ckpt_path = best
        else:
            ckpt_path = latest

    if not ckpt_path.exists():
        print(f"❌ No checkpoint found at {ckpt_path}. Train the model first.")
        return

    print(f"\n{'='*65}")
    print(f"🔍 NOVADET EVALUATION PROTOCOL")
    print(f"Device: {device} | Checkpoint: {ckpt_path.name}")
    print(f"Split: VOC2007 '{args.split}' | Image Size: {args.image_size}px | Batch Size: {args.batch_size}")
    print(f"{'='*65}\n")

    print(f"📂 Loading checkpoint: {ckpt_path}...")
    model, checkpoint = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()

    if args.tta:
        from novadet.tta import TTAModel
        print(f"✨ Test-Time Augmentation (TTA) active: Scales {args.tta_scales} + Flips + WBF")
        model = TTAModel(
            base_model=model,
            scales=args.tta_scales,
            flips=True,
            iou_threshold=args.nms_threshold,
            score_threshold=args.score_threshold,
            nms_mode=args.nms_mode,
            soft_nms_sigma=args.soft_nms_sigma,
        )

    print(f"📦 Loading VOC2007 '{args.split}' dataloader...")
    if args.split == "test":
        loader = create_test_dataloader(
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=0,
            keep_difficult=True,
        )
    else:
        loader = create_val_dataloader(
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=0,
            year="2007",
            image_set="val",
            keep_difficult=True,
        )

    # Champion protocol: centerness_power=0.0 (pure class logits under TAL)
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
        nms_mode=args.nms_mode,
        soft_nms_sigma=args.soft_nms_sigma,
        soft_nms_min_score=args.soft_nms_min_score,
    )

    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=args.max_batches)
    elapsed = time.time() - t0

    print(f"\n{'='*65}")
    print(f"🏁 EVALUATION SUMMARY ({args.split.upper()} SET)")
    print(f"{'='*65}")
    print(f"• Official VOC2007 11-point mAP:  {results['mAP_11point']:.4f}")
    print(f"• Continuous Area mAP:            {results['mAP_continuous']:.4f}")
    print(f"• Sustained Throughput:           {results['fps']:.2f} FPS ({results['total_images']} images in {elapsed:.1f}s)")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
