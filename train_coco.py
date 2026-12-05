#!/usr/bin/env python3
"""NovaDet MS COCO 2017 (80-Class) Cloud Training Pipeline.

Designed for Colab Pro (L4 24GB / A100 40GB) with CUDA Automatic Mixed Precision
(bf16/fp16), ModelEMA, Mosaic augmentation, official pycocotools COCOeval, and
disconnect-safe per-epoch checkpointing to Google Drive.

Usage:
    python train_coco.py \
        --data-root /content/coco \
        --save-dir /content/drive/MyDrive/NovaDet_COCO \
        --epochs 12 --batch-size 32 --image-size 576 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from config import TrainConfig, get_device
from novadet.data.coco_dataset import COCODetectionDataset
from novadet.data.dataloader import detection_collate
from novadet.data.transforms import get_train_transform, get_val_transform
from novadet.data.voc_dataset import MosaicDataset
from novadet.engine.evaluator import COCOEvaluator
from novadet.engine.trainer import Trainer
from novadet.model import NovaDet


def build_coco_loaders(
    data_root: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
    use_mosaic: bool = True,
    mosaic_prob: float = 0.5,
) -> tuple[DataLoader, DataLoader, Path]:
    """Create COCO train2017 and val2017 DataLoaders."""
    train_img_dir = data_root / "train2017"
    train_ann = data_root / "annotations" / "instances_train2017.json"
    val_img_dir = data_root / "val2017"
    val_ann = data_root / "annotations" / "instances_val2017.json"

    train_ds = COCODetectionDataset(
        images_dir=train_img_dir,
        ann_file=train_ann,
        transform=get_train_transform(image_size),
        filter_empty=True,
    )
    if use_mosaic:
        train_ds = MosaicDataset(train_ds, image_size=image_size, mosaic_prob=mosaic_prob)

    val_ds = COCODetectionDataset(
        images_dir=val_img_dir,
        ann_file=val_ann,
        transform=get_val_transform(image_size),
        filter_empty=False,
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, batch_size // 2),
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate,
        pin_memory=pin,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader, val_ann


def main():
    parser = argparse.ArgumentParser(description="Train NovaDet on MS COCO 2017 (80 classes)")
    parser.add_argument("--data-root", type=str, default="/content/coco", help="Local NVMe COCO root directory")
    parser.add_argument("--save-dir", type=str, default="checkpoints/coco", help="Directory for Drive/local checkpoints")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50", "resnet101", "convnext_tiny", "mobilenet_v3_large"])
    parser.add_argument("--pretrained-source", type=str, default="coco_v2", choices=["coco_v2", "maskrcnn_coco_v2", "imagenet"])
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--head-convs", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=576)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone-lr-factor", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-mosaic", action="store_true")
    parser.add_argument("--close-mosaic-epochs", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from (or 'auto' to load latest in save-dir)")
    parser.add_argument("--max-batches", type=int, default=None, help="Cap batches per epoch for smoke testing")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run COCOeval on checkpoint")
    args = parser.parse_args()

    device_str = get_device()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = save_dir / "novadet_coco_latest.pt"
    best_ckpt = save_dir / "novadet_coco_best.pt"
    history_path = save_dir / "coco_training_history.json"

    train_loader, val_loader, val_ann = build_coco_loaders(
        Path(args.data_root),
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_mosaic=not args.no_mosaic,
    )

    # Resolve resume checkpoint
    resume_path = None
    if args.resume == "auto" and latest_ckpt.exists():
        resume_path = latest_ckpt
    elif args.resume and args.resume != "auto" and Path(args.resume).exists():
        resume_path = Path(args.resume)

    start_epoch = 1
    best_ap = 0.0
    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text())
            best_ap = max((h.get("AP", 0.0) for h in history), default=0.0)
        except Exception:
            history = []

    if resume_path is not None:
        print(f"📂 Resuming 80-class NovaDet from {resume_path}...")
        model, ckpt_meta = NovaDet.load_checkpoint(str(resume_path), device=device_str)
        start_epoch = int(ckpt_meta.get("epoch", 0)) + 1
        best_ap = max(best_ap, float(ckpt_meta.get("metrics", {}).get("best_ap", 0.0)))
    else:
        print(f"✨ Initializing 80-class NovaDet ({args.backbone}, source={args.pretrained_source})...")
        model = NovaDet(
            num_classes=80,
            backbone_type=args.backbone,
            pretrained_backbone=True,
            pretrained_source=args.pretrained_source,
            fpn_channels=args.fpn_channels,
            head_convs=args.head_convs,
            use_pafpn=True,
            use_task_aligned=True,
            use_sppf=True,
            use_bifpn_skips=True,
            use_coord_attn=True,
            use_struct_context=False,
            use_dense_head=True,
            use_ctr_modulation=False,
            freeze_backbone_stages=1,
        )

    cfg = TrainConfig()
    cfg.learning_rate = args.lr
    cfg.backbone_lr_factor = args.backbone_lr_factor
    cfg.max_epochs = args.epochs
    cfg.use_tal = True
    cfg.use_quality_focal = True
    cfg.use_ema = True
    cfg.ema_decay = 0.999

    trainer = Trainer(
        model=model,
        train_config=cfg,
        device=device_str,
        use_amp=not args.no_amp,
    )
    evaluator = COCOEvaluator(ann_file=str(val_ann), device=device_str)

    if args.eval_only:
        metrics = evaluator.evaluate(trainer.get_eval_model(), val_loader, max_batches=args.max_batches)
        print(f"\n🏁 COCO val2017 | AP: {metrics['AP']:.4f} | AP50: {metrics['AP50']:.4f} | AP75: {metrics['AP75']:.4f}")
        return

    steps_per_epoch = args.max_batches or len(train_loader)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = min(500, max(10, int(0.05 * total_steps)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_lambda)
    if start_epoch > 1:
        # Advance scheduler to match resumed epoch cleanly
        for _ in range((start_epoch - 1) * steps_per_epoch):
            trainer.scheduler.step()

    print(
        f"\n🚀 COCO 80-Class Training | Device: {device_str} | AMP: {trainer.use_amp} ({trainer.amp_dtype}) | "
        f"Epochs: {start_epoch}..{args.epochs} | Batch: {args.batch_size} | Res: {args.image_size}px\n"
    )

    for epoch in range(start_epoch, args.epochs + 1):
        # Close mosaic in final epochs for clean localization
        if hasattr(train_loader.dataset, "mosaic_prob"):
            if epoch > args.epochs - args.close_mosaic_epochs:
                train_loader.dataset.mosaic_prob = 0.0
                print(f"[Epoch {epoch}] Mosaic disabled for final convergence.")

        t0 = time.time()
        loss_sum = 0.0
        n_batches = 0

        for b_idx, (images, targets) in enumerate(train_loader):
            if args.max_batches is not None and b_idx >= args.max_batches:
                break
            step_out = trainer.train_step(images, targets, step_scheduler=True)
            loss_sum += step_out["total"]
            n_batches += 1

            if (b_idx + 1) % 100 == 0 or (b_idx + 1) == steps_per_epoch:
                elapsed = time.time() - t0
                lr_now = trainer.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch:02d}/{args.epochs} | Batch {b_idx+1:4d}/{steps_per_epoch} | "
                    f"LR: {lr_now:.2e} | Loss: {step_out['total']:.4f} (avg {loss_sum/n_batches:.4f}) | "
                    f"{elapsed/n_batches:.3f}s/b"
                )

        epoch_time = time.time() - t0
        eval_metrics = evaluator.evaluate(trainer.get_eval_model(), val_loader, max_batches=args.max_batches)
        ap = eval_metrics["AP"]
        ap50 = eval_metrics["AP50"]
        print(
            f"\n✅ Epoch {epoch:02d} Complete ({epoch_time/60:.1f}m) | "
            f"COCO AP@[.50:.95]: {ap:.4f} | AP50: {ap50:.4f} | AP75: {eval_metrics['AP75']:.4f} | "
            f"AP_S/M/L: {eval_metrics['AP_S']:.3f}/{eval_metrics['AP_M']:.3f}/{eval_metrics['AP_L']:.3f}\n"
        )

        # Save disconnect-safe latest checkpoint
        eval_model = trainer.get_eval_model()
        ckpt_metrics = {"best_ap": max(best_ap, ap), **eval_metrics}
        eval_model.save_checkpoint(
            str(latest_ckpt),
            epoch=epoch,
            metrics=ckpt_metrics,
        )
        if ap > best_ap:
            best_ap = ap
            ckpt_metrics["best_ap"] = best_ap
            eval_model.save_checkpoint(
                str(best_ckpt),
                epoch=epoch,
                metrics=ckpt_metrics,
            )
            print(f"🏆 New Best COCO AP: {best_ap:.4f} -> saved to {best_ckpt}")

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(loss_sum / max(1, n_batches), 5),
                "epoch_min": round(epoch_time / 60.0, 2),
                **{k: round(v, 5) if isinstance(v, float) else v for k, v in eval_metrics.items()},
            }
        )
        history_path.write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
