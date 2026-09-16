#!/usr/bin/env python3
"""
NovaDet Training Script.

Single training run with evaluation and plotting.

Usage:
    python train.py                     # Default 5-min run
    python train.py --time-limit 1800   # 30-min run
    python train.py --resume            # Resume from checkpoint
"""

import argparse
import os
import sys
import time
import json
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from config import (
    TrainConfig, ModelConfig, EvalConfig, get_device,
    CHECKPOINT_DIR, BENCHMARK_FILE, PLOTS_DIR
)
from novadet.model import NovaDet
from novadet.data.dataloader import create_train_dataloader, create_val_dataloader
from novadet.engine.trainer import Trainer
from novadet.engine.evaluator import Evaluator
from novadet.engine.benchmark import BenchmarkTracker, RunResult
from novadet.viz.plots import generate_all_plots


def main():
    parser = argparse.ArgumentParser(description='NovaDet Training')
    parser.add_argument('--time-limit', type=int, default=300, help='Time limit per run (seconds)')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--image-size', type=int, default=512, help='Input image size')
    parser.add_argument('--eval-batches', type=int, default=20, help='Batches for quick eval')
    parser.add_argument('--no-eval', action='store_true', help='Skip evaluation')
    args = parser.parse_args()
    
    device = get_device()
    print(f"\n🚀 NovaDet Training")
    print(f"   Device: {device}")
    print(f"   Time Limit: {args.time_limit}s")
    print(f"   Batch Size: {args.batch_size}")
    print(f"   Image Size: {args.image_size}")
    
    # Config
    train_config = TrainConfig(
        time_limit_seconds=args.time_limit,
        batch_size=args.batch_size,
        image_size=args.image_size,
    )
    
    # Model
    model = NovaDet(
        num_classes=ModelConfig().num_classes,
        pretrained_backbone=True,
    )
    
    params = model.count_parameters()
    print(f"\n📐 Model Parameters:")
    for k, v in params.items():
        print(f"   {k}: {v:,}")
    
    # Trainer
    trainer = Trainer(model=model, train_config=train_config, device=device)
    
    # Resume if requested
    latest_ckpt = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
    if args.resume and latest_ckpt.exists():
        trainer.load_checkpoint(str(latest_ckpt))
    
    # Data
    print("\n📦 Loading training data...")
    train_loader = create_train_dataloader(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=2,
    )
    print(f"   Training samples: {len(train_loader.dataset)}")
    
    # Train
    print("\n🏋️ Starting training run...")
    run_metrics = trainer.train_one_run(train_loader, time_limit=args.time_limit)
    
    # Save checkpoint
    trainer.save_checkpoint()
    
    # Evaluate
    eval_results = {'mAP': 0.0, 'fps': 0.0, 'per_class': {}}
    
    if not args.no_eval:
        print("\n📊 Evaluating...")
        val_loader = create_val_dataloader(
            image_size=args.image_size,
            batch_size=8,
            num_workers=2,
        )
        
        evaluator = Evaluator(num_classes=ModelConfig().num_classes, device=device)
        eval_results = evaluator.quick_eval(model, val_loader, num_batches=args.eval_batches)
    
    # Compute model size
    ckpt_path = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024) if ckpt_path.exists() else 0
    
    # Track benchmark
    tracker = BenchmarkTracker()
    result = RunResult(
        run_id=run_metrics['run_id'],
        timestamp=run_metrics['timestamp'],
        duration_seconds=run_metrics['duration_seconds'],
        epoch=run_metrics['epoch'],
        avg_loss=run_metrics['avg_loss'],
        final_loss=run_metrics['final_loss'],
        mAP=eval_results.get('mAP', 0.0),
        fps=eval_results.get('fps', 0.0),
        model_size_mb=model_size_mb,
        lr=run_metrics['lr'],
        per_class_ap=eval_results.get('per_class', {}),
    )
    
    is_best = tracker.is_new_best(result)
    tracker.add_result(result)
    
    # Save best model
    if is_best:
        best_path = str(Path(CHECKPOINT_DIR) / "novadet_best.pt")
        trainer.save_checkpoint(path=best_path, metrics={'mAP': eval_results.get('mAP', 0)})
        print(f"🏆 New best model! mAP: {eval_results.get('mAP', 0):.4f}")
    
    # Generate plots
    generate_all_plots()
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Run Summary")
    print(f"{'='*60}")
    print(tracker.get_summary())
    
    return result


if __name__ == '__main__':
    main()
