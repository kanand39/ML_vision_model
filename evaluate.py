#!/usr/bin/env python3
"""
NovaDet Evaluation Script.

Standalone evaluation on the VOC validation set.

Usage:
    python evaluate.py                           # Evaluate best model
    python evaluate.py --checkpoint path/to/pt   # Evaluate specific checkpoint
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import CHECKPOINT_DIR, ModelConfig, get_device
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator


def main():
    parser = argparse.ArgumentParser(description='NovaDet Evaluation')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--image-size', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-batches', type=int, default=None, help='Limit eval batches')
    args = parser.parse_args()
    
    device = get_device()
    
    # Find checkpoint
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        best = Path(CHECKPOINT_DIR) / "novadet_best.pt"
        latest = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
        ckpt_path = str(best if best.exists() else latest)
    
    if not Path(ckpt_path).exists():
        print(f"❌ No checkpoint found. Train the model first.")
        return
    
    print(f"📂 Loading: {ckpt_path}")
    model, checkpoint = NovaDet.load_checkpoint(ckpt_path, device=device)
    
    print("📦 Loading validation data...")
    val_loader = create_val_dataloader(
        image_size=args.image_size,
        batch_size=args.batch_size,
    )
    
    evaluator = Evaluator(num_classes=ModelConfig().num_classes, device=device)
    results = evaluator.evaluate(model, val_loader, max_batches=args.max_batches)
    
    print(f"\n🎯 Final mAP@0.5: {results['mAP']:.4f}")
    print(f"⚡ FPS: {results['fps']:.1f}")


if __name__ == '__main__':
    main()
