#!/usr/bin/env python3
"""
NovaDet Model Export.

Exports the best model checkpoint as TorchScript (.pt) and optionally ONNX.

Usage:
    python export.py                    # Export best model
    python export.py --checkpoint path  # Export specific checkpoint
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from config import CHECKPOINT_DIR, ModelConfig
from novadet.model import NovaDet


def main():
    parser = argparse.ArgumentParser(description='NovaDet Export')
    parser.add_argument('--checkpoint', type=str, default=None, help='Checkpoint path')
    parser.add_argument('--output', type=str, default=None, help='Output path')
    parser.add_argument('--image-size', type=int, default=512, help='Input image size')
    args = parser.parse_args()
    
    # Find checkpoint (prioritize v2 champion, fallback to legacy best or latest)
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        v2_best = Path(CHECKPOINT_DIR) / "novadet_v2_best.pt"
        best_path = Path(CHECKPOINT_DIR) / "novadet_best.pt"
        latest_path = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
        if v2_best.exists():
            ckpt_path = str(v2_best)
        elif best_path.exists():
            ckpt_path = str(best_path)
        else:
            ckpt_path = str(latest_path)
    
    if not Path(ckpt_path).exists():
        print(f"❌ Checkpoint not found: {ckpt_path}")
        return
    
    print(f"📂 Loading checkpoint: {ckpt_path}")
    model, checkpoint = NovaDet.load_checkpoint(ckpt_path, device='cpu')
    model.eval()
    
    # Export TorchScript
    output_path = args.output or str(Path(CHECKPOINT_DIR) / "novadet_exported.pt")
    model.export_torchscript(output_path, image_size=args.image_size)
    
    size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"✅ Exported model: {output_path} ({size_mb:.1f} MB)")
    
    # Print metrics if available
    metrics = checkpoint.get('metrics', {})
    if metrics:
        print(f"   mAP: {metrics.get('mAP', 'N/A')}")


if __name__ == '__main__':
    main()
