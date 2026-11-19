#!/usr/bin/env python3
"""
NovaDet Model Export.

Exports the champion model checkpoint as fused Conv+BN TorchScript (.pt) and/or ONNX (.onnx),
with optional FP16 precision for production deployment.

Usage:
    python export.py                                   # Export fused FP32 TorchScript @ 576px
    python export.py --fp16                            # Export fused FP16 TorchScript (~2x smaller)
    python export.py --format onnx                     # Export fused ONNX (opset 17, dynamic batch)
    python export.py --format all --fp16               # Export both TorchScript and ONNX in FP16
    python export.py --checkpoint checkpoints/foo.pt   # Export a specific checkpoint
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import CHECKPOINT_DIR
from novadet.model import NovaDet


def _resolve_checkpoint(explicit_path: str | None) -> Path:
    """Resolve checkpoint path prioritizing v2 WiSE-FT / v2 champion, then legacy best or latest."""
    if explicit_path:
        return Path(explicit_path)
    for name in ("novadet_v2_wise_ft.pt", "novadet_v2_best.pt", "novadet_best.pt", "novadet_latest.pt"):
        candidate = Path(CHECKPOINT_DIR) / name
        if candidate.exists():
            return candidate
    return Path(CHECKPOINT_DIR) / "novadet_v2_wise_ft.pt"


def main():
    parser = argparse.ArgumentParser(description="NovaDet Production Export (TorchScript / ONNX)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path (.pt)")
    parser.add_argument("--output", type=str, default=None, help="Output path (or stem for --format all)")
    parser.add_argument("--format", type=str, choices=["torchscript", "onnx", "all"], default="torchscript", help="Export format")
    parser.add_argument("--image-size", type=int, default=576, help="Input square resolution (default: 576)")
    parser.add_argument("--fp16", action="store_true", help="Export in float16 precision")
    parser.add_argument("--no-fuse", action="store_true", help="Disable Conv2d+BatchNorm2d fusion")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(args.checkpoint)
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    fuse = not args.no_fuse
    precision_tag = "fp16" if args.fp16 else "fp32"
    base_stem = Path(args.output).with_suffix("") if args.output else Path(CHECKPOINT_DIR) / f"{ckpt_path.stem}_exported_{precision_tag}"

    print(f"📂 Loading checkpoint: {ckpt_path}")
    model, checkpoint = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
    model.eval()

    if args.format in ("torchscript", "all"):
        ts_path = args.output if (args.output and args.format == "torchscript") else f"{base_stem}.pt"
        model.export_torchscript(ts_path, image_size=args.image_size, fuse=fuse, fp16=args.fp16)
        size_mb = Path(ts_path).stat().st_size / (1024 * 1024)
        print(f"✅ TorchScript artifact: {ts_path} ({size_mb:.1f} MB)")

    if args.format in ("onnx", "all"):
        # Reload fresh if TorchScript already fused/casted in-place when running --format all
        if args.format == "all":
            model, _ = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
            model.eval()
        onnx_path = args.output if (args.output and args.format == "onnx") else f"{base_stem}.onnx"
        model.export_onnx(onnx_path, image_size=args.image_size, fuse=fuse, fp16=args.fp16, opset_version=args.opset)
        size_mb = Path(onnx_path).stat().st_size / (1024 * 1024)
        print(f"✅ ONNX artifact: {onnx_path} ({size_mb:.1f} MB)")

    metrics = checkpoint.get("metrics", {})
    if metrics:
        print(f"   Checkpoint metrics: {metrics}")


if __name__ == "__main__":
    main()
