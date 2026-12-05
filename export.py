#!/usr/bin/env python3
"""
NovaDet Model Export.

Exports checkpoints as fused Conv+BN TorchScript (.pt), ONNX (.onnx),
dynamically quantized INT8 ONNX (.onnx for Raspberry Pi 5 / ARM CPU),
or Apple Neural Engine CoreML (.mlpackage).

Usage:
    python export.py                                   # Export fused FP32 TorchScript @ 576px
    python export.py --fp16                            # Export fused FP16 TorchScript (~2x smaller)
    python export.py --format onnx                     # Export fused ONNX (opset 17, dynamic batch)
    python export.py --format onnx_int8 --image-size 416  # Export INT8 ONNX for RPi 5 / ARM CPU
    python export.py --format coreml                   # Export FP16 CoreML .mlpackage for Apple ANE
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


def _dir_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description="NovaDet Production Export (TorchScript / ONNX / INT8 / CoreML)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path (.pt)")
    parser.add_argument("--output", type=str, default=None, help="Output path (or stem for --format all)")
    parser.add_argument(
        "--format",
        type=str,
        choices=["torchscript", "onnx", "onnx_int8", "coreml", "all"],
        default="torchscript",
        help="Export format",
    )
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

    def _fresh_model():
        m, ck = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
        m.eval()
        return m, ck

    print(f"📂 Loading checkpoint: {ckpt_path}")
    model, checkpoint = _fresh_model()

    if args.format in ("torchscript", "all"):
        ts_path = args.output if (args.output and args.format == "torchscript") else f"{base_stem}.pt"
        model.export_torchscript(ts_path, image_size=args.image_size, fuse=fuse, fp16=args.fp16)
        print(f"✅ TorchScript artifact: {ts_path} ({_dir_size_mb(Path(ts_path)):.2f} MB)")

    if args.format in ("onnx", "all"):
        if args.format == "all":
            model, _ = _fresh_model()
        onnx_path = args.output if (args.output and args.format == "onnx") else f"{base_stem}.onnx"
        model.export_onnx(onnx_path, image_size=args.image_size, fuse=fuse, fp16=args.fp16, opset_version=args.opset)
        print(f"✅ ONNX artifact: {onnx_path} ({_dir_size_mb(Path(onnx_path)):.2f} MB)")

    if args.format in ("onnx_int8", "all"):
        if args.format == "all":
            model, _ = _fresh_model()
        int8_path = args.output if (args.output and args.format == "onnx_int8") else f"{Path(CHECKPOINT_DIR) / ckpt_path.stem}_int8.onnx"
        model.export_onnx_int8(int8_path, image_size=args.image_size, fuse=fuse, opset_version=args.opset)
        print(f"✅ ONNX INT8 artifact: {int8_path} ({_dir_size_mb(Path(int8_path)):.2f} MB)")

    if args.format in ("coreml", "all"):
        if args.format == "all":
            model, _ = _fresh_model()
        cml_path = args.output if (args.output and args.format == "coreml") else f"{Path(CHECKPOINT_DIR) / ckpt_path.stem}_ane.mlpackage"
        model.export_coreml(cml_path, image_size=args.image_size, fuse=fuse, fp16=True)
        print(f"✅ CoreML ANE artifact: {cml_path} ({_dir_size_mb(Path(cml_path)):.2f} MB)")

    metrics = checkpoint.get("metrics", {})
    if metrics:
        print(f"   Checkpoint metrics: {metrics}")


if __name__ == "__main__":
    main()
