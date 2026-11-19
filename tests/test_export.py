"""
Unit tests for NovaDet production export pipelines (Fused TorchScript FP32/FP16 and ONNX).

Verifies:
1. Flat tensor output wrapper parity with NovaDet.forward() dict outputs.
2. Fused Conv+BN TorchScript FP32 export reload & numerical parity.
3. Fused Conv+BN TorchScript FP16 export size reduction & dtype parity.
4. ONNX export contract (either valid ONNX file or actionable ImportError when onnx is absent).
"""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from novadet.model import NovaDet


def _build_small_model() -> NovaDet:
    """Create a lightweight NovaDet instance (no pretrained download) for fast unit tests."""
    model = NovaDet(
        num_classes=20,
        backbone_type="resnet50",
        pretrained_backbone=False,
        fpn_channels=256,
        use_pafpn=True,
        use_task_aligned=True,
    )
    model.eval()
    return model


def test_export_torchscript_fused_fp32_parity(tmp_path: Path):
    """Fused FP32 TorchScript export must match unfused eager forward output."""
    # Arrange
    model = _build_small_model()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        ref = model(x)
    ref_flat = tuple(ref["cls_logits"]) + tuple(ref["bbox_pred"]) + tuple(ref["centerness"])
    out_path = tmp_path / "novadet_fp32.pt"

    # Act
    saved = model.export_torchscript(str(out_path), image_size=256, fuse=True, fp16=False)
    loaded = torch.jit.load(saved, map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        actual_flat = loaded(x)

    # Assert
    assert Path(saved).exists()
    assert len(actual_flat) == len(ref_flat) == 15
    for r, a in zip(ref_flat, actual_flat):
        assert a.shape == r.shape
        norm_l1 = (r - a).abs().mean() / (r.abs().mean() + 1e-6)
        assert norm_l1.item() < 1e-3


def test_export_torchscript_fused_fp16_size_and_dtype(tmp_path: Path):
    """Fused FP16 TorchScript export must halve artifact size and emit float16 tensors."""
    # Arrange
    model_fp32 = _build_small_model()
    model_fp16 = _build_small_model()
    p32 = tmp_path / "model_fp32.pt"
    p16 = tmp_path / "model_fp16.pt"

    # Act
    model_fp32.export_torchscript(str(p32), image_size=256, fuse=True, fp16=False)
    model_fp16.export_torchscript(str(p16), image_size=256, fuse=True, fp16=True)

    loaded_16 = torch.jit.load(str(p16), map_location="cpu")
    with torch.no_grad():
        out_16 = loaded_16(torch.randn(1, 3, 256, 256, dtype=torch.float16))

    # Assert
    assert p16.stat().st_size < p32.stat().st_size * 0.6
    assert len(out_16) == 15
    assert all(t.dtype == torch.float16 for t in out_16)


def test_export_onnx_contract(tmp_path: Path):
    """export_onnx must either produce a non-empty .onnx file or raise a clear ImportError."""
    # Arrange
    model = _build_small_model()
    out_path = tmp_path / "novadet.onnx"
    has_onnx = importlib.util.find_spec("onnx") is not None

    # Act & Assert
    if has_onnx:
        saved = model.export_onnx(str(out_path), image_size=256, fuse=True, fp16=False)
        assert Path(saved).exists()
        assert Path(saved).stat().st_size > 1024
    else:
        with pytest.raises(ImportError, match="pip install onnx"):
            model.export_onnx(str(out_path), image_size=256, fuse=True, fp16=False)
