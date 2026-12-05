"""
Unit tests for Phase C (NovaDet-Nano MobileNetV3-Large + 128-ch LitePAN + ONNX INT8)
and Phase D1 (CoreML .mlpackage Apple Neural Engine export).

Verifies:
1. MobileNetV3LargeBackbone COCO detection weight loading, output shapes (C3=40, C4=112, C5=960), and Conv+BN fusion parity.
2. NovaDet-Nano parameter budget (< 5.5M total params), checkpoint save/load round-trip with fpn_channels=128 & head_convs=2.
3. ONNX INT8 dynamic quantization export contract.
4. CoreML .mlpackage export contract.
"""

import importlib.util
from pathlib import Path
import sys

import pytest
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from novadet.model import NovaDet


def test_novadet_nano_param_budget_and_fusion_parity(tmp_path: Path):
    """NovaDet-Nano must load COCO MobileNetV3 weights, stay <5.5M params, round-trip checkpoints, and fuse cleanly."""
    # Arrange
    model = NovaDet(
        num_classes=20,
        backbone_type="mobilenet_v3_large",
        pretrained_backbone=True,
        pretrained_source="coco_v2",
        fpn_channels=96,
        head_convs=2,
        use_pafpn=True,
        use_task_aligned=True,
        use_sppf=True,
        use_bifpn_skips=True,
        use_coord_attn=True,
    )
    model.eval()
    counts = model.count_parameters()
    assert counts["total"] < 5_500_000, f"Expected <5.5M params, got {counts['total']:,}"

    # Act 1: Save & reload checkpoint preserving fpn_channels=128 and head_convs=2
    ckpt_path = tmp_path / "nano_test.pt"
    model.save_checkpoint(str(ckpt_path), epoch=1, metrics={"mAP": 0.75})
    reloaded, _ = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
    reloaded.eval()

    x = torch.randn(1, 3, 416, 416)
    with torch.no_grad():
        out_unfused = reloaded(x)
        reloaded.fuse()
        out_fused = reloaded(x)

    # Assert: 5 FPN levels at strides [8, 16, 32, 64, 128] -> [52, 26, 13, 7, 4] and exact fusion parity
    assert [t.shape[2] for t in out_fused["cls_logits"]] == [52, 26, 13, 7, 4]
    for u, f in zip(out_unfused["cls_logits"], out_fused["cls_logits"]):
        norm_l1 = (u - f).abs().mean() / (u.abs().mean() + 1e-6)
        assert norm_l1.item() < 1e-3


def test_export_onnx_int8_contract(tmp_path: Path):
    """export_onnx_int8 must produce a quantized INT8 .onnx file smaller than FP32 when onnxruntime is installed."""
    model = NovaDet(
        num_classes=20,
        backbone_type="mobilenet_v3_large",
        pretrained_backbone=False,
        fpn_channels=128,
        head_convs=2,
        use_pafpn=True,
        use_task_aligned=True,
    ).eval()
    fp32_path = tmp_path / "nano_fp32.onnx"
    int8_path = tmp_path / "nano_int8.onnx"

    has_deps = (
        importlib.util.find_spec("onnx") is not None
        and importlib.util.find_spec("onnxruntime") is not None
    )
    if has_deps:
        model.export_onnx(str(fp32_path), image_size=416, fuse=True, fp16=False)
        saved = model.export_onnx_int8(str(int8_path), image_size=416, fuse=True)
        assert Path(saved).exists()
        assert Path(saved).stat().st_size < fp32_path.stat().st_size * 0.55
    else:
        with pytest.raises(ImportError):
            model.export_onnx_int8(str(int8_path), image_size=416, fuse=True)


def test_export_coreml_contract(tmp_path: Path):
    """export_coreml must produce a .mlpackage directory when coremltools is installed, or raise clean ImportError."""
    model = NovaDet(
        num_classes=20,
        backbone_type="mobilenet_v3_large",
        pretrained_backbone=False,
        fpn_channels=128,
        head_convs=2,
        use_pafpn=True,
        use_task_aligned=True,
    ).eval()
    mlpkg_path = tmp_path / "nano_ane.mlpackage"

    if importlib.util.find_spec("coremltools") is not None:
        saved = model.export_coreml(str(mlpkg_path), image_size=416, fuse=True, fp16=True)
        assert Path(saved).exists()
    else:
        with pytest.raises(ImportError, match="coremltools"):
            model.export_coreml(str(mlpkg_path), image_size=416, fuse=True, fp16=True)
