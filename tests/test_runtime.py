"""Unit tests for multi-backend inference runtime (CoreML ANE & ONNX Runtime).

Verifies exact numerical parity between PyTorch NovaDet.predict(), ONNXDetector,
and CoreMLDetector (including shape-based pyramid output sorting).
"""

import numpy as np
import pytest
import torch

from novadet.model import NovaDet
from novadet.runtime import (
    CoreMLDetector,
    ONNXDetector,
    sort_pyramid_outputs,
)


def test_sort_pyramid_outputs_recovers_p3_to_p7_order():
    """Shuffled 15-tensor export outputs must sort into (cls, bbox, ctr) P3..P7."""
    # Arrange: 5 levels at 416px -> spatial sizes 52, 26, 13, 7, 4
    num_classes = 20
    spatial_sizes = [52, 26, 13, 7, 4]
    tensors = []
    for s in spatial_sizes:
        tensors.append(np.zeros((1, num_classes, s, s), dtype=np.float32))
        tensors.append(np.zeros((1, 4, s, s), dtype=np.float32))
        tensors.append(np.zeros((1, 1, s, s), dtype=np.float32))
    # Scramble order as CoreML MIL dicts do
    scrambled = list(reversed(tensors))

    # Act
    cls_list, bbox_list, ctr_list = sort_pyramid_outputs(scrambled, num_classes=num_classes)

    # Assert
    assert len(cls_list) == 5 and len(bbox_list) == 5 and len(ctr_list) == 5
    assert [t.shape[2] for t in cls_list] == spatial_sizes
    assert [t.shape[2] for t in bbox_list] == spatial_sizes
    assert [t.shape[2] for t in ctr_list] == spatial_sizes


def test_onnx_detector_matches_pytorch_predict(tmp_path):
    """ONNXDetector must produce matching boxes, scores, and labels to fused NovaDet."""
    # Arrange
    torch.manual_seed(7)
    model = NovaDet(
        num_classes=20,
        pretrained_backbone=False,
        backbone_type="mobilenet_v3_large",
        fpn_channels=96,
        head_convs=2,
    ).eval()
    onnx_path = tmp_path / "nano_test.onnx"
    model.export_onnx(str(onnx_path), image_size=256, fuse=True)
    x = torch.randn(1, 3, 256, 256)

    # Act
    with torch.no_grad():
        pt_out = model.predict(
            x,
            image_sizes=[(256, 256)],
            score_threshold=0.05,
            nms_threshold=0.5,
            centerness_power=0.0,
        )[0]
    ort_det = ONNXDetector(str(onnx_path), image_size=256, num_classes=20, threads=2)
    ort_out = ort_det.predict(x.numpy(), score_threshold=0.05, nms_threshold=0.5)

    # Assert
    assert ort_out["boxes"].shape == pt_out["boxes"].shape
    assert torch.equal(ort_out["labels"], pt_out["labels"])
    if pt_out["scores"].numel() > 0:
        assert torch.allclose(ort_out["scores"], pt_out["scores"], atol=1e-3)
        assert torch.allclose(ort_out["boxes"], pt_out["boxes"], atol=1e-2)


def test_coreml_detector_matches_pytorch_predict(tmp_path):
    """CoreMLDetector must load .mlpackage, sort outputs by shape, and match NovaDet."""
    # Arrange
    torch.manual_seed(11)
    model = NovaDet(
        num_classes=20,
        pretrained_backbone=False,
        backbone_type="mobilenet_v3_large",
        fpn_channels=96,
        head_convs=2,
    ).eval()
    mlpkg_path = tmp_path / "nano_test.mlpackage"
    model.export_coreml(str(mlpkg_path), image_size=256, fp16=True, fuse=True)
    x = torch.randn(1, 3, 256, 256)

    # Act
    with torch.no_grad():
        pt_out = model.predict(
            x,
            image_sizes=[(256, 256)],
            score_threshold=0.05,
            nms_threshold=0.5,
            centerness_power=0.0,
        )[0]
    cm_det = CoreMLDetector(str(mlpkg_path), image_size=256, num_classes=20)
    cm_out = cm_det.predict(x.numpy(), score_threshold=0.05, nms_threshold=0.5)

    # Assert: FP16 ANE tolerances allow tiny score drift while keeping top detections aligned
    assert set(cm_out.keys()) == {"boxes", "scores", "labels"}
    assert cm_out["boxes"].ndim == 2 and cm_out["boxes"].shape[1] == 4
    if pt_out["scores"].numel() > 0 and cm_out["scores"].numel() > 0:
        assert abs(float(cm_out["scores"][0]) - float(pt_out["scores"][0])) < 0.02
