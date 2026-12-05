"""Multi-backend inference runners for NovaDet (CoreML ANE FP16 & ONNX Runtime).

Provides a unified `.predict(np_image, score_threshold, nms_threshold)` interface
for exported `.mlpackage` and `.onnx` models, enabling 50+ FPS Apple Neural Engine
live demos and zero-PyTorch-forward Raspberry Pi 5 / ARM edge inference.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from novadet.model import FPN_STRIDES
from novadet.postprocess import postprocess_detections


def sort_pyramid_outputs(
    arrays: Sequence[np.ndarray],
    num_classes: int = 20,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Group and sort 15 exported pyramid outputs into (cls, bbox, ctr) P3..P7 lists.

    CoreML MIL flattens tuple outputs into renamed dict keys (`var_1582`, etc.)
    with no guaranteed key ordering. Sorting by channel role (`num_classes`, `4`, `1`)
    and descending spatial height recovers the exact `P3..P7` pyramid contract.
    """
    if len(arrays) != 15:
        raise ValueError(f"Expected 15 pyramid outputs (5 levels x 3 heads), got {len(arrays)}")

    cls_raw, bbox_raw, ctr_raw = [], [], []
    for arr in arrays:
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        c = t.shape[1]
        if c == num_classes:
            cls_raw.append(t)
        elif c == 4:
            bbox_raw.append(t)
        elif c == 1:
            ctr_raw.append(t)
        else:
            raise ValueError(f"Unexpected output channel count {c} for num_classes={num_classes}")

    if not (len(cls_raw) == len(bbox_raw) == len(ctr_raw) == 5):
        raise ValueError(
            f"Incomplete pyramid groups: cls={len(cls_raw)}, bbox={len(bbox_raw)}, ctr={len(ctr_raw)}"
        )

    # Descending spatial height maps cleanly to strides [8, 16, 32, 64, 128] (P3 -> P7)
    cls_list = sorted(cls_raw, key=lambda x: x.shape[2], reverse=True)
    bbox_list = sorted(bbox_raw, key=lambda x: x.shape[2], reverse=True)
    ctr_list = sorted(ctr_raw, key=lambda x: x.shape[2], reverse=True)
    return cls_list, bbox_list, ctr_list


def decode_pyramid_outputs(
    arrays: Sequence[np.ndarray],
    image_size: int,
    num_classes: int = 20,
    score_threshold: float = 0.035,
    nms_threshold: float = 0.5,
    centerness_power: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Decode raw exported 15-tensor pyramid outputs into boxes, scores, and labels."""
    cls_list, bbox_list, ctr_list = sort_pyramid_outputs(arrays, num_classes=num_classes)
    return postprocess_detections(
        cls_list,
        bbox_list,
        ctr_list,
        image_sizes=[(image_size, image_size)],
        strides=FPN_STRIDES,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        centerness_power=centerness_power,
    )[0]


class CoreMLDetector:
    """Apple Neural Engine (CoreML FP16 `.mlpackage`) detector runner."""

    def __init__(self, mlpackage_path: str | Path, image_size: int = 576, num_classes: int = 20):
        # Guard against incompatible pre-installed tensorflow C-ext during coremltools import
        prev_tf = sys.modules.get("tensorflow", _MISSING)
        sys.modules["tensorflow"] = None  # type: ignore[assignment]
        try:
            import coremltools as ct
        finally:
            if prev_tf is _MISSING:
                sys.modules.pop("tensorflow", None)
            else:
                sys.modules["tensorflow"] = prev_tf

        self.model_path = Path(mlpackage_path)
        self.image_size = image_size
        self.num_classes = num_classes
        self.mlmodel = ct.models.MLModel(
            str(self.model_path),
            compute_units=ct.ComputeUnit.ALL,
        )
        spec = self.mlmodel.get_spec()
        self.input_name = spec.description.input[0].name

    def predict(
        self,
        np_image: np.ndarray,
        score_threshold: float = 0.035,
        nms_threshold: float = 0.5,
        centerness_power: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Run ANE inference on a `(1, 3, H, W)` float32 NCHW normalized image."""
        raw_dict = self.mlmodel.predict({self.input_name: np.ascontiguousarray(np_image, dtype=np.float32)})
        return decode_pyramid_outputs(
            list(raw_dict.values()),
            image_size=self.image_size,
            num_classes=self.num_classes,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            centerness_power=centerness_power,
        )


class ONNXDetector:
    """ONNX Runtime CPU/Edge detector runner (supports FP32 & Dynamic INT8)."""

    def __init__(
        self,
        onnx_path: str | Path,
        image_size: int = 576,
        num_classes: int = 20,
        threads: int = 4,
    ):
        import onnxruntime as ort

        self.model_path = Path(onnx_path)
        self.image_size = image_size
        self.num_classes = num_classes
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(
        self,
        np_image: np.ndarray,
        score_threshold: float = 0.035,
        nms_threshold: float = 0.5,
        centerness_power: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Run ONNX Runtime inference on a `(1, 3, H, W)` float32 NCHW normalized image."""
        outputs = self.session.run(None, {self.input_name: np.ascontiguousarray(np_image, dtype=np.float32)})
        return decode_pyramid_outputs(
            outputs,
            image_size=self.image_size,
            num_classes=self.num_classes,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            centerness_power=centerness_power,
        )


_MISSING = object()
