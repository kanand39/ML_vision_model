"""Unit tests for MS COCO 80-class dataset, COCOEvaluator, and CUDA AMP Trainer."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from novadet.data.coco_dataset import (
    COCO_CAT_IDS,
    COCO_CAT_ID_TO_CONTIGUOUS,
    COCO_CLASSES,
    CONTIGUOUS_TO_COCO_CAT_ID,
    COCODetectionDataset,
)
from novadet.data.transforms import get_val_transform
from novadet.engine.evaluator import COCOEvaluator
from novadet.engine.trainer import Trainer
from novadet.model import NovaDet
from config import TrainConfig


def _build_synthetic_coco(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 2-image synthetic COCO dataset on disk for deterministic tests."""
    img_dir = tmp_path / "val2017"
    ann_dir = tmp_path / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    images = []
    annotations = []
    ann_id = 1
    for img_id, (w, h, cat_id, bbox) in enumerate(
        [
            (320, 240, 1, [40.0, 30.0, 100.0, 120.0]),   # person (cat_id=1 -> contiguous 1)
            (400, 300, 90, [80.0, 60.0, 120.0, 90.0]),   # toothbrush (cat_id=90 -> contiguous 80)
        ],
        start=101,
    ):
        fname = f"{img_id:012d}.jpg"
        Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8)).save(img_dir / fname)
        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})
        annotations.append(
            {
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }
        )
        ann_id += 1

    categories = [
        {"id": cid, "name": name}
        for cid, name in zip(COCO_CAT_IDS, COCO_CLASSES)
    ]
    ann_path = ann_dir / "instances_val2017.json"
    ann_path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories})
    )
    return img_dir, ann_path


def test_coco_category_id_roundtrip():
    """All 80 COCO classes must roundtrip cleanly between sparse 1..90 IDs and 1..80 labels."""
    assert len(COCO_CLASSES) == 80
    assert len(COCO_CAT_IDS) == 80
    assert COCO_CAT_ID_TO_CONTIGUOUS[1] == 1     # person
    assert COCO_CAT_ID_TO_CONTIGUOUS[90] == 80   # toothbrush
    for cid in COCO_CAT_IDS:
        cont = COCO_CAT_ID_TO_CONTIGUOUS[cid]
        assert 1 <= cont <= 80
        assert CONTIGUOUS_TO_COCO_CAT_ID[cont] == cid


def test_coco_dataset_loads_and_scales_boxes(tmp_path):
    """COCODetectionDataset must convert xywh->xyxy, remap sparse IDs, and preserve orig_size."""
    img_dir, ann_path = _build_synthetic_coco(tmp_path)
    ds = COCODetectionDataset(
        images_dir=img_dir,
        ann_file=ann_path,
        transform=get_val_transform(320),
    )

    assert len(ds) == 2
    img, target = ds[1]  # toothbrush: orig 400x300 -> resized 320x320
    assert img.shape == (3, 320, 320)
    assert target["image_id"] == 102
    assert target["orig_size"] == (300, 400)
    assert target["labels"].tolist() == [80]  # cat_id=90 mapped to contiguous 80
    # get_val_transform(320) uses aspect-preserving letterbox scale = min(320/400, 320/300) = 0.8
    # [80, 60, 200, 150] * 0.8 = [64, 48, 160, 120]
    expected = torch.tensor([[64.0, 48.0, 160.0, 120.0]])
    assert torch.allclose(target["boxes"], expected, atol=1e-2)


def test_coco_evaluator_perfect_predictions_yield_ap_one(tmp_path):
    """Feeding exact ground-truth boxes into COCOEvaluator must yield AP = 1.000."""
    img_dir, ann_path = _build_synthetic_coco(tmp_path)
    ds = COCODetectionDataset(
        images_dir=img_dir,
        ann_file=ann_path,
        transform=get_val_transform(320),
    )

    # Dummy model returning the exact ground-truth boxes in 320x320 coordinates
    gt_by_idx = [ds[i][1] for i in range(len(ds))]

    class _OracleModel:
        def eval(self):
            return self

        def predict(self, images, **kwargs):
            preds = []
            for idx in range(images.shape[0]):
                t = gt_by_idx[idx]
                preds.append(
                    {
                        "boxes": t["boxes"].clone(),
                        "scores": torch.ones(t["boxes"].shape[0]),
                        "labels": t["labels"] - 1,  # 0-indexed prediction labels
                    }
                )
            return preds

    from torch.utils.data import DataLoader
    from novadet.data.dataloader import detection_collate

    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=detection_collate)
    evaluator = COCOEvaluator(ann_file=str(ann_path), device="cpu")
    metrics = evaluator.evaluate(_OracleModel(), loader)

    assert metrics["AP"] == pytest.approx(1.0, abs=1e-3)
    assert metrics["AP50"] == pytest.approx(1.0, abs=1e-3)
    assert metrics["AP75"] == pytest.approx(1.0, abs=1e-3)


def test_trainer_supports_80_classes_and_train_step():
    """Trainer must derive num_classes=80 from model (not hardcoded VOC 20) and step cleanly."""
    model = NovaDet(
        num_classes=80,
        pretrained_backbone=False,
        backbone_type="mobilenet_v3_large",
        fpn_channels=96,
        head_convs=2,
    )
    cfg = TrainConfig()
    cfg.use_tal = True
    cfg.use_quality_focal = True
    trainer = Trainer(train_config=cfg, model=model, device="cpu", use_amp=False)

    assert trainer.criterion.num_classes == 80
    assert trainer.target_assigner.num_classes == 80

    images = torch.randn(2, 3, 256, 256)
    targets = [
        {
            "boxes": torch.tensor([[20.0, 20.0, 100.0, 120.0]], dtype=torch.float32),
            "labels": torch.tensor([80], dtype=torch.long),  # max COCO contiguous label
        },
        {
            "boxes": torch.tensor([[50.0, 60.0, 150.0, 180.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.long),
        },
    ]
    step_metrics = trainer.train_step(images, targets)
    assert np.isfinite(step_metrics["total"])
    assert step_metrics["total"] > 0.0


def test_coco_dataset_compatible_with_mosaic(tmp_path):
    """COCODetectionDataset must implement get_raw() so MosaicDataset wraps it cleanly."""
    from novadet.data.voc_dataset import MosaicDataset
    from novadet.data.transforms import get_train_transform

    img_dir, ann_path = _build_synthetic_coco(tmp_path)
    base_ds = COCODetectionDataset(
        images_dir=img_dir,
        ann_file=ann_path,
        transform=get_train_transform(320),
    )
    mosaic_ds = MosaicDataset(base_ds, image_size=320, mosaic_prob=1.0)
    img, target = mosaic_ds[0]
    assert img.shape == (3, 320, 320)
    assert target["boxes"].ndim == 2 and target["boxes"].shape[1] == 4


def test_coco_checkpoint_save_load_roundtrip(tmp_path):
    """80-class NovaDet checkpoint save/load must preserve num_classes and COCO metrics."""
    model = NovaDet(
        num_classes=80,
        pretrained_backbone=False,
        backbone_type="mobilenet_v3_large",
        fpn_channels=96,
        head_convs=2,
    )
    ckpt_path = tmp_path / "coco_test.pt"
    model.save_checkpoint(str(ckpt_path), epoch=1, metrics={"best_ap": 0.35, "AP": 0.35})
    loaded, meta = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
    assert loaded.num_classes == 80
    assert meta["epoch"] == 1
    assert meta["metrics"]["best_ap"] == pytest.approx(0.35)


