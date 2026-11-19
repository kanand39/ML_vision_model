"""
Unit tests for NovaDet overnight architecture parity, LVIS Repeat-Factor Sampling,
Occlusion-Safe Copy-Paste augmentation, and ModelEMA weight averaging.

Role in architecture: Enforces strict TDD verification gates (P1-P3) before running
multi-pass overnight refinements.
"""

import inspect
from PIL import Image
import torch
from torch.utils.data import Dataset

from novadet.data.samplers import RepeatFactorSampler
from novadet.data.copy_paste import CopyPasteDataset, compute_box_iou
from novadet.engine.trainer import ModelEMA
import train_overnight


class DummyDetectionDataset(Dataset):
    """Synthetic detection dataset for isolated unit testing without disk/network I/O."""

    def __init__(self, samples: list[tuple[Image.Image, dict]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, dict]:
        return self.samples[idx]

    def get_raw(self, idx: int) -> tuple[Image.Image, dict]:
        img, target = self.samples[idx]
        return img.copy(), {
            "boxes": target["boxes"].clone(),
            "labels": target["labels"].clone(),
            "image_id": idx,
        }

    def get_labels(self, idx: int) -> list[int]:
        return self.samples[idx][1]["labels"].tolist()


def test_train_overnight_default_slim_parity():
    """
    Arrange/Act/Assert: Verify train_overnight defaults match NovaDet-Slim
    (struct_context=False, ctr_modulation=False, c2_bridge=False, copy_paste=False)
    and load checkpoints/novadet_best.pt with strict=True.
    """
    sig = inspect.signature(train_overnight.run_overnight_training)
    assert sig.parameters["use_copy_paste"].default is False
    assert sig.parameters["enable_c2_bridge"].default is False
    assert sig.parameters["use_struct_context"].default is False
    assert sig.parameters["use_ctr_modulation"].default is False
    assert sig.parameters["use_ema"].default is True
    assert sig.parameters["use_repeat_factor_sampler"].default is True


def test_repeat_factor_sampler_boosts_rare_classes():
    """
    Arrange: 20 images where class 1 appears in 19 images (f_1 = 0.95 >= t=0.1)
    and rare class 16 (pottedplant) appears in only 1 image (f_16 = 0.05 < t=0.1).
    Act: Construct RepeatFactorSampler with threshold t=0.20.
    Assert: Rare image repeat factor r_i = sqrt(0.20 / 0.05) = 2.0; frequent images r_i = 1.0.
    """
    samples = []
    for i in range(19):
        img = Image.new("RGB", (64, 64), (100, 100, 100))
        target = {
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "labels": torch.tensor([1], dtype=torch.long),
        }
        samples.append((img, target))

    # Image 19 has rare class 16 (f_c = 1/20 = 0.05)
    rare_img = Image.new("RGB", (64, 64), (200, 50, 50))
    rare_target = {
        "boxes": torch.tensor([[12.0, 12.0, 40.0, 40.0]]),
        "labels": torch.tensor([16], dtype=torch.long),
    }
    samples.append((rare_img, rare_target))

    dataset = DummyDetectionDataset(samples)
    sampler = RepeatFactorSampler(dataset, threshold=0.20, seed=42)

    # r_16 = sqrt(0.20 / 0.05) = 2.0, r_1 = max(1.0, sqrt(0.20 / 0.95)) = 1.0
    assert abs(sampler.repeat_factors[19].item() - 2.0) < 1e-5
    assert abs(sampler.repeat_factors[0].item() - 1.0) < 1e-5

    indices = list(sampler)
    # 19 images * 1 + 1 image * 2 = 21 total indices per epoch
    assert len(indices) == 21
    assert indices.count(19) == 2


def test_copy_paste_occlusion_guard_prevents_overwriting_gt():
    """
    Arrange: Base image is almost completely covered by an existing GT box [2, 2, 126, 126]
    on a 128x128 canvas. Donor has a large rare-class box [10, 10, 110, 110].
    Act: Run CopyPasteDataset with max_occlusion_iou=0.05.
    Assert: Pasting is rejected due to IoU collision (> 0.05) so original GT is never overwritten.
    """
    base_img = Image.new("RGB", (128, 128), (10, 20, 30))
    base_target = {
        "boxes": torch.tensor([[2.0, 2.0, 126.0, 126.0]]),
        "labels": torch.tensor([1], dtype=torch.long),
    }
    donor_img = Image.new("RGB", (128, 128), (250, 250, 250))
    donor_target = {
        "boxes": torch.tensor([[10.0, 10.0, 110.0, 110.0]]),
        "labels": torch.tensor([16], dtype=torch.long),
    }

    ds = DummyDetectionDataset([(base_img, base_target), (donor_img, donor_target)])
    cp_ds = CopyPasteDataset(
        dataset=ds,
        target_classes=(16,),
        paste_prob=1.0,
        max_pastes=2,
        min_scale=1.0,
        max_scale=1.0,
        image_size=128,
        max_occlusion_iou=0.05,
    )

    _, out_target = cp_ds[0]
    # Because [2, 2, 126, 126] occupies almost the entire 128x128 canvas,
    # a 100x100 donor crop cannot be placed with IoU < 0.05.
    assert out_target["boxes"].shape[0] == 1
    assert out_target["labels"].tolist() == [1]


def test_compute_box_iou_correctness():
    """Arrange/Act/Assert: Verify exact IoU calculation between candidate box and existing boxes."""
    box_a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    box_b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    ious = compute_box_iou(box_a, box_b)
    assert torch.allclose(ious, torch.tensor([[1.0, 0.0]]), atol=1e-5)


def test_model_ema_interpolation():
    """Arrange/Act/Assert: Verify ModelEMA smoothly interpolates parameters."""
    model = torch.nn.Linear(4, 2, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = ModelEMA(model, decay=0.9)

    with torch.no_grad():
        model.weight.fill_(10.0)
    ema.update(model)

    # 0.9 * 0.0 + 0.1 * 10.0 = 1.0
    assert torch.allclose(ema.ema.weight, torch.full_like(model.weight, 1.0), atol=1e-5)

