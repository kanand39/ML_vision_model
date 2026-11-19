"""
Targeted Copy-Paste & Rare-Class Augmentation for Object Detection.
Ghiasi et al., CVPR 2021.

Role in architecture: Optional rare-class crop pasting wrapper with strict IoU occlusion
guards (max_occlusion_iou < 0.05) and post-paste horizontal flip parity so existing
ground-truth boxes are never blindly overwritten.
"""

import random
from collections import defaultdict
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from .voc_dataset import _get_raw_sample, _get_sample_labels
from .transforms import IMAGENET_MEAN, IMAGENET_STD


def compute_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes.

    Args:
        boxes1: (N, 4) float tensor
        boxes2: (M, 4) float tensor

    Returns:
        ious: (N, M) float tensor in [0, 1]
    """
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])

    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


class CopyPasteDataset(Dataset):
    """
    Wraps a base dataset and injects ground-truth crops of targeted rare classes
    while enforcing strict occlusion bounds against existing objects.
    """

    def __init__(
        self,
        dataset: Dataset,
        target_classes: tuple[int, ...] = (16, 5, 9, 11, 4),  # plant, bottle, chair, table, boat
        paste_prob: float = 0.4,
        max_pastes: int = 2,
        min_scale: float = 0.5,
        max_scale: float = 1.2,
        image_size: int = 576,
        max_occlusion_iou: float = 0.05,
        max_placement_attempts: int = 10,
    ):
        self.dataset = dataset
        self.target_classes = set(target_classes)
        self.paste_prob = paste_prob
        self.max_pastes = max_pastes
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.image_size = image_size
        self.max_occlusion_iou = max_occlusion_iou
        self.max_placement_attempts = max_placement_attempts

        self.class_to_indices = defaultdict(list)
        self._build_index()

    def _build_index(self):
        for idx in range(len(self.dataset)):
            try:
                labels = _get_sample_labels(self.dataset, idx)
                for l in set(labels):
                    if l in self.target_classes:
                        self.class_to_indices[l].append(idx)
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple:
        if random.random() > self.paste_prob:
            return self.dataset[idx]

        raw_img, raw_target = _get_raw_sample(self.dataset, idx)
        w_orig, h_orig = raw_img.size

        scale_x = self.image_size / float(w_orig)
        scale_y = self.image_size / float(h_orig)
        base_canvas = raw_img.resize((self.image_size, self.image_size), Image.BILINEAR)

        base_boxes = raw_target["boxes"].clone()
        base_labels = raw_target["labels"].clone()

        if base_boxes.shape[0] > 0:
            base_boxes[:, [0, 2]] *= scale_x
            base_boxes[:, [1, 3]] *= scale_y

        occupied_boxes = base_boxes.clone()
        pasted_boxes = []
        pasted_labels = []

        num_pastes = random.randint(1, self.max_pastes)
        for _ in range(num_pastes):
            target_cls = random.choice(list(self.target_classes))
            donor_candidates = self.class_to_indices[target_cls]
            if not donor_candidates:
                continue

            donor_idx = random.choice(donor_candidates)
            donor_img, donor_target = _get_raw_sample(self.dataset, donor_idx)

            d_boxes = donor_target["boxes"]
            d_labels = donor_target["labels"]
            match_mask = d_labels == target_cls
            if not match_mask.any():
                continue

            matching_indices = torch.nonzero(match_mask).squeeze(1).tolist()
            chosen_box_idx = random.choice(matching_indices)
            b = d_boxes[chosen_box_idx].int().tolist()
            bx1, by1 = max(0, b[0]), max(0, b[1])
            bx2, by2 = min(donor_img.width, b[2]), min(donor_img.height, b[3])

            bw, bh = bx2 - bx1, by2 - by1
            if bw < 12 or bh < 12:
                continue

            crop = donor_img.crop((bx1, by1, bx2, by2))
            if random.random() > 0.5:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)

            scale_factor = random.uniform(self.min_scale, self.max_scale)
            new_bw = max(8, int(bw * scale_factor))
            new_bh = max(8, int(bh * scale_factor))
            if new_bw >= self.image_size or new_bh >= self.image_size:
                continue

            max_x = self.image_size - new_bw
            max_y = self.image_size - new_bh

            # Try candidate placements until one satisfies max_occlusion_iou < threshold
            placed_box = None
            for _ in range(self.max_placement_attempts):
                paste_x = random.randint(0, max(0, max_x))
                paste_y = random.randint(0, max(0, max_y))
                cand_box = torch.tensor(
                    [[float(paste_x), float(paste_y), float(paste_x + new_bw), float(paste_y + new_bh)]],
                    dtype=torch.float32,
                )
                if occupied_boxes.shape[0] == 0:
                    placed_box = cand_box[0]
                    break
                ious = compute_box_iou(cand_box, occupied_boxes)
                # Also verify containment ratio (fraction of existing box covered by crop)
                inter_lt = torch.max(cand_box[:, None, :2], occupied_boxes[None, :, :2])
                inter_rb = torch.min(cand_box[:, None, 2:], occupied_boxes[None, :, 2:])
                inter_wh = (inter_rb - inter_lt).clamp(min=0)
                inter_area = inter_wh[:, :, 0] * inter_wh[:, :, 1]
                occ_area = (
                    (occupied_boxes[:, 2] - occupied_boxes[:, 0]).clamp(min=1.0)
                    * (occupied_boxes[:, 3] - occupied_boxes[:, 1]).clamp(min=1.0)
                )
                max_cover = (inter_area / occ_area[None, :]).max().item()

                if ious.max().item() < self.max_occlusion_iou and max_cover < self.max_occlusion_iou:
                    placed_box = cand_box[0]
                    break

            if placed_box is None:
                continue

            crop = crop.resize((new_bw, new_bh), Image.BILINEAR)
            base_canvas.paste(crop, (int(placed_box[0].item()), int(placed_box[1].item())))
            pasted_boxes.append(placed_box)
            pasted_labels.append(torch.tensor(target_cls, dtype=torch.long))
            occupied_boxes = torch.cat([occupied_boxes, placed_box.unsqueeze(0)], dim=0)

        if len(pasted_boxes) > 0:
            p_boxes_t = torch.stack(pasted_boxes, dim=0)
            p_labels_t = torch.stack(pasted_labels, dim=0)
            all_boxes = torch.cat([base_boxes, p_boxes_t], dim=0)
            all_labels = torch.cat([base_labels, p_labels_t], dim=0)
        else:
            all_boxes = base_boxes
            all_labels = base_labels

        # Preserve random horizontal flip parity on the composite image
        if random.random() < 0.5:
            base_canvas = base_canvas.transpose(Image.FLIP_LEFT_RIGHT)
            if all_boxes.shape[0] > 0:
                x1 = all_boxes[:, 0].clone()
                x2 = all_boxes[:, 2].clone()
                all_boxes[:, 0] = self.image_size - x2
                all_boxes[:, 2] = self.image_size - x1

        tensor_img = TF.to_tensor(base_canvas)
        tensor_img = TF.normalize(tensor_img, IMAGENET_MEAN, IMAGENET_STD)

        return tensor_img, {
            "boxes": all_boxes,
            "labels": all_labels,
            "image_id": idx,
        }

    def get_raw(self, idx: int) -> tuple[Image.Image, dict]:
        """Delegate raw sample retrieval to underlying base dataset."""
        return _get_raw_sample(self.dataset, idx)

    def get_labels(self, idx: int) -> list[int]:
        """Delegate fast XML label retrieval to underlying base dataset."""
        return _get_sample_labels(self.dataset, idx)
