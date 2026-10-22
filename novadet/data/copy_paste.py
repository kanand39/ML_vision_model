"""
Targeted Copy-Paste & Rare-Class Augmentation for Object Detection.
Ghiasi et al., CVPR 2021.

Extracts ground-truth crops of rare / lagging classes:
- pottedplant (class 16)
- bottle (class 5)
- chair (class 9)
- diningtable (class 11)
- boat (class 4)

Pastes them onto training scenes with scale jitter and boundary safety,
dramatically increasing positive gradient density without changing model architecture
or inference speed.
"""

import random
from collections import defaultdict
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from .voc_dataset import _get_raw_sample
from .transforms import IMAGENET_MEAN, IMAGENET_STD


class CopyPasteDataset(Dataset):
    """
    Wraps a base dataset and injects ground-truth crops of targeted rare classes.
    """
    def __init__(
        self,
        dataset: Dataset,
        target_classes: tuple[int, ...] = (16, 5, 9, 11, 4),  # plant, bottle, chair, table, boat
        paste_prob: float = 0.5,
        max_pastes: int = 3,
        min_scale: float = 0.5,
        max_scale: float = 1.3,
        image_size: int = 576,
    ):
        self.dataset = dataset
        self.target_classes = set(target_classes)
        self.paste_prob = paste_prob
        self.max_pastes = max_pastes
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.image_size = image_size

        # Index dataset to locate images containing target classes
        print(f"📦 Indexing dataset for rare-class copy-paste: targets={sorted(list(self.target_classes))}...")
        self.class_to_indices = defaultdict(list)
        self._build_index()
        print(f"✅ Indexed {len(self.dataset)} images. Found:")
        for cls in sorted(self.target_classes):
            print(f"   • Class {cls}: {len(self.class_to_indices[cls])} source images")

    def _build_index(self):
        # Quick pass to build inverted index
        for idx in range(len(self.dataset)):
            try:
                _, target = _get_raw_sample(self.dataset, idx)
                if 'labels' in target and target['labels'].numel() > 0:
                    labels = target['labels'].tolist()
                    for l in set(labels):
                        if l in self.target_classes:
                            self.class_to_indices[l].append(idx)
            except Exception:
                continue

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple:
        # Check if we should perform copy-paste
        if random.random() > self.paste_prob:
            return self.dataset[idx]

        # Get base sample (raw image and target)
        raw_img, raw_target = _get_raw_sample(self.dataset, idx)
        w_orig, h_orig = raw_img.size

        # Resize base image to image_size x image_size canvas
        scale_x = self.image_size / float(w_orig)
        scale_y = self.image_size / float(h_orig)
        base_canvas = raw_img.resize((self.image_size, self.image_size), Image.BILINEAR)

        base_boxes = raw_target['boxes'].clone()
        base_labels = raw_target['labels'].clone()

        if base_boxes.shape[0] > 0:
            base_boxes[:, [0, 2]] *= scale_x
            base_boxes[:, [1, 3]] *= scale_y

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

            # Find matching boxes in donor
            d_boxes = donor_target['boxes']
            d_labels = donor_target['labels']
            match_mask = d_labels == target_cls
            if not match_mask.any():
                continue

            matching_indices = torch.nonzero(match_mask).squeeze(1).tolist()
            chosen_box_idx = random.choice(matching_indices)
            b = d_boxes[chosen_box_idx].int().tolist()
            bx1, by1, bx2, by2 = max(0, b[0]), max(0, b[1]), min(donor_img.width, b[2]), min(donor_img.height, b[3])

            bw, bh = bx2 - bx1, by2 - by1
            if bw < 12 or bh < 12:
                continue

            # Extract crop
            crop = donor_img.crop((bx1, by1, bx2, by2))

            # Apply random horizontal flip to crop
            if random.random() > 0.5:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)

            # Apply random scale jitter
            scale_factor = random.uniform(self.min_scale, self.max_scale)
            new_bw = max(8, int(bw * scale_factor))
            new_bh = max(8, int(bh * scale_factor))
            if new_bw >= self.image_size or new_bh >= self.image_size:
                continue

            crop = crop.resize((new_bw, new_bh), Image.BILINEAR)

            # Random placement on canvas
            max_x = self.image_size - new_bw
            max_y = self.image_size - new_bh
            paste_x = random.randint(0, max(0, max_x))
            paste_y = random.randint(0, max(0, max_y))

            # Paste crop onto base image
            base_canvas.paste(crop, (paste_x, paste_y))

            pasted_boxes.append(torch.tensor([paste_x, paste_y, paste_x + new_bw, paste_y + new_bh], dtype=torch.float32))
            pasted_labels.append(torch.tensor(target_cls, dtype=torch.long))

        # Combine base and pasted objects
        if len(pasted_boxes) > 0:
            p_boxes_t = torch.stack(pasted_boxes, dim=0)
            p_labels_t = torch.stack(pasted_labels, dim=0)
            all_boxes = torch.cat([base_boxes, p_boxes_t], dim=0)
            all_labels = torch.cat([base_labels, p_labels_t], dim=0)
        else:
            all_boxes = base_boxes
            all_labels = base_labels

        # Convert to normalized tensor
        tensor_img = TF.to_tensor(base_canvas)
        tensor_img = TF.normalize(tensor_img, IMAGENET_MEAN, IMAGENET_STD)

        return tensor_img, {
            'boxes': all_boxes,
            'labels': all_labels,
            'image_id': idx,
        }

    def get_raw(self, idx: int) -> tuple[Image.Image, dict]:
        """Delegate raw sample retrieval to underlying base dataset."""
        return _get_raw_sample(self.dataset, idx)
