"""MS COCO 2017 80-class detection dataset for NovaDet.

Handles sparse COCO category IDs (1..90 -> contiguous 1..80 for training,
with exact inverse mapping for official pycocotools COCOeval), crowd/degenerate
box filtering, and original image dimension tracking for coordinate unscaling.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

# Official 80 MS COCO category names in canonical order
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

# Official 80 non-contiguous COCO category IDs (1..90 with 10 gaps)
COCO_CAT_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]

# Training targets use 1-indexed contiguous labels (1..80; 0 = background)
COCO_CAT_ID_TO_CONTIGUOUS = {cid: idx + 1 for idx, cid in enumerate(COCO_CAT_IDS)}
CONTIGUOUS_TO_COCO_CAT_ID = {idx + 1: cid for idx, cid in enumerate(COCO_CAT_IDS)}


class COCODetectionDataset(Dataset):
    """MS COCO 2017 object detection dataset compatible with NovaDet transforms."""

    def __init__(
        self,
        images_dir: str | Path,
        ann_file: str | Path,
        transform: Optional[Callable] = None,
        filter_empty: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.ann_file = Path(ann_file)
        self.transform = transform

        with open(self.ann_file, "r") as f:
            coco = json.load(f)

        anns_by_img: dict[int, list[dict]] = defaultdict(list)
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            cid = ann.get("category_id")
            if cid not in COCO_CAT_ID_TO_CONTIGUOUS:
                continue
            x, y, w, h = ann["bbox"]
            if w <= 1.0 or h <= 1.0:
                continue
            anns_by_img[ann["image_id"]].append(ann)

        self.images = []
        for img_info in coco.get("images", []):
            if filter_empty and len(anns_by_img.get(img_info["id"], [])) == 0:
                continue
            self.images.append(img_info)

        self.anns_by_img = anns_by_img

    def __len__(self) -> int:
        return len(self.images)

    def get_raw(self, idx: int) -> tuple[Image.Image, dict]:
        """Return un-transformed (PIL.Image, target) for MosaicDataset compatibility."""
        img_info = self.images[idx]
        img_id = int(img_info["id"])
        img_path = self.images_dir / img_info["file_name"]
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        boxes = []
        labels = []
        for ann in self.anns_by_img.get(img_id, []):
            x, y, w, h = ann["bbox"]
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(orig_w), float(x + w))
            y2 = min(float(orig_h), float(y + h))
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(COCO_CAT_ID_TO_CONTIGUOUS[ann["category_id"]])

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": img_id,
            "orig_size": (orig_h, orig_w),
        }
        return image, target

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        image, target = self.get_raw(idx)
        img_id = target["image_id"]
        orig_size = target["orig_size"]

        if self.transform is not None:
            image, target = self.transform(image, target)

        # Ensure metadata survives transforms that construct a fresh target dict
        target["image_id"] = img_id
        target["orig_size"] = orig_size

        return image, target
