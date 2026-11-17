"""
NovaDet VOC Dataset.

Custom PyTorch Dataset wrapping Pascal VOC 2012 for object detection.
Handles XML annotation parsing, auto-download, and target formatting.
"""

import torch
import bisect
from torch.utils.data import Dataset, ConcatDataset
from torchvision.datasets import VOCDetection
from PIL import Image
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import VOC_CLASSES, DATA_DIR


class VOCDataset(Dataset):
    """
    Pascal VOC 2012 dataset for object detection.
    
    Each sample returns:
        - image: PIL Image or transformed tensor
        - target: dict with 'boxes' (N, 4) and 'labels' (N,)
    
    Args:
        root: Data directory path
        year: VOC year ('2012' or '2007')
        image_set: 'train', 'val', or 'trainval'
        transform: Optional transform callable
        download: Auto-download dataset
    """
    
    CLASS_TO_IDX = {cls: idx + 1 for idx, cls in enumerate(VOC_CLASSES)}  # 1-indexed
    
    def __init__(
        self,
        root: str = None,
        year: str = "2007",
        image_set: str = "train",
        transform=None,
        download: bool = True,
        keep_difficult: bool = False,
        teacher_cache_path: str = None,
    ):
        self.root = root or str(DATA_DIR)
        self.transform = transform
        self.image_set = image_set
        self.year = year
        self.keep_difficult = keep_difficult
        self.teacher_cache = None
        if teacher_cache_path is not None:
            cache_p = Path(teacher_cache_path)
            if cache_p.exists():
                import json
                print(f"📖 Loading teacher cache from {cache_p} for VOC{year} ({image_set})...")
                with open(cache_p) as f:
                    self.teacher_cache = json.load(f)
            else:
                print(f"⚠️ Teacher cache path not found: {cache_p}")
        
        # Download and load VOC
        self.voc = VOCDetection(
            root=self.root,
            year=year,
            image_set=image_set,
            download=download,
        )
    
    def __len__(self) -> int:
        return len(self.voc)
    
    def __getitem__(self, idx: int) -> tuple:
        """
        Get a single sample.
        
        Returns:
            image: PIL Image (or tensor if transform applied)
            target: dict with:
                'boxes': (N, 4) float tensor [x1, y1, x2, y2]
                'labels': (N,) long tensor (1-indexed class labels)
                'difficult': (N,) uint8 tensor (optional, if keep_difficult=True)
                'image_id': int
        """
        image, annotation = self.voc[idx]
        
        # Parse annotation
        target = self._parse_annotation(annotation)
        target['image_id'] = idx

        # Attach teacher pseudo-labels if available
        if self.teacher_cache is not None:
            img_stem = Path(self.voc.images[idx]).stem
            key = f"{self.year}_{img_stem}"
            t_data = self.teacher_cache.get(key, None)
            if t_data is not None and len(t_data.get("boxes", [])) > 0:
                target['teacher_boxes'] = torch.as_tensor(t_data["boxes"], dtype=torch.float32)
                target['teacher_scores'] = torch.as_tensor(t_data["scores"], dtype=torch.float32)
                target['teacher_labels'] = torch.as_tensor(t_data["labels"], dtype=torch.long)
            else:
                target['teacher_boxes'] = torch.zeros((0, 4), dtype=torch.float32)
                target['teacher_scores'] = torch.zeros((0,), dtype=torch.float32)
                target['teacher_labels'] = torch.zeros((0,), dtype=torch.long)
        
        # Apply transforms
        if self.transform is not None:
            image, target = self.transform(image, target)
        
        return image, target
    
    def _parse_annotation(self, annotation: dict) -> dict:
        """
        Parse VOC XML annotation dict into detection targets.
        
        Returns dict with 'boxes', 'labels', and optional 'difficult' tensors.
        """
        objects = annotation.get('annotation', {}).get('object', [])
        
        # Handle single object (VOC returns dict instead of list)
        if isinstance(objects, dict):
            objects = [objects]
        
        boxes = []
        labels = []
        difficult = []
        
        for obj in objects:
            is_diff = int(obj.get('difficult', 0))
            if is_diff == 1 and not self.keep_difficult:
                continue
            
            name = obj['name']
            if name not in self.CLASS_TO_IDX:
                continue
            
            bbox = obj['bndbox']
            x1 = float(bbox['xmin'])
            y1 = float(bbox['ymin'])
            x2 = float(bbox['xmax'])
            y2 = float(bbox['ymax'])
            
            # Validate box
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.CLASS_TO_IDX[name])
                difficult.append(is_diff)
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
            difficult = torch.zeros((0,), dtype=torch.uint8)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)
            difficult = torch.tensor(difficult, dtype=torch.uint8)
        
        target = {'boxes': boxes, 'labels': labels}
        if self.keep_difficult:
            target['difficult'] = difficult
        return target
    
    def get_raw(self, idx: int) -> tuple[Image.Image, dict]:
        """Get raw un-transformed PIL image and targets."""
        image, annotation = self.voc[idx]
        target = self._parse_annotation(annotation)
        target['image_id'] = idx
        return image, target

    def get_labels(self, idx: int) -> list[int]:
        """Parse only XML class labels for idx without loading PIL image from disk."""
        xml_path = self.voc.annotations[idx]
        root = ET.parse(xml_path).getroot()
        labels = []
        for obj in root.findall("object"):
            diff_el = obj.find("difficult")
            is_diff = int(diff_el.text) if diff_el is not None and diff_el.text else 0
            if is_diff == 1 and not self.keep_difficult:
                continue
            name_el = obj.find("name")
            if name_el is not None and name_el.text in self.CLASS_TO_IDX:
                labels.append(self.CLASS_TO_IDX[name_el.text])
        return labels
    
    def get_class_name(self, label_idx: int) -> str:
        """Get class name from 1-indexed label."""
        if 1 <= label_idx <= len(VOC_CLASSES):
            return VOC_CLASSES[label_idx - 1]
        return "unknown"


def _get_sample_labels(dataset, idx: int) -> list[int]:
    """Recursively retrieve class labels for idx without decoding image pixels when possible."""
    if hasattr(dataset, "get_labels"):
        return dataset.get_labels(idx)
    if isinstance(dataset, ConcatDataset):
        if idx < 0:
            if -idx > len(dataset):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(dataset) + idx
        dataset_idx = bisect.bisect_right(dataset.cumulative_sizes, idx)
        sample_idx = idx if dataset_idx == 0 else idx - dataset.cumulative_sizes[dataset_idx - 1]
        return _get_sample_labels(dataset.datasets[dataset_idx], sample_idx)
    if hasattr(dataset, "dataset"):
        return _get_sample_labels(dataset.dataset, idx)
    _, target = _get_raw_sample(dataset, idx)
    return target["labels"].tolist() if "labels" in target else []


def _get_raw_sample(dataset, idx: int) -> tuple[Image.Image, dict]:
    """Recursively retrieve raw image and un-transformed annotation dict."""
    if hasattr(dataset, 'get_raw'):
        return dataset.get_raw(idx)
    elif isinstance(dataset, ConcatDataset):
        if idx < 0:
            if -idx > len(dataset):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(dataset) + idx
        dataset_idx = bisect.bisect_right(dataset.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - dataset.cumulative_sizes[dataset_idx - 1]
        return _get_raw_sample(dataset.datasets[dataset_idx], sample_idx)
    else:
        raise AttributeError(f"Dataset of type {type(dataset)} does not support get_raw")


class MosaicDataset(Dataset):
    """
    Mosaic data augmentation dataset wrapper (YOLO-style 4-image canvas).
    
    Combines 4 training images into one at random positions and scales,
    significantly boosting multi-object context and scale invariance.
    """
    
    def __init__(
        self,
        dataset: VOCDataset,
        image_size: int = 512,
        mosaic_prob: float = 0.5,
        base_transform = None,
    ):
        import multiprocessing
        self.dataset = dataset
        self.image_size = image_size
        self._mosaic_prob = multiprocessing.Value('d', float(mosaic_prob))
        self.base_transform = base_transform
    
    @property
    def mosaic_prob(self) -> float:
        return float(self._mosaic_prob.value)
        
    @mosaic_prob.setter
    def mosaic_prob(self, value: float):
        self._mosaic_prob.value = float(value)
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> tuple:
        import random
        import torchvision.transforms.functional as TF
        from .transforms import IMAGENET_MEAN, IMAGENET_STD
        
        # Determine whether to apply mosaic
        if random.random() > self.mosaic_prob:
            return self.dataset[idx]
        
        # 4 images: base image + 3 random indices
        indices = [idx] + [random.randint(0, len(self.dataset) - 1) for _ in range(3)]
        
        # Random center point
        xc = int(random.uniform(0.3 * self.image_size, 0.7 * self.image_size))
        yc = int(random.uniform(0.3 * self.image_size, 0.7 * self.image_size))
        
        canvas = Image.new('RGB', (self.image_size, self.image_size), (114, 114, 114))
        all_boxes = []
        all_labels = []
        
        quadrants = [
            (0, 0, xc, yc),
            (xc, 0, self.image_size, yc),
            (0, yc, xc, self.image_size),
            (xc, yc, self.image_size, self.image_size),
        ]
        
        for i, q_idx in enumerate(indices):
            raw_img, raw_target = _get_raw_sample(self.dataset, q_idx)
            qw = quadrants[i][2] - quadrants[i][0]
            qh = quadrants[i][3] - quadrants[i][1]
            if qw <= 0 or qh <= 0:
                continue
            
            # Resize image maintaining aspect ratio and center in quadrant
            orig_w, orig_h = raw_img.size
            scale = min(qw / max(orig_w, 1), qh / max(orig_h, 1))
            nw = max(int(orig_w * scale), 1)
            nh = max(int(orig_h * scale), 1)
            resized_img = raw_img.resize((nw, nh), Image.BILINEAR)
            
            # Center within quadrant
            pad_x = (qw - nw) // 2
            pad_y = (qh - nh) // 2
            paste_x = quadrants[i][0] + pad_x
            paste_y = quadrants[i][1] + pad_y
            canvas.paste(resized_img, (paste_x, paste_y))
            
            # Scale and translate bounding boxes
            boxes = raw_target['boxes'].clone()
            labels = raw_target['labels'].clone()
            
            if boxes.shape[0] > 0:
                boxes[:, 0] = boxes[:, 0] * scale + paste_x
                boxes[:, 1] = boxes[:, 1] * scale + paste_y
                boxes[:, 2] = boxes[:, 2] * scale + paste_x
                boxes[:, 3] = boxes[:, 3] * scale + paste_y
                
                # Clip to canvas
                boxes[:, 0].clamp_(min=0, max=self.image_size)
                boxes[:, 1].clamp_(min=0, max=self.image_size)
                boxes[:, 2].clamp_(min=0, max=self.image_size)
                boxes[:, 3].clamp_(min=0, max=self.image_size)
                
                # Filter boxes with valid area
                valid = (boxes[:, 2] - boxes[:, 0] > 4) & (boxes[:, 3] - boxes[:, 1] > 4)
                if valid.sum() > 0:
                    all_boxes.append(boxes[valid])
                    all_labels.append(labels[valid])
        
        if len(all_boxes) > 0:
            final_boxes = torch.cat(all_boxes, dim=0)
            final_labels = torch.cat(all_labels, dim=0)
        else:
            final_boxes = torch.zeros((0, 4), dtype=torch.float32)
            final_labels = torch.zeros((0,), dtype=torch.long)
        
        # Convert canvas to tensor and normalize
        tensor_img = TF.to_tensor(canvas)
        tensor_img = TF.normalize(tensor_img, IMAGENET_MEAN, IMAGENET_STD)
        
        target = {
            'boxes': final_boxes,
            'labels': final_labels,
            'image_id': idx,
        }
        
        return tensor_img, target
