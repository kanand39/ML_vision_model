"""
NovaDet VOC Dataset.

Custom PyTorch Dataset wrapping Pascal VOC 2012 for object detection.
Handles XML annotation parsing, auto-download, and target formatting.
"""

import torch
from torch.utils.data import Dataset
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
        year: str = "2012",
        image_set: str = "train",
        transform=None,
        download: bool = True,
    ):
        self.root = root or str(DATA_DIR)
        self.transform = transform
        self.image_set = image_set
        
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
                'image_id': int
        """
        image, annotation = self.voc[idx]
        
        # Parse annotation
        target = self._parse_annotation(annotation)
        target['image_id'] = idx
        
        # Apply transforms
        if self.transform is not None:
            image, target = self.transform(image, target)
        
        return image, target
    
    def _parse_annotation(self, annotation: dict) -> dict:
        """
        Parse VOC XML annotation dict into detection targets.
        
        Returns dict with 'boxes' and 'labels' tensors.
        """
        objects = annotation.get('annotation', {}).get('object', [])
        
        # Handle single object (VOC returns dict instead of list)
        if isinstance(objects, dict):
            objects = [objects]
        
        boxes = []
        labels = []
        
        for obj in objects:
            # Skip difficult objects during training
            if int(obj.get('difficult', 0)) == 1:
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
        
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.long)
        
        return {'boxes': boxes, 'labels': labels}
    
    def get_class_name(self, label_idx: int) -> str:
        """Get class name from 1-indexed label."""
        if 1 <= label_idx <= len(VOC_CLASSES):
            return VOC_CLASSES[label_idx - 1]
        return "unknown"
