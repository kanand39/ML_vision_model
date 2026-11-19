"""
NovaDet Data Transforms.

Training and validation transforms for object detection.
All spatial transforms properly adjust bounding box coordinates.
"""

import torch
import torchvision.transforms.functional as TF
from PIL import Image
import random


# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DetectionTransform:
    """
    Base transform that handles both image and bounding box transformations.
    
    Args:
        image_size: Target image size (square)
        is_training: Whether to apply augmentations
    """
    
    def __init__(self, image_size: int = 512, is_training: bool = True):
        self.image_size = image_size
        self.is_training = is_training
    
    def __call__(self, image: Image.Image, target: dict) -> tuple:
        if self.is_training:
            return self._train_transform(image, target)
        return self._val_transform(image, target)
    
    def _train_transform(self, image: Image.Image, target: dict) -> tuple:
        """Training: augment + resize + normalize."""
        boxes = target['boxes']
        labels = target['labels']
        has_teacher = 'teacher_boxes' in target
        t_boxes = target.get('teacher_boxes', None)
        
        orig_w, orig_h = image.size
        
        # 1. Random horizontal flip (50% chance)
        if random.random() < 0.5:
            image = TF.hflip(image)
            if boxes.shape[0] > 0:
                boxes_flipped = boxes.clone()
                boxes_flipped[:, 0] = orig_w - boxes[:, 2]
                boxes_flipped[:, 2] = orig_w - boxes[:, 0]
                boxes = boxes_flipped
            if has_teacher and t_boxes.shape[0] > 0:
                t_flipped = t_boxes.clone()
                t_flipped[:, 0] = orig_w - t_boxes[:, 2]
                t_flipped[:, 2] = orig_w - t_boxes[:, 0]
                t_boxes = t_flipped
        
        # 2. Color jitter
        if random.random() < 0.5:
            image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
            image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))
            image = TF.adjust_saturation(image, random.uniform(0.8, 1.2))
            image = TF.adjust_hue(image, random.uniform(-0.05, 0.05))
        
        # 3. Resize to target size
        image, boxes = self._resize(image, boxes, self.image_size)
        if has_teacher and t_boxes.shape[0] > 0:
            scale = self.image_size / max(orig_w, orig_h)
            t_boxes = t_boxes * scale
        
        # 4. Convert to tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)
        
        out_target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': target.get('image_id', 0),
        }
        if 'difficult' in target:
            out_target['difficult'] = target['difficult']
        if has_teacher:
            out_target['teacher_boxes'] = t_boxes
            out_target['teacher_scores'] = target['teacher_scores']
            out_target['teacher_labels'] = target['teacher_labels']
        
        return image, out_target
    
    def _val_transform(self, image: Image.Image, target: dict) -> tuple:
        """Validation: resize + normalize only."""
        boxes = target['boxes']
        labels = target['labels']
        
        # Resize
        image, boxes = self._resize(image, boxes, self.image_size)
        
        # Convert to tensor and normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)
        
        out_target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': target.get('image_id', 0),
        }
        if 'difficult' in target:
            out_target['difficult'] = target['difficult']
        
        return image, out_target
    
    @staticmethod
    def _resize(image: Image.Image, boxes: torch.Tensor, target_size: int):
        """Resize image and scale boxes accordingly."""
        orig_w, orig_h = image.size
        
        # Resize maintaining aspect ratio, then pad to square
        scale = target_size / max(orig_w, orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        
        image = TF.resize(image, [new_h, new_w])
        
        # Pad to square
        pad_w = target_size - new_w
        pad_h = target_size - new_h
        image = TF.pad(image, [0, 0, pad_w, pad_h], fill=128)
        
        # Scale boxes
        if boxes.shape[0] > 0:
            boxes = boxes * scale
        
        return image, boxes


def get_train_transform(image_size: int = 512) -> DetectionTransform:
    """Get training transform."""
    return DetectionTransform(image_size=image_size, is_training=True)


def get_val_transform(image_size: int = 512) -> DetectionTransform:
    """Get validation transform."""
    return DetectionTransform(image_size=image_size, is_training=False)
