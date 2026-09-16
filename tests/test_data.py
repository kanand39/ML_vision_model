"""Tests for data pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from PIL import Image
from novadet.data.transforms import DetectionTransform, get_train_transform, get_val_transform
from novadet.data.dataloader import detection_collate


class TestDetectionTransform:
    def _make_sample(self):
        """Create a test image and target."""
        image = Image.new('RGB', (640, 480), color='red')
        target = {
            'boxes': torch.tensor([[10.0, 20.0, 100.0, 200.0], [300.0, 100.0, 500.0, 400.0]]),
            'labels': torch.tensor([1, 5]),
            'image_id': 0,
        }
        return image, target
    
    def test_val_transform_output_shape(self):
        """Validation transform should produce correct tensor shape."""
        transform = get_val_transform(image_size=512)
        image, target = self._make_sample()
        
        img_tensor, new_target = transform(image, target)
        
        assert img_tensor.shape == (3, 512, 512)
        assert new_target['boxes'].shape[0] == 2
        assert new_target['labels'].shape[0] == 2
    
    def test_train_transform_output_shape(self):
        """Training transform should produce correct shape."""
        transform = get_train_transform(image_size=256)
        image, target = self._make_sample()
        
        img_tensor, new_target = transform(image, target)
        
        assert img_tensor.shape == (3, 256, 256)
    
    def test_boxes_scale_with_resize(self):
        """Boxes should be scaled when image is resized."""
        transform = get_val_transform(image_size=512)
        image, target = self._make_sample()
        
        _, new_target = transform(image, target)
        
        # Original image is 640x480, scaled to fit 512
        # Scale factor = 512/640 = 0.8
        scale = 512 / 640
        expected_x1 = 10.0 * scale
        assert abs(new_target['boxes'][0, 0].item() - expected_x1) < 1.0
    
    def test_labels_preserved(self):
        """Labels should not change through transforms."""
        transform = get_val_transform(image_size=512)
        image, target = self._make_sample()
        
        _, new_target = transform(image, target)
        
        assert torch.equal(new_target['labels'], target['labels'])


class TestCollateFunction:
    def test_collate_batch(self):
        """Collate should stack images and keep targets as list."""
        batch = [
            (torch.randn(3, 256, 256), {'boxes': torch.rand(3, 4), 'labels': torch.tensor([1, 2, 3])}),
            (torch.randn(3, 256, 256), {'boxes': torch.rand(1, 4), 'labels': torch.tensor([5])}),
        ]
        
        images, targets = detection_collate(batch)
        
        assert images.shape == (2, 3, 256, 256)
        assert len(targets) == 2
        assert targets[0]['boxes'].shape[0] == 3
        assert targets[1]['boxes'].shape[0] == 1
