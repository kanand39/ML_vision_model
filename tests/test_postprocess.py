"""Tests for post-processing."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from novadet.postprocess import decode_boxes, generate_points, postprocess_detections


class TestDecodeBoxes:
    def test_basic_decode(self):
        """Verify box decoding from center + distances."""
        points = torch.tensor([[100.0, 100.0]])
        distances = torch.tensor([[30.0, 20.0, 40.0, 50.0]])  # l, t, r, b
        
        boxes = decode_boxes(points, distances)
        
        expected = torch.tensor([[70.0, 80.0, 140.0, 150.0]])  # x1, y1, x2, y2
        assert torch.allclose(boxes, expected)
    
    def test_multiple_boxes(self):
        """Decode multiple boxes at once."""
        points = torch.tensor([
            [50.0, 50.0],
            [100.0, 100.0],
        ])
        distances = torch.tensor([
            [10.0, 10.0, 10.0, 10.0],
            [20.0, 20.0, 20.0, 20.0],
        ])
        
        boxes = decode_boxes(points, distances)
        assert boxes.shape == (2, 4)
        assert torch.allclose(boxes[0], torch.tensor([40.0, 40.0, 60.0, 60.0]))


class TestGeneratePoints:
    def test_point_generation(self):
        """Points should be at cell centers with correct stride."""
        feature_sizes = [(4, 4)]
        strides = [8]
        
        points = generate_points(feature_sizes, strides, torch.device('cpu'))
        
        assert len(points) == 1
        assert points[0].shape == (16, 2)
        
        # First point should be at stride/2
        assert points[0][0, 0] == 4.0  # 8/2
        assert points[0][0, 1] == 4.0
    
    def test_multi_level(self):
        """Generate points for multiple FPN levels."""
        feature_sizes = [(8, 8), (4, 4)]
        strides = [8, 16]
        
        points = generate_points(feature_sizes, strides, torch.device('cpu'))
        
        assert len(points) == 2
        assert points[0].shape == (64, 2)
        assert points[1].shape == (16, 2)


class TestPostprocessDetections:
    def test_empty_predictions(self):
        """Should handle images with no high-confidence detections."""
        cls_logits = [torch.zeros(1, 5, 4, 4) - 10]  # Very low logits
        bbox_pred = [torch.ones(1, 4, 4, 4)]
        centerness = [torch.zeros(1, 1, 4, 4) - 10]
        
        results = postprocess_detections(
            cls_logits, bbox_pred, centerness,
            image_sizes=[(32, 32)],
            strides=[8],
            score_threshold=0.5,
        )
        
        assert len(results) == 1
        assert results[0]['boxes'].shape[0] == 0
    
    def test_output_format(self):
        """Results should have correct keys and types."""
        cls_logits = [torch.randn(2, 5, 4, 4)]
        bbox_pred = [torch.abs(torch.randn(2, 4, 4, 4))]
        centerness = [torch.randn(2, 1, 4, 4)]
        
        results = postprocess_detections(
            cls_logits, bbox_pred, centerness,
            image_sizes=[(32, 32), (32, 32)],
            strides=[8],
            score_threshold=0.01,
        )
        
        assert len(results) == 2
        for r in results:
            assert 'boxes' in r
            assert 'scores' in r
            assert 'labels' in r
            if r['boxes'].shape[0] > 0:
                assert r['boxes'].shape[1] == 4
