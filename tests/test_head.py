"""Tests for detection head."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from novadet.head import FCOSHead, ScaleLayer


class TestFCOSHead:
    def test_output_shapes(self):
        """Verify head produces correct output shapes per FPN level."""
        head = FCOSHead(in_channels=256, num_classes=20, num_levels=5)
        
        features = [
            torch.randn(2, 256, 64, 64),  # P3
            torch.randn(2, 256, 32, 32),  # P4
            torch.randn(2, 256, 16, 16),  # P5
            torch.randn(2, 256, 8, 8),    # P6
            torch.randn(2, 256, 4, 4),    # P7
        ]
        
        outputs = head(features)
        
        assert len(outputs['cls_logits']) == 5
        assert len(outputs['bbox_pred']) == 5
        assert len(outputs['centerness']) == 5
        
        # Check shapes
        assert outputs['cls_logits'][0].shape == (2, 20, 64, 64)
        assert outputs['bbox_pred'][0].shape == (2, 4, 64, 64)
        assert outputs['centerness'][0].shape == (2, 1, 64, 64)
    
    def test_different_num_classes(self):
        """Head should work with different class counts."""
        for nc in [5, 20, 80]:
            head = FCOSHead(in_channels=256, num_classes=nc, num_levels=3)
            features = [torch.randn(1, 256, 16, 16) for _ in range(3)]
            outputs = head(features)
            assert outputs['cls_logits'][0].shape[1] == nc
    
    def test_bbox_pred_positive(self):
        """Box predictions should be non-negative (ReLU applied)."""
        head = FCOSHead(in_channels=256, num_classes=20, num_levels=1)
        features = [torch.randn(1, 256, 8, 8)]
        outputs = head(features)
        assert (outputs['bbox_pred'][0] >= 0).all()


    def test_deformable_head(self):
        """Head with deformable convolutions should produce correct output shapes and gradients."""
        head = FCOSHead(in_channels=256, num_classes=20, num_levels=2, use_deformable=True)
        features = [torch.randn(2, 256, 16, 16), torch.randn(2, 256, 8, 8)]
        outputs = head(features)
        assert len(outputs['cls_logits']) == 2
        assert outputs['cls_logits'][0].shape == (2, 20, 16, 16)
        
        # Test gradient flow through deformable layers
        loss = outputs['cls_logits'][0].sum() + outputs['bbox_pred'][0].sum()
        loss.backward()
        for p in head.parameters():
            if p.requires_grad and p.grad is not None:
                assert not torch.isnan(p.grad).any()


class TestScaleLayer:
    def test_scale_layer(self):
        """ScaleLayer should multiply by learnable scalar."""
        scale = ScaleLayer(init_value=2.0)
        x = torch.ones(3, 4)
        out = scale(x)
        assert torch.allclose(out, torch.ones(3, 4) * 2.0)
    
    def test_scale_is_learnable(self):
        scale = ScaleLayer(init_value=1.0)
        assert scale.scale.requires_grad
