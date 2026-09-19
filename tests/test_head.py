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
    
    def test_task_aligned_head(self):
        """Task-Aligned Head should produce valid shapes and match baseline at alpha=0."""
        head_base = FCOSHead(in_channels=256, num_classes=20, num_levels=2, use_task_aligned=False)
        head_tal = FCOSHead(in_channels=256, num_classes=20, num_levels=2, use_task_aligned=True)
        head_tal.load_state_dict(head_base.state_dict(), strict=False)
        
        features = [torch.randn(2, 256, 16, 16), torch.randn(2, 256, 8, 8)]
        
        head_base.eval()
        head_tal.eval()
        with torch.no_grad():
            out_base = head_base(features)
            out_tal = head_tal(features)
        
        # Exact mathematical identity at step 0 (alpha=0)
        for k in ['cls_logits', 'bbox_pred', 'centerness']:
            for b_out, t_out in zip(out_base[k], out_tal[k]):
                assert torch.allclose(b_out, t_out, atol=1e-6), f"Mismatch in {k} at alpha=0"
        
        # Test backward gradient flow through interaction gates
        head_tal.train()
        features_grad = [f.clone().requires_grad_(True) for f in features]
        train_out = head_tal(features_grad)
        loss = train_out['cls_logits'][0].sum() + train_out['bbox_pred'][0].sum()
        loss.backward()
        
        assert head_tal.alpha_cls.grad is not None
        assert head_tal.alpha_reg.grad is not None
        for p in head_tal.gate_cls.parameters():
            assert p.grad is not None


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
