"""Tests for Feature Pyramid Network."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from novadet.fpn import FPN


class TestFPN:
    def test_output_shapes(self):
        """Verify FPN produces correct shapes for P3-P7."""
        fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2)
        
        features = {
            'C3': torch.randn(2, 512, 64, 64),
            'C4': torch.randn(2, 1024, 32, 32),
            'C5': torch.randn(2, 2048, 16, 16),
        }
        
        outputs = fpn(features)
        
        assert len(outputs) == 5  # P3, P4, P5, P6, P7
        assert outputs[0].shape == (2, 256, 64, 64)   # P3
        assert outputs[1].shape == (2, 256, 32, 32)   # P4
        assert outputs[2].shape == (2, 256, 16, 16)   # P5
        assert outputs[3].shape == (2, 256, 8, 8)     # P6
        assert outputs[4].shape == (2, 256, 4, 4)     # P7
    
    def test_uniform_channels(self):
        """All FPN outputs should have same channel count."""
        fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=128)
        
        features = {
            'C3': torch.randn(1, 512, 32, 32),
            'C4': torch.randn(1, 1024, 16, 16),
            'C5': torch.randn(1, 2048, 8, 8),
        }
        
        outputs = fpn(features)
        for output in outputs:
            assert output.shape[1] == 128
    
    def test_num_levels(self):
        """Verify correct number of output levels."""
        fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2)
        assert fpn.get_num_levels() == 5
    
    def test_get_out_channels(self):
        fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256)
        assert fpn.get_out_channels() == 256
    
    def test_pafpn_output_shapes(self):
        """Verify PANet (PAFPN) produces correct multi-scale shapes."""
        pafpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2, use_pafpn=True)
        features = {
            'C3': torch.randn(2, 512, 64, 64),
            'C4': torch.randn(2, 1024, 32, 32),
            'C5': torch.randn(2, 2048, 16, 16),
        }
        outputs = pafpn(features)
        assert len(outputs) == 5
        assert outputs[0].shape == (2, 256, 64, 64)
        assert outputs[1].shape == (2, 256, 32, 32)
        assert outputs[2].shape == (2, 256, 16, 16)
        assert outputs[3].shape == (2, 256, 8, 8)
        assert outputs[4].shape == (2, 256, 4, 4)
    
    def test_pafpn_zero_init_identity(self):
        """Verify PAFPN with gamma=0 matches standard FPN outputs exactly at step 0."""
        # Fix seed
        torch.manual_seed(42)
        fpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2, use_pafpn=False)
        
        # Instantiate PAFPN and copy standard weights
        pafpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2, use_pafpn=True)
        pafpn.load_state_dict(fpn.state_dict(), strict=False)
        
        features = {
            'C3': torch.randn(1, 512, 32, 32),
            'C4': torch.randn(1, 1024, 16, 16),
            'C5': torch.randn(1, 2048, 8, 8),
        }
        
        fpn.eval()
        pafpn.eval()
        with torch.no_grad():
            out_fpn = fpn(features)
            out_pafpn = pafpn(features)
        
        for o1, o2 in zip(out_fpn, out_pafpn):
            assert torch.allclose(o1, o2, atol=1e-6), "Zero-init PAFPN must match base FPN exactly"
    
    def test_pafpn_gradient_flow(self):
        """Verify gradients flow backward through bottom-up convs and gammas."""
        pafpn = FPN(in_channels_list=[512, 1024, 2048], out_channels=256, extra_levels=2, use_pafpn=True)
        features = {
            'C3': torch.randn(1, 512, 32, 32, requires_grad=True),
            'C4': torch.randn(1, 1024, 16, 16, requires_grad=True),
            'C5': torch.randn(1, 2048, 8, 8, requires_grad=True),
        }
        outputs = pafpn(features)
        loss = sum(o.sum() for o in outputs)
        loss.backward()
        
        # Check gammas receive gradients
        for gamma in pafpn.gammas:
            assert gamma.grad is not None
        # Check downsample convs receive gradients
        for conv in pafpn.downsample_convs:
            assert conv.weight.grad is not None

