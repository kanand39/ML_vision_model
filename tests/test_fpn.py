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
