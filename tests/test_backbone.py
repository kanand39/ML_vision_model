"""Tests for ResNet backbone."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from novadet.backbone import ResNetBackbone


class TestResNetBackbone:
    def test_output_shapes(self):
        """Verify backbone produces correct multi-scale feature shapes."""
        backbone = ResNetBackbone(pretrained=False, freeze_bn=False, freeze_stages=0)
        x = torch.randn(2, 3, 512, 512)
        features = backbone(x)
        
        assert 'C3' in features
        assert 'C4' in features
        assert 'C5' in features
        
        # Check spatial dimensions (stride 8, 16, 32)
        assert features['C3'].shape == (2, 512, 64, 64)
        assert features['C4'].shape == (2, 1024, 32, 32)
        assert features['C5'].shape == (2, 2048, 16, 16)
    
    def test_frozen_layers_no_grad(self):
        """Verify frozen layers don't have gradients."""
        backbone = ResNetBackbone(pretrained=False, freeze_stages=1)
        
        # Stem should be frozen
        for param in backbone.stem.parameters():
            assert not param.requires_grad
        
        # Layer1 should be frozen (freeze_stages=1)
        for param in backbone.layer1.parameters():
            assert not param.requires_grad
        
        # Layer2+ conv weights should be trainable (BN may be frozen by freeze_bn)
        has_trainable = any(p.requires_grad for p in backbone.layer2.parameters())
        assert has_trainable, "Layer2 should have some trainable parameters"
    
    def test_get_out_channels(self):
        """Verify channel dimensions are correct."""
        backbone = ResNetBackbone(pretrained=False)
        channels = backbone.get_out_channels()
        assert channels == [512, 1024, 2048]
    
    def test_different_input_sizes(self):
        """Backbone should handle different input sizes."""
        backbone = ResNetBackbone(pretrained=False, freeze_bn=False, freeze_stages=0)
        
        for size in [256, 384, 512]:
            x = torch.randn(1, 3, size, size)
            features = backbone(x)
            assert features['C3'].shape[2] == size // 8
            assert features['C4'].shape[2] == size // 16
            assert features['C5'].shape[2] == size // 32


class TestConvNeXtBackbone:
    def test_output_shapes(self):
        """Verify ConvNeXt produces correct multi-scale feature shapes."""
        from novadet.backbone import ConvNeXtBackbone
        backbone = ConvNeXtBackbone(pretrained=False, freeze_stages=0)
        x = torch.randn(2, 3, 512, 512)
        features = backbone(x)
        
        assert 'C3' in features
        assert 'C4' in features
        assert 'C5' in features
        
        assert features['C3'].shape == (2, 192, 64, 64)
        assert features['C4'].shape == (2, 384, 32, 32)
        assert features['C5'].shape == (2, 768, 16, 16)

    def test_get_out_channels(self):
        """Verify channel dimensions for ConvNeXt."""
        from novadet.backbone import ConvNeXtBackbone
        backbone = ConvNeXtBackbone(pretrained=False)
        channels = backbone.get_out_channels()
        assert channels == [192, 384, 768]

