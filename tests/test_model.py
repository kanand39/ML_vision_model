"""Tests for the full NovaDet model."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
import tempfile
from novadet.model import NovaDet


class TestNovaDet:
    def test_forward_pass(self):
        """End-to-end forward pass should produce expected outputs."""
        model = NovaDet(num_classes=20, pretrained_backbone=False)
        model.eval()
        
        x = torch.randn(1, 3, 512, 512)
        
        with torch.no_grad():
            outputs = model(x)
        
        assert 'cls_logits' in outputs
        assert 'bbox_pred' in outputs
        assert 'centerness' in outputs
        assert len(outputs['cls_logits']) == 5  # P3-P7
    
    def test_predict(self):
        """predict() should return list of detection dicts."""
        model = NovaDet(num_classes=20, pretrained_backbone=False)
        model.eval()
        
        x = torch.randn(2, 3, 256, 256)
        
        results = model.predict(x, score_threshold=0.01)
        
        assert len(results) == 2
        for r in results:
            assert 'boxes' in r
            assert 'scores' in r
            assert 'labels' in r
            assert r['boxes'].shape[1] == 4
    
    def test_save_load_roundtrip(self):
        """Model should be identical after save/load."""
        model = NovaDet(num_classes=20, pretrained_backbone=False)
        
        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            path = f.name
        
        model.save_checkpoint(path, metrics={'mAP': 0.5})
        loaded_model, checkpoint = NovaDet.load_checkpoint(path, num_classes=20)
        
        # Compare parameters
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), loaded_model.named_parameters()):
            assert n1 == n2
            assert torch.equal(p1, p2), f"Parameter {n1} mismatch"
        
        assert checkpoint['metrics']['mAP'] == 0.5
        Path(path).unlink()
    
    def test_parameter_count(self):
        """Model should have reasonable parameter count."""
        model = NovaDet(num_classes=20, pretrained_backbone=False)
        counts = model.count_parameters()
        
        assert counts['total'] > 0
        assert counts['trainable'] > 0
        assert counts['trainable'] <= counts['total']
        # ResNet-50 alone is ~25M params, total should be ~28-35M
        assert counts['total'] > 20_000_000
    
    def test_different_input_sizes(self):
        """Model should handle different input sizes."""
        model = NovaDet(num_classes=20, pretrained_backbone=False)
        model.eval()
        
        for size in [256, 384, 512]:
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                outputs = model(x)
            assert outputs['cls_logits'][0].shape[0] == 1
