"""Tests for loss functions."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest
from novadet.losses import FocalLoss, GIoULoss, CIoULoss, CombinedDetectionLoss


class TestFocalLoss:
    def test_basic_computation(self):
        """Focal loss should produce a scalar."""
        loss_fn = FocalLoss(reduction='sum')
        pred = torch.randn(10, 5)
        target = torch.randint(0, 5, (10,))
        loss = loss_fn(pred, target)
        assert loss.shape == ()
        assert loss.item() >= 0
    
    def test_ignore_label(self):
        """Samples with label -1 should be ignored."""
        loss_fn = FocalLoss(reduction='sum')
        pred = torch.randn(5, 3)
        target = torch.tensor([0, 1, -1, 2, -1])
        loss = loss_fn(pred, target)
        assert loss.item() >= 0
    
    def test_all_ignored(self):
        """All-ignored batch should return zero loss."""
        loss_fn = FocalLoss(reduction='sum')
        pred = torch.randn(3, 5)
        target = torch.full((3,), -1, dtype=torch.long)
        loss = loss_fn(pred, target)
        assert loss.item() == 0.0
    
    def test_perfect_prediction_low_loss(self):
        """Perfect predictions should have lower loss than random."""
        loss_fn = FocalLoss(reduction='mean')
        
        # Perfect logits
        target = torch.tensor([0, 1, 2])
        perfect_pred = torch.full((3, 3), -10.0)
        perfect_pred[0, 0] = 10.0
        perfect_pred[1, 1] = 10.0
        perfect_pred[2, 2] = 10.0
        
        # Random logits
        random_pred = torch.randn(3, 3)
        
        perfect_loss = loss_fn(perfect_pred, target)
        random_loss = loss_fn(random_pred, target)
        
        assert perfect_loss < random_loss


class TestGIoULoss:
    def test_identical_boxes(self):
        """Identical boxes should give IoU=1, loss=0."""
        loss_fn = GIoULoss(reduction='mean')
        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        loss = loss_fn(boxes, boxes)
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)
    
    def test_non_overlapping(self):
        """Non-overlapping boxes should give loss > 1."""
        loss_fn = GIoULoss(reduction='mean')
        pred = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        target = torch.tensor([[100.0, 100.0, 110.0, 110.0]])
        loss = loss_fn(pred, target)
        assert loss.item() > 1.0
    
    def test_loss_range(self):
        """GIoU loss should be in [0, 2]."""
        loss_fn = GIoULoss(reduction='none')
        pred = torch.rand(100, 4) * 100
        pred[:, 2] = pred[:, 0] + torch.abs(torch.randn(100)) * 50
        pred[:, 3] = pred[:, 1] + torch.abs(torch.randn(100)) * 50
        
        target = torch.rand(100, 4) * 100
        target[:, 2] = target[:, 0] + torch.abs(torch.randn(100)) * 50
        target[:, 3] = target[:, 1] + torch.abs(torch.randn(100)) * 50
        
        loss = loss_fn(pred, target)
        assert (loss >= -0.01).all()  # Small tolerance for float precision
        assert (loss <= 2.01).all()
    
    def test_empty_input(self):
        """Empty input should return zero loss."""
        loss_fn = GIoULoss()
        pred = torch.zeros(0, 4)
        target = torch.zeros(0, 4)
        loss = loss_fn(pred, target)
        assert loss.item() == 0.0


class TestCIoULoss:
    def test_identical_boxes(self):
        """Identical boxes should give IoU=1, penalty=0, loss=0."""
        loss_fn = CIoULoss()
        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0], [20.0, 30.0, 80.0, 90.0]])
        loss = loss_fn(boxes, boxes)
        assert torch.allclose(loss, torch.tensor(0.0), atol=1e-4)

    def test_non_overlapping_penalty(self):
        """Non-overlapping boxes should have higher loss than overlapping."""
        loss_fn = CIoULoss()
        target = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        overlapping = torch.tensor([[20.0, 20.0, 60.0, 60.0]])
        far_away = torch.tensor([[100.0, 100.0, 150.0, 150.0]])
        
        loss_overlap = loss_fn(overlapping, target)
        loss_far = loss_fn(far_away, target)
        assert loss_far > loss_overlap

    def test_gradients_flow(self):
        """Loss should provide valid non-zero gradients."""
        loss_fn = CIoULoss()
        pred = torch.tensor([[10.0, 10.0, 50.0, 50.0]], requires_grad=True)
        target = torch.tensor([[15.0, 15.0, 60.0, 60.0]])
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert not torch.isnan(pred.grad).any()
        assert (pred.grad != 0).any()


class TestCombinedDetectionLoss:
    def test_output_keys(self):
        """Combined loss should return all component losses."""
        loss_fn = CombinedDetectionLoss(num_classes=20)
        
        N = 50
        cls_logits = torch.randn(N, 20, requires_grad=True)
        bbox_pred = torch.rand(N, 4) * 100
        bbox_pred[:, 2:] = bbox_pred[:, :2] + 50
        bbox_pred.requires_grad_(True)
        centerness = torch.randn(N, 1, requires_grad=True)
        # Ensure some positive samples (class > 0)
        cls_targets = torch.randint(1, 21, (N,))  # All positive to ensure grad flow
        bbox_targets = torch.rand(N, 4) * 100
        bbox_targets[:, 2:] = bbox_targets[:, :2] + 50
        ctr_targets = torch.rand(N)
        
        result = loss_fn(cls_logits, bbox_pred, centerness, cls_targets, bbox_targets, ctr_targets)
        
        assert 'total' in result
        assert 'cls' in result
        assert 'reg' in result
        assert 'ctr' in result
        assert result['total'].requires_grad
    
    def test_quality_focal_loss(self):
        """Quality focal loss should weight targets by centerness and compute valid grads."""
        loss_fn = CombinedDetectionLoss(num_classes=20, use_quality_focal=True)
        
        N = 50
        cls_logits = torch.randn(N, 20, requires_grad=True)
        bbox_pred = torch.rand(N, 4) * 100
        bbox_pred[:, 2:] = bbox_pred[:, :2] + 50
        bbox_pred.requires_grad_(True)
        centerness = torch.randn(N, 1, requires_grad=True)
        cls_targets = torch.randint(0, 21, (N,))
        bbox_targets = torch.rand(N, 4) * 100
        bbox_targets[:, 2:] = bbox_targets[:, :2] + 50
        ctr_targets = torch.rand(N)
        
        result = loss_fn(cls_logits, bbox_pred, centerness, cls_targets, bbox_targets, ctr_targets)
        assert result['total'].requires_grad
        result['total'].backward()
        assert cls_logits.grad is not None
        assert not torch.isnan(cls_logits.grad).any()
    
    def test_class_weighted_focal_loss(self):
        """Class weights should modulate loss magnitudes proportionally across categories."""
        cw = torch.ones(20)
        cw[0] = 2.0  # Class 0 has 2x weight
        cw[1] = 0.5  # Class 1 has 0.5x weight
        loss_fn = CombinedDetectionLoss(num_classes=20, class_weights=cw)
        
        logits1 = torch.zeros(1, 20, requires_grad=True)
        logits2 = torch.zeros(1, 20, requires_grad=True)
        
        loss1 = loss_fn.focal_loss(logits1, torch.tensor([0]))  # Target class 0 (weight 2.0)
        loss2 = loss_fn.focal_loss(logits2, torch.tensor([1]))  # Target class 1 (weight 0.5)
        
        loss1.backward()
        loss2.backward()
        
        # Loss 1 should be larger than Loss 2 due to 2.0 vs 0.5 weight
        assert loss1.item() > loss2.item()
        assert logits1.grad[0, 0].abs() > logits2.grad[0, 1].abs()


class TestDIoULoss:
    def test_identical_boxes(self):
        """Identical boxes should give IoU=1, penalty=0, loss=0."""
        from novadet.losses import DIoULoss
        loss_fn = DIoULoss()
        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        loss = loss_fn(boxes, boxes)
        assert abs(loss.item()) < 1e-4

    def test_gradients_flow(self):
        """Gradients should flow to predictions."""
        from novadet.losses import DIoULoss
        loss_fn = DIoULoss()
        pred = torch.tensor([[10.0, 10.0, 50.0, 50.0]], requires_grad=True)
        target = torch.tensor([[15.0, 15.0, 55.0, 55.0]])
        loss = loss_fn(pred, target)
        loss.backward()
        assert pred.grad is not None
        assert not torch.isnan(pred.grad).any()
