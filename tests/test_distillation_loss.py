"""
Unit Tests for Cross-Basin Distillation Loss (Phase 2 TDD).
"""

import pytest
import torch
from novadet.losses import CrossBasinDistillationLoss


def test_distillation_loss_forward_and_gradients():
    loss_fn = CrossBasinDistillationLoss(num_classes=20, cls_weight=0.5, reg_weight=0.25)
    
    N = 100
    pred_logits = torch.randn(N, 20, requires_grad=True)
    raw_coords = torch.rand(N, 4) * 500
    raw_coords[:, 2:] = raw_coords[:, :2] + torch.rand(N, 2) * 50 + 10
    pred_bboxes = raw_coords.clone().detach().requires_grad_(True)

    teacher_boxes = torch.rand(N, 4) * 500
    teacher_boxes[:, 2:] = teacher_boxes[:, :2] + torch.rand(N, 2) * 50 + 10
    teacher_scores = torch.rand(N)
    teacher_labels = torch.randint(0, 20, (N,))

    fg_mask = torch.zeros(N, dtype=torch.bool)
    fg_mask[:20] = True  # 20 foreground anchors

    out = loss_fn(
        pred_logits=pred_logits,
        pred_bboxes=pred_bboxes,
        assigned_teacher_boxes=teacher_boxes,
        assigned_teacher_scores=teacher_scores,
        assigned_teacher_labels=teacher_labels,
        fg_mask=fg_mask,
    )

    assert "total" in out and "cls_kd" in out and "reg_kd" in out
    assert torch.isfinite(out["total"])
    assert out["total"] > 0
    assert out["cls_kd"] > 0
    assert out["reg_kd"] > 0

    # Test backward pass
    out["total"].backward()
    assert pred_logits.grad is not None
    assert pred_bboxes.grad is not None
    assert torch.isfinite(pred_logits.grad).all()
    assert torch.isfinite(pred_bboxes.grad).all()


def test_distillation_loss_empty_foreground():
    loss_fn = CrossBasinDistillationLoss(num_classes=20)
    N = 50
    pred_logits = torch.randn(N, 20, requires_grad=True)
    pred_bboxes = torch.rand(N, 4, requires_grad=True) * 500

    teacher_boxes = torch.zeros(N, 4)
    teacher_scores = torch.zeros(N)
    teacher_labels = torch.zeros(N, dtype=torch.long)
    fg_mask = torch.zeros(N, dtype=torch.bool)  # No foreground

    out = loss_fn(
        pred_logits=pred_logits,
        pred_bboxes=pred_bboxes,
        assigned_teacher_boxes=teacher_boxes,
        assigned_teacher_scores=teacher_scores,
        assigned_teacher_labels=teacher_labels,
        fg_mask=fg_mask,
    )

    assert out["total"].item() == 0.0
    out["total"].backward()
    assert pred_logits.grad is not None
    assert (pred_logits.grad == 0).all()
