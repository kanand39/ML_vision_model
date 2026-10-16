"""
Integration test for Task-Aligned Assigner + Quality Focal Loss in NovaDet.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.losses import CombinedDetectionLoss
from scratch.test_tal_assigner import TaskAlignedAssigner
from config import get_device

def main():
    device = torch.device(get_device())
    print(f"Device: {device}")
    
    # Load champion checkpoint
    model, _ = NovaDet.load_checkpoint('checkpoints/novadet_best.pt', device=device)
    model.train()
    
    criterion = CombinedDetectionLoss(
        num_classes=20,
        cls_weight=1.0,
        reg_weight=2.0,
        ctr_weight=0.0, # Zero centerness in TAL mode
        use_quality_focal=True,
    )
    
    tal = TaskAlignedAssigner(topk=13, alpha=1.0, beta=6.0, num_classes=20)
    
    # Fake batch of 2 images
    images = torch.randn(2, 3, 576, 576, device=device)
    targets = [
        {
            'boxes': torch.tensor([[50.0, 50.0, 200.0, 200.0], [100.0, 120.0, 300.0, 400.0]], device=device),
            'labels': torch.tensor([1, 15], device=device)
        },
        {
            'boxes': torch.tensor([[150.0, 80.0, 450.0, 500.0]], device=device),
            'labels': torch.tensor([7], device=device)
        }
    ]
    
    preds = model(images)
    from novadet.postprocess import generate_points, decode_boxes
    feature_sizes = [(p.shape[2], p.shape[3]) for p in preds['cls_logits']]
    points_per_level = generate_points(feature_sizes, model.strides, device)
    all_points = torch.cat(points_per_level, dim=0)
    
    total_loss = torch.tensor(0.0, device=device)
    for b in range(2):
        cls_logits = torch.cat([p[b].permute(1, 2, 0).reshape(-1, 20) for p in preds['cls_logits']], dim=0)
        bbox_pred = torch.cat([p[b].permute(1, 2, 0).reshape(-1, 4) for p in preds['bbox_pred']], dim=0)
        
        # Decode predicted boxes for TAL
        pred_boxes = decode_boxes(all_points, bbox_pred)
        pred_scores = cls_logits.sigmoid()
        
        target_scores, target_boxes, pos_mask = tal.assign(
            pred_scores.detach(), pred_boxes.detach(), all_points,
            targets[b]['boxes'], targets[b]['labels']
        )
        
        loss_dict = criterion(
            cls_logits, pred_boxes, None,
            target_scores, target_boxes, None
        )
        print(f"Image {b} Loss: Total={loss_dict['total'].item():.4f}, Cls={loss_dict['cls'].item():.4f}, Reg={loss_dict['reg'].item():.4f}")
        total_loss = total_loss + loss_dict['total']
        
    total_loss.backward()
    print("✅ Backward pass successful! Gradients computed cleanly with Task-Aligned Learning.")

if __name__ == '__main__':
    main()
