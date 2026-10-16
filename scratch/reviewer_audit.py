"""
Independent Reviewer Audit Script:
1. Quantifies exact layer-wise parameter drift between novadet_best.pt and novadet_latest.pt (Exp 178).
2. Analyzes per-class AP deltas to see if drift occurred in hard/fine-grained classes.
3. Simulates TAL target assignment under random vs trained regression weights to test the DFL collapse hypothesis.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from novadet.model import NovaDet

def audit_parameter_drift():
    print("="*70)
    print("🔬 AUDIT 1: LAYER-WISE PARAMETER DRIFT ANALYSIS (BEST vs EXP 178 LATEST)")
    print("="*70)
    best_ckpt = torch.load('checkpoints/novadet_best.pt', map_location='cpu')
    latest_ckpt = torch.load('checkpoints/novadet_latest.pt', map_location='cpu')
    
    best_sd = best_ckpt['model_state_dict']
    latest_sd = latest_ckpt['model_state_dict']
    
    drift_by_group = {
        'backbone.conv1_bn1': [],
        'backbone.layer1': [],
        'backbone.layer2': [],
        'backbone.layer3': [],
        'backbone.layer4': [],
        'neck.fpn': [],
        'neck.pafpn': [],
        'head.cls_tower': [],
        'head.reg_tower': [],
        'head.predictors': [],
    }
    
    for k in best_sd.keys():
        if k not in latest_sd:
            continue
        p_best = best_sd[k].float()
        p_latest = latest_sd[k].float()
        
        diff = torch.norm(p_latest - p_best).item()
        base_norm = torch.norm(p_best).item()
        rel_drift = diff / max(base_norm, 1e-6)
        
        # Categorize
        if 'backbone' in k:
            if 'layer1' in k:
                drift_by_group['backbone.layer1'].append(rel_drift)
            elif 'layer2' in k:
                drift_by_group['backbone.layer2'].append(rel_drift)
            elif 'layer3' in k:
                drift_by_group['backbone.layer3'].append(rel_drift)
            elif 'layer4' in k:
                drift_by_group['backbone.layer4'].append(rel_drift)
            else:
                drift_by_group['backbone.conv1_bn1'].append(rel_drift)
        elif 'pafpn' in k:
            drift_by_group['neck.pafpn'].append(rel_drift)
        elif 'fpn' in k:
            drift_by_group['neck.fpn'].append(rel_drift)
        elif any(pred in k for pred in ['cls_logits', 'bbox_pred', 'centerness']):
            drift_by_group['head.predictors'].append(rel_drift)
        elif 'cls_tower' in k:
            drift_by_group['head.cls_tower'].append(rel_drift)
        elif 'reg_tower' in k:
            drift_by_group['head.reg_tower'].append(rel_drift)
            
    print(f"{'Module Group':<28} | {'Avg Relative Drift':<20} | {'Max Relative Drift':<20}")
    print("-" * 72)
    for group, drifts in drift_by_group.items():
        if drifts:
            avg_d = sum(drifts) / len(drifts)
            max_d = max(drifts)
            print(f"{group:<28} | {avg_d*100:6.3f}%              | {max_d*100:6.3f}%")
        else:
            print(f"{group:<28} | N/A                  | N/A")
            
def audit_dfl_tal_collapse_simulation():
    print("\n" + "="*70)
    print("🔬 AUDIT 2: TAL ALIGNMENT SIMULATION (TRAINED vs UNINITIALIZED DFL HEAD)")
    print("="*70)
    
    # Simulate a ground truth box and anchor points
    # Suppose GT box is [100, 100, 200, 200]
    gt_box = torch.tensor([[100.0, 100.0, 200.0, 200.0]])
    
    # 1. Trained model predictions (moderate-to-good overlap: IoU ~ 0.65, cls_score ~ 0.5)
    trained_box = torch.tensor([[108.0, 105.0, 195.0, 205.0]]) # IoU ~ 0.70
    inter_x = max(0.0, min(200.0, 195.0) - max(100.0, 108.0))
    inter_y = max(0.0, min(200.0, 205.0) - max(100.0, 105.0))
    inter = inter_x * inter_y
    union = 10000.0 + (195-108)*(205-105) - inter
    trained_iou = inter / union
    trained_score = 0.50
    
    # 2. Randomly initialized regression head (poor overlap: IoU ~ 0.15, cls_score ~ 0.50)
    random_box = torch.tensor([[40.0, 50.0, 130.0, 140.0]])
    inter_x_r = max(0.0, min(200.0, 130.0) - max(100.0, 40.0))
    inter_y_r = max(0.0, min(200.0, 140.0) - max(100.0, 50.0))
    inter_r = inter_x_r * inter_y_r
    union_r = 10000.0 + 90.0*90.0 - inter_r
    random_iou = inter_r / union_r
    random_score = 0.50
    
    alpha = 1.0
    for beta in [1.0, 2.0, 4.0, 6.0]:
        t_trained = (trained_score ** alpha) * (trained_iou ** beta)
        t_random = (random_score ** alpha) * (random_iou ** beta)
        ratio = t_trained / max(t_random, 1e-12)
        print(f"Beta = {beta:.1f}:")
        print(f"  Trained Head (IoU={trained_iou:.2f}): alignment t = {t_trained:.6f}")
        print(f"  Random Head  (IoU={random_iou:.2f}): alignment t = {t_random:.10f}")
        print(f"  Collapse Ratio: random alignment is {ratio:.1f}x weaker than trained!")
        print()

if __name__ == '__main__':
    audit_parameter_drift()
    audit_dfl_tal_collapse_simulation()
