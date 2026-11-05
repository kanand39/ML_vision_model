#!/usr/bin/env python3
"""
Ablation Experiment: Is the C2 -> P3 Feature Bridge Actually Beneficial?

Compares Tier 2 checkpoint (novadet_pass_20.pt):
Condition A: Learned gamma_c2 (-0.2856) (Active Bridge)
Condition B: gamma_c2 = 0.0 (Ablated Bridge, identical head & backbone)

Evaluates on VOC2007 val (2,510 images).
"""

import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_device, CHECKPOINT_DIR
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator

def main():
    device = torch.device(get_device())
    ckpt_path = Path(CHECKPOINT_DIR) / "novadet_pass_20.pt"
    
    val_loader = create_val_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )
    
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    print("\n" + "="*70)
    print("🔬 C2 FEATURE BRIDGE ABLATION STUDY (VOC2007 VAL, 2,510 IMAGES)")
    print("="*70 + "\n")
    
    # 1. Condition A: Learned gamma_c2
    model_active, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    gamma_val = model_active.fpn.gamma_c2.item()
    print(f"Testing Condition A: Active Bridge (gamma_c2 = {gamma_val:.4f})...")
    res_active = evaluator.evaluate(model_active, val_loader)
    
    # 2. Condition B: Zeroed gamma_c2
    model_zero, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model_zero.fpn.gamma_c2.data.zero_()
    print(f"\nTesting Condition B: Zeroed Bridge (gamma_c2 = {model_zero.fpn.gamma_c2.item():.4f})...")
    res_zero = evaluator.evaluate(model_zero, val_loader)
    
    print("\n" + "="*70)
    print("🏁 ABLATION RESULTS")
    print("="*70)
    print(f"Condition A (Active Bridge gamma={gamma_val:.4f}):")
    print(f"  • 11-point mAP:       {res_active['mAP_11point']:.4f}")
    print(f"  • Continuous mAP:     {res_active['mAP_continuous']:.4f}")
    print(f"Condition B (Ablated gamma=0.0):")
    print(f"  • 11-point mAP:       {res_zero['mAP_11point']:.4f}")
    print(f"  • Continuous mAP:     {res_zero['mAP_continuous']:.4f}")
    delta_11p = res_active['mAP_11point'] - res_zero['mAP_11point']
    delta_cont = res_active['mAP_continuous'] - res_zero['mAP_continuous']
    print(f"Net Bridge Impact:      11p: {delta_11p:+.4f} ({delta_11p*100:+.2f}%) | Cont: {delta_cont:+.4f} ({delta_cont*100:+.2f}%)")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()
