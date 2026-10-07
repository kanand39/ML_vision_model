"""
Official VOC2007 Test Set Evaluation for Champion NovaDet (Exp 175).
Evaluates all 4,952 images with difficult handling per Everingham et al. standard protocol,
comparing directly against the official baseline (0.6935 mAP).
"""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.data.dataloader import create_test_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device

def main():
    device = torch.device(get_device())
    print(f"Device: {device}")
    
    ckpt_path = "checkpoints/novadet_best.pt"
    print(f"Loading champion checkpoint from {ckpt_path}...")
    model, ckpt_meta = NovaDet.load_checkpoint(ckpt_path, device=device)
    model.eval()
    
    # Load baseline for comparison
    baseline_path = PROJECT_ROOT / "official_test_baseline.json"
    baseline_data = None
    if baseline_path.exists():
        with open(baseline_path, 'r') as f:
            baseline_data = json.load(f)
        print(f"Loaded baseline from {baseline_path} (11p mAP: {baseline_data.get('mAP_11point', 0.0):.4f})")
    
    print("Preparing official VOC2007 test dataloader (4,952 images)...")
    loader = create_test_dataloader(image_size=576, batch_size=8, num_workers=2, keep_difficult=True)
    
    # TAL uses pure classification probability (centerness_power=0.0)
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.05,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    print("\nStarting full official VOC2007 test evaluation...")
    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=None)
    elapsed = time.time() - t0
    
    output_path = PROJECT_ROOT / "official_test_champion_exp175.json"
    clean_results = {
        'checkpoint': ckpt_path,
        'image_size': 576,
        'total_images': results['total_images'],
        'eval_time_sec': elapsed,
        'fps': results['fps'],
        'mAP_11point': results['mAP_11point'],
        'mAP_continuous': results['mAP_continuous'],
        'per_class': results['per_class']
    }
    
    with open(output_path, 'w') as f:
        json.dump(clean_results, f, indent=2)
        
    print(f"\n{'='*70}")
    print(f"OFFICIAL VOC2007 TEST BENCHMARK RESULTS")
    print(f"{'='*70}")
    print(f"Total Test Images:       {results['total_images']}")
    print(f"Total Evaluation Time:  {elapsed:.1f}s ({results['fps']:.2f} FPS)")
    print(f"Official 11-point mAP:  {results['mAP_11point']:.4f}")
    print(f"Continuous Area mAP:    {results['mAP_continuous']:.4f}")
    
    if baseline_data:
        base_11p = baseline_data.get('mAP_11point', 0.0)
        base_cont = baseline_data.get('mAP_continuous', 0.0)
        delta_11p = results['mAP_11point'] - base_11p
        delta_cont = results['mAP_continuous'] - base_cont
        print(f"\nCOMPARISON TO BASELINE:")
        print(f"  11-point mAP:  {results['mAP_11point']:.4f} vs {base_11p:.4f} ({delta_11p:+.4f} / {delta_11p*100:+.2f}%)")
        print(f"  Continuous AP: {results['mAP_continuous']:.4f} vs {base_cont:.4f} ({delta_cont:+.4f} / {delta_cont*100:+.2f}%)")
        print(f"  FPS:           {results['fps']:.1f} vs {baseline_data.get('fps', 0.0):.1f}")
        
        print(f"\n{'Class':<14} | {'Baseline AP':<12} | {'Exp 175 AP':<12} | {'Delta':<10}")
        print(f"{'-'*55}")
        for cname in sorted(results['per_class'].keys()):
            b_ap = baseline_data.get('per_class', {}).get(cname, {}).get('AP_11p', 0.0)
            c_ap = results['per_class'][cname].get('AP_11p', 0.0)
            diff = c_ap - b_ap
            print(f"{cname:<14} | {b_ap*100:6.2f}%      | {c_ap*100:6.2f}%      | {diff*100:+6.2f}%")
            
    print(f"{'='*70}\n")
    print(f"Saved results to: {output_path}")

if __name__ == '__main__':
    main()
