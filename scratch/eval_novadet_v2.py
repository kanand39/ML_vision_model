"""
Official VOC2007 Test Set Evaluation for NovaDet-Slim v2 (COCO-v2 detection backbone).
Evaluates all 4,952 test images under official PASCAL VOC protocol with keep_difficult=True.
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
    print(f"\n{'='*70}")
    print(f"🔬 OFFICIAL VOC2007 TEST BENCHMARK: NOVADET-SLIM V2")
    print(f"Device: {device} | Evaluation Size: 576x576 | keep_difficult: True")
    print(f"{'='*70}\n")
    
    ckpt_path = PROJECT_ROOT / "checkpoints" / "novadet_v2_best.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    model, ckpt_meta = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()
    print(f"Checkpoint Metadata: {ckpt_meta.get('metrics', {})}")
    
    print("\nPreparing official VOC2007 test set dataloader (4,952 images)...")
    loader = create_test_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=2,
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
    
    print("\nStarting full official evaluation across all 4,952 test images...")
    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=None)
    elapsed = time.time() - t0
    
    output_path = PROJECT_ROOT / "official_test_novadet_v2.json"
    clean_results = {
        'checkpoint': str(ckpt_path),
        'backbone': 'resnet50_coco_v2',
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
    print(f"🏁 OFFICIAL VOC2007 TEST BENCHMARK RESULTS (NovaDet-Slim v2)")
    print(f"{'='*70}")
    print(f"Total Test Images:          {results['total_images']}")
    print(f"Total Evaluation Time:     {elapsed:.1f}s ({results['fps']:.2f} FPS)")
    print(f"Official 11-point mAP:     {results['mAP_11point']:.4f} ({results['mAP_11point']*100:.2f}%)")
    print(f"Continuous Area mAP:       {results['mAP_continuous']:.4f} ({results['mAP_continuous']*100:.2f}%)")
    print(f"{'='*70}\n")
    
    # Load Exp 185 baseline for delta comparison
    baseline_path = PROJECT_ROOT / "official_test_baseline.json"
    if baseline_path.exists():
        with open(baseline_path, 'r') as f:
            base_data = json.load(f)
        b_11p = base_data.get('mAP_11point', 0.0)
        b_cont = base_data.get('mAP_continuous', 0.0)
        d_11p = results['mAP_11point'] - b_11p
        d_cont = results['mAP_continuous'] - b_cont
        print(f"DELTA OVER PREVIOUS SLIM CHAMPION:")
        print(f"  11-point mAP:     {results['mAP_11point']*100:.2f}% vs {b_11p*100:.2f}% ({d_11p*100:+.2f}%)")
        print(f"  Continuous AP:    {results['mAP_continuous']*100:.2f}% vs {b_cont*100:.2f}% ({d_cont*100:+.2f}%)")
        print(f"\n{'Class':<14} | {'Prior AP (%)':<14} | {'v2 AP (%)':<14} | {'Delta (%)':<10}")
        print(f"{'-'*60}")
        for cname in sorted(results['per_class'].keys()):
            prior_ap = base_data.get('per_class', {}).get(cname, {}).get('AP_11p', 0.0) * 100
            new_ap = results['per_class'][cname].get('AP_11p', 0.0) * 100
            diff = new_ap - prior_ap
            print(f"{cname:<14} | {prior_ap:6.2f}%       | {new_ap:6.2f}%       | {diff:+6.2f}%")
            
    print(f"\nSaved official benchmark report to: {output_path}")

if __name__ == '__main__':
    main()

