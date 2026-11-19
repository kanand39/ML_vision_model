"""
Official VOC2007 Test Set Evaluation for NovaDet-Slim v2 / NovaDet-Pro.
Evaluates all 4,952 test images under official PASCAL VOC protocol with keep_difficult=True.
Supports configurable resolution (--image-size) and score floor (--score-threshold).
"""

import sys
import json
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.data.dataloader import create_test_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device

def main():
    parser = argparse.ArgumentParser(description="Official VOC2007 Test Benchmark")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/novadet_v2_best.pt", help="Path to checkpoint")
    parser.add_argument("--image-size", type=int, default=576, help="Evaluation resolution (default: 576)")
    parser.add_argument("--score-threshold", type=float, default=0.035, help="Confidence threshold before NMS (default: 0.035)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8)")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path (default: auto)")
    args = parser.parse_args()

    device = torch.device(get_device())
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    print(f"\n{'='*70}")
    print(f"🔬 OFFICIAL VOC2007 TEST BENCHMARK: NOVADET-SLIM V2")
    print(f"Device: {device} | Evaluation Size: {args.image_size}x{args.image_size} | score_threshold: {args.score_threshold}")
    print(f"keep_difficult: True | Batch Size: {args.batch_size}")
    print(f"{'='*70}\n")
    
    print(f"Loading checkpoint: {ckpt_path}")
    model, ckpt_meta = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()
    print(f"Checkpoint Metadata: {ckpt_meta.get('metrics', {})}")
    
    print(f"\nPreparing official VOC2007 test set dataloader (4,952 images @ {args.image_size}px)...")
    loader = create_test_dataloader(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=2,
        keep_difficult=True,
    )
    
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=args.score_threshold,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    print("\nStarting full official evaluation across all 4,952 test images...")
    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=None)
    elapsed = time.time() - t0
    
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
    else:
        suffix = f"_{args.image_size}" if args.image_size != 576 else ""
        stem = ckpt_path.stem.replace("_best", "")
        output_path = PROJECT_ROOT / f"official_test_{stem}{suffix}.json"
    clean_results = {
        'checkpoint': str(ckpt_path),
        'backbone': ckpt_meta.get('backbone_type', 'resnet50'),
        'image_size': args.image_size,
        'score_threshold': args.score_threshold,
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
    print(f"🏁 OFFICIAL VOC2007 TEST BENCHMARK RESULTS ({args.image_size}x{args.image_size})")
    print(f"{'='*70}")
    print(f"Total Test Images:          {results['total_images']}")
    print(f"Total Evaluation Time:     {elapsed:.1f}s ({results['fps']:.2f} FPS)")
    print(f"Official 11-point mAP:     {results['mAP_11point']:.4f} ({results['mAP_11point']*100:.2f}%)")
    print(f"Continuous Area mAP:       {results['mAP_continuous']:.4f} ({results['mAP_continuous']*100:.2f}%)")
    print(f"{'='*70}\n")
    
    # Load 576px Exp 188 baseline for delta comparison
    baseline_path = PROJECT_ROOT / "official_test_novadet_v2.json"
    if baseline_path.exists() and args.image_size != 576:
        with open(baseline_path, 'r') as f:
            base_data = json.load(f)
        b_11p = base_data.get('mAP_11point', 0.0)
        b_cont = base_data.get('mAP_continuous', 0.0)
        d_11p = results['mAP_11point'] - b_11p
        d_cont = results['mAP_continuous'] - b_cont
        print(f"DELTA OVER 576px SLIM v2 CHAMPION (Exp 188):")
        print(f"  11-point mAP:     {results['mAP_11point']*100:.2f}% vs {b_11p*100:.2f}% ({d_11p*100:+.2f}%)")
        print(f"  Continuous AP:    {results['mAP_continuous']*100:.2f}% vs {b_cont*100:.2f}% ({d_cont*100:+.2f}%)")
        print(f"\n{'Class':<14} | {'576px AP (%)':<14} | {f'{args.image_size}px AP (%)':<14} | {'Delta (%)':<10}")
        print(f"{'-'*60}")
        for cname in sorted(results['per_class'].keys()):
            prior_ap = base_data.get('per_class', {}).get(cname, {}).get('AP_11p', 0.0) * 100
            new_ap = results['per_class'][cname].get('AP_11p', 0.0) * 100
            diff = new_ap - prior_ap
            print(f"{cname:<14} | {prior_ap:6.2f}%       | {new_ap:6.2f}%       | {diff:+6.2f}%")
            
    print(f"\nSaved official benchmark report to: {output_path}")

if __name__ == '__main__':
    main()
