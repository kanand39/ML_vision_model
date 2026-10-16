"""
Official VOC2007 Test Set Benchmark for Champion NovaDet Checkpoint.
Evaluates all 4,952 images with difficult handling per Everingham et al.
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
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default="checkpoints/novadet_slim_best.pt", help="Checkpoint to evaluate")
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    print(f"Loading checkpoint: {ckpt_path}")
    model, ckpt_meta = NovaDet.load_checkpoint(ckpt_path, device=device)
    model.eval()
    
    print("Loading official VOC2007 test set (4,952 images)...")
    loader = create_test_dataloader(image_size=576, batch_size=8, num_workers=0, keep_difficult=True)
    
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=None) # Full 4,952 test images
    elapsed = time.time() - t0
    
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
    
    # Save dedicated results file
    tag = "slim_best" if "slim" in ckpt_path else "exp179"
    out_path = PROJECT_ROOT / f"official_test_{tag}.json"
    with open(out_path, 'w') as f:
        json.dump(clean_results, f, indent=2)
    print(f"\nSaved official benchmark results to {out_path}")
    
    # Also backup prior baseline and update official_test_baseline.json
    baseline_path = PROJECT_ROOT / "official_test_baseline.json"
    prior_path = PROJECT_ROOT / "official_test_baseline_prior_exp175.json"
    if baseline_path.exists() and not prior_path.exists():
        import shutil
        shutil.copy(baseline_path, prior_path)
        print(f"Backed up prior official test baseline to {prior_path}")
        
    with open(baseline_path, 'w') as f:
        json.dump(clean_results, f, indent=2)
    print(f"Updated {baseline_path}")

    print(f"\n{'='*60}")
    print(f"🏁 OFFICIAL VOC2007 TEST BENCHMARK RESULTS (Exp 179 Champion)")
    print(f"{'='*60}")
    print(f"Official VOC2007 Test 11-point mAP:  {results['mAP_11point']:.4f}")
    print(f"Official VOC2007 Test Continuous mAP: {results['mAP_continuous']:.4f}")
    print(f"Synchronized FPS:                    {results['fps']:.2f} ({results['total_images']} images in {elapsed:.1f}s)")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
