"""
Rigorous Profiling & Benchmark for NovaDet Champion Checkpoint.

Measures:
1. Component-level timing breakdown: Backbone vs Neck (FPN+Attn) vs Head vs Post-Processing
2. Synchronized inference throughput (FPS & latency in ms) on MPS
3. Baseline evaluation under the official PASCAL VOC 2007 protocol (with difficult handling)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import torch
import numpy as np

from config import get_device, VOC_CLASSES
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader, create_test_dataloader
from novadet.postprocess import postprocess_detections
from novadet.engine.evaluator import Evaluator


def profile_components(model, device, image_size=576, num_warmup=10, num_repeats=50):
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    
    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(x)
        if device.type == 'mps':
            torch.mps.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()
            
    print(f"\n{'='*65}")
    print(f"🔬 NovaDet Latency Breakdown on {device.type.upper()} ({image_size}x{image_size})")
    print(f"{'='*65}")
    
    times_backbone = []
    times_neck = []
    times_head = []
    times_post = []
    times_total = []
    
    with torch.no_grad():
        for _ in range(num_repeats):
            if device.type == 'mps':
                torch.mps.synchronize()
            t0 = time.perf_counter()
            
            # 1. Backbone
            bb_feats = model.backbone(x)
            if device.type == 'mps':
                torch.mps.synchronize()
            t1 = time.perf_counter()
            
            # 2. Neck (FPN + Attention)
            fpn_feats = model.fpn(bb_feats)
            att_feats = model.attention(fpn_feats)
            if device.type == 'mps':
                torch.mps.synchronize()
            t2 = time.perf_counter()
            
            # 3. Head
            predictions = model.head(att_feats)
            if device.type == 'mps':
                torch.mps.synchronize()
            t3 = time.perf_counter()
            
            # 4. Post-processing
            dets = postprocess_detections(
                predictions['cls_logits'],
                predictions['bbox_pred'],
                predictions['centerness'],
                image_sizes=[(image_size, image_size)],
                score_threshold=0.035,
                nms_threshold=0.5,
                centerness_power=0.28,
            )
            if device.type == 'mps':
                torch.mps.synchronize()
            t4 = time.perf_counter()
            
            times_backbone.append((t1 - t0) * 1000)
            times_neck.append((t2 - t1) * 1000)
            times_head.append((t3 - t2) * 1000)
            times_post.append((t4 - t3) * 1000)
            times_total.append((t4 - t0) * 1000)
            
    mean_bb = np.mean(times_backbone)
    mean_neck = np.mean(times_neck)
    mean_head = np.mean(times_head)
    mean_post = np.mean(times_post)
    mean_tot = np.mean(times_total)
    fps = 1000.0 / mean_tot
    
    print(f"  Backbone (ResNet-50)   : {mean_bb:6.2f} ms ({mean_bb/mean_tot*100:4.1f}%)")
    print(f"  Neck (FPN + Attention) : {mean_neck:6.2f} ms ({mean_neck/mean_tot*100:4.1f}%)")
    print(f"  Head (FCOS Towers)     : {mean_head:6.2f} ms ({mean_head/mean_tot*100:4.1f}%)")
    print(f"  Post-Processing (NMS)  : {mean_post:6.2f} ms ({mean_post/mean_tot*100:4.1f}%)")
    print(f"  -------------------------------------------------------------")
    print(f"  Total Forward Latency  : {mean_tot:6.2f} ms | Synchronized FPS: {fps:4.1f}")
    print(f"{'='*65}\n")
    return {
        'backbone_ms': mean_bb,
        'neck_ms': mean_neck,
        'head_ms': mean_head,
        'postprocess_ms': mean_post,
        'total_ms': mean_tot,
        'fps': fps,
    }


def evaluate_benchmark(model, device, eval_batches=None, use_test_set=True):
    image_size = 576
    batch_size = 4
    if use_test_set:
        print(f"Loading official VOC2007 TEST set (4,952 images)...")
        loader = create_test_dataloader(image_size=image_size, batch_size=batch_size, num_workers=2, keep_difficult=True)
        split_name = "VOC2007 Test (Official Benchmark)"
    else:
        print(f"Loading VOC2007 VAL set (2,510 images)...")
        loader = create_val_dataloader(image_size=image_size, batch_size=batch_size, num_workers=2, image_set='val', keep_difficult=True)
        split_name = "VOC2007 Val"
        
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.28,
        device=device,
        use_07_metric=True,
    )
    
    print(f"\nRunning evaluation on {split_name} (max_batches={eval_batches or 'FULL'})...")
    metrics = evaluator.evaluate(model, loader, max_batches=eval_batches)
    return metrics


def main():
    device = torch.device(get_device())
    print(f"Using device: {device}")
    
    ckpt_path = "checkpoints/novadet_best.pt"
    print(f"Loading champion model from: {ckpt_path}")
    model, ckpt = NovaDet.load_checkpoint(ckpt_path, device=str(device))
    model.eval()
    
    # 1. Profile components
    profile_components(model, device, image_size=576)
    
    # 2. Evaluate on 100 batches of the official VOC2007 test set to get our first calibrated benchmark
    metrics = evaluate_benchmark(model, device, eval_batches=100, use_test_set=True)
    print("\nBenchmark completed successfully!")


if __name__ == '__main__':
    main()
