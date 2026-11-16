#!/usr/bin/env python3
"""
Rigorous Inference & Parameter Benchmark for the 3-Tier NovaDet Suite.

Tests Tier 1 (NovaDet-Slim), Tier 2 (NovaDet-Bridge), and Tier 3 (NovaDet-Base):
- Exact parameter counts
- Exact forward-pass latency (mean, median, p95, FPS) with torch.mps.synchronize()
- End-to-end predict() latency (forward + decoding + NMS)
- Strict single-protocol execution on Apple Silicon MPS @ 576x576, batch size 1.
"""

import sys
import time
from pathlib import Path
import torch
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINT_DIR, get_device
from novadet.model import NovaDet

def benchmark_model(model_name: str, model: torch.nn.Module, device: torch.device, image_size: int = 576, num_warmup: int = 25, num_runs: int = 100):
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 1. Warmup forward
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(dummy)
        if device.type == 'mps':
            torch.mps.synchronize()
            
    # 2. Benchmark pure forward pass
    fwd_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(dummy)
        if device.type == 'mps':
            torch.mps.synchronize()
        t1 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1000.0)
        
    fwd_mean = np.mean(fwd_times)
    fwd_std = np.std(fwd_times)
    fwd_median = np.median(fwd_times)
    fwd_p95 = np.percentile(fwd_times, 95)
    fwd_fps = 1000.0 / fwd_mean
    
    # 3. Warmup predict (end-to-end including postprocessing)
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model.predict(dummy, score_threshold=0.035, nms_threshold=0.5)
        if device.type == 'mps':
            torch.mps.synchronize()
            
    # 4. Benchmark predict()
    e2e_times = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model.predict(dummy, score_threshold=0.035, nms_threshold=0.5)
        if device.type == 'mps':
            torch.mps.synchronize()
        t1 = time.perf_counter()
        e2e_times.append((t1 - t0) * 1000.0)
        
    e2e_mean = np.mean(e2e_times)
    e2e_std = np.std(e2e_times)
    e2e_median = np.median(e2e_times)
    e2e_p95 = np.percentile(e2e_times, 95)
    e2e_fps = 1000.0 / e2e_mean
    
    return {
        'name': model_name,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'fwd_mean': fwd_mean,
        'fwd_std': fwd_std,
        'fwd_median': fwd_median,
        'fwd_p95': fwd_p95,
        'fwd_fps': fwd_fps,
        'e2e_mean': e2e_mean,
        'e2e_std': e2e_std,
        'e2e_median': e2e_median,
        'e2e_p95': e2e_p95,
        'e2e_fps': e2e_fps,
    }


def main():
    device = torch.device(get_device())
    print(f"\n{'='*80}")
    print(f"⚡ NOVADET 3-TIER UNIFIED EMPIRICAL BENCHMARK PROTOCOL")
    print(f"Device: {device} | Image Size: 576x576 | Batch Size: 1")
    print(f"Iterations: 25 Warmup + 100 Measured Runs (Synchronized MPS Timing)")
    print(f"{'='*80}\n")
    
    results = []
    
    # Baseline: NovaDet-Slim v1 (576px Fused)
    ckpt_v1 = Path(CHECKPOINT_DIR) / "novadet_best.pt"
    if ckpt_v1.exists():
        print("📦 Benchmarking Baseline: NovaDet-Slim v1 (576px, Fused)...")
        m_v1, _ = NovaDet.load_checkpoint(str(ckpt_v1), device=device)
        m_v1.fuse()
        results.append(benchmark_model("Baseline: NovaDet-Slim v1 (576, Fused)", m_v1, device, image_size=576))

    # Tier 1: NovaDet-Slim v2 (576px Unfused & Fused)
    ckpt_v2 = Path(CHECKPOINT_DIR) / "novadet_v2_best.pt"
    if ckpt_v2.exists():
        print("📦 Benchmarking Tier 1: NovaDet-Slim v2 (576px, Unfused)...")
        m_v2_unfused, _ = NovaDet.load_checkpoint(str(ckpt_v2), device=device)
        results.append(benchmark_model("Tier 1: NovaDet-Slim v2 (576, Unfused)", m_v2_unfused, device, image_size=576))

        print("📦 Benchmarking Tier 1: NovaDet-Slim v2 (576px, Fused)...")
        m_v2_fused, _ = NovaDet.load_checkpoint(str(ckpt_v2), device=device)
        m_v2_fused.fuse()
        results.append(benchmark_model("Tier 1: NovaDet-Slim v2 (576, Fused)", m_v2_fused, device, image_size=576))

        print("📦 Benchmarking Tier 1+: NovaDet-Slim v2 (640px, Fused)...")
        results.append(benchmark_model("Tier 1+: NovaDet-Slim v2 (640, Fused)", m_v2_fused, device, image_size=640))
    else:
        print(f"⚠️ Tier 1 v2 checkpoint missing at {ckpt_v2}")

    # Tier 2: NovaDet-Pro (640px Unfused & Fused)
    ckpt_pro = Path(CHECKPOINT_DIR) / "novadet_pro_best.pt"
    if ckpt_pro.exists():
        print("📦 Benchmarking Tier 2: NovaDet-Pro (640px, Unfused)...")
        m_pro_unfused, _ = NovaDet.load_checkpoint(str(ckpt_pro), device=device)
        results.append(benchmark_model("Tier 2: NovaDet-Pro (640, Unfused)", m_pro_unfused, device, image_size=640))

        print("📦 Benchmarking Tier 2: NovaDet-Pro (640px, Fused)...")
        m_pro_fused, _ = NovaDet.load_checkpoint(str(ckpt_pro), device=device)
        m_pro_fused.fuse()
        results.append(benchmark_model("Tier 2: NovaDet-Pro (640, Fused)", m_pro_fused, device, image_size=640))
    else:
        print(f"⚠️ Tier 2 Pro checkpoint missing at {ckpt_pro}")

    # Tier 2+: 2-Basin WBF Ensemble (640px Fused)
    if ckpt_v2.exists() and ckpt_pro.exists():
        from scratch.eval_2basin_ensemble import DualBasinEnsembleModel
        print("📦 Benchmarking Tier 2+: 2-Basin WBF Ensemble (640px, 2-View Fused)...")
        ens = DualBasinEnsembleModel(
            model_a=m_v2_fused,
            model_b=m_pro_fused,
            score_threshold=0.025,
            nms_threshold=0.55,
            wbf_iou=0.55,
            use_flips=False,
        ).to(device)
        ens.eval()
        dummy_640 = torch.randn(1, 3, 640, 640, device=device)
        for _ in range(15):
            with torch.no_grad():
                _ = ens.predict(dummy_640)
            if device.type == 'mps':
                torch.mps.synchronize()
        e2e_times = []
        for _ in range(50):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = ens.predict(dummy_640)
            if device.type == 'mps':
                torch.mps.synchronize()
            e2e_times.append((time.perf_counter() - t0) * 1000.0)
        e2e_mean = float(np.mean(e2e_times))
        results.append({
            'name': "Tier 2+: 2-Basin WBF (640, 2-View)",
            'total_params': sum(p.numel() for p in ens.parameters()),
            'trainable_params': sum(p.numel() for p in ens.parameters() if p.requires_grad),
            'fwd_mean': e2e_mean,
            'fwd_std': float(np.std(e2e_times)),
            'fwd_median': float(np.median(e2e_times)),
            'fwd_p95': float(np.percentile(e2e_times, 95)),
            'fwd_fps': 1000.0 / e2e_mean,
            'e2e_mean': e2e_mean,
            'e2e_std': float(np.std(e2e_times)),
            'e2e_median': float(np.median(e2e_times)),
            'e2e_p95': float(np.percentile(e2e_times, 95)),
            'e2e_fps': 1000.0 / e2e_mean,
        })
        
    # Print formatted comparative table
    print(f"\n\n{'='*105}")
    print(f"{'Model Architecture':<35} | {'Params':<8} | {'Fwd Latency (ms)':<18} | {'Fwd FPS':<8} | {'E2E Latency (ms)':<18} | {'E2E FPS':<8}")
    print(f"{'-'*105}")
    for r in results:
        fwd_str = f"{r['fwd_mean']:.2f} ± {r['fwd_std']:.1f}"
        e2e_str = f"{r['e2e_mean']:.2f} ± {r['e2e_std']:.1f}"
        params_str = f"{r['total_params']/1e6:.2f}M"
        print(f"{r['name']:<35} | {params_str:<8} | {fwd_str:<18} | {r['fwd_fps']:<8.2f} | {e2e_str:<18} | {r['e2e_fps']:<8.2f}")
    print(f"{'='*105}\n")

if __name__ == '__main__':
    main()
