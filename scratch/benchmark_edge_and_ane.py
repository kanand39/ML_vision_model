#!/usr/bin/env python3
"""
Phase C & Phase D1 Hardware Deployment Benchmark Suite:
1. Raspberry Pi 5 / ARM Edge Proxy: ONNX Runtime CPU (FP32 & Dynamic INT8, intra_op_num_threads=4)
2. Apple Neural Engine (ANE): CoreML .mlpackage (FP16, compute_units=ALL)
3. Apple Silicon GPU: PyTorch MPS (Conv+BN Fused, batch=1 synchronized)

Measures artifact disk size (MB), P50 / Mean latency (ms), and FPS for both
NovaDet-Nano (416x416) and NovaDet-Slim v2 WiSE-FT (576x576).
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from novadet.model import NovaDet


def _artifact_size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def benchmark_mps_fused(ckpt_path: Path, image_size: int, warmup: int = 15, iters: int = 50) -> dict:
    device = torch.device("mps")
    model, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval().fuse()
    x = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        torch.mps.synchronize()

        latencies = []
        for _ in range(iters):
            torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            torch.mps.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

    del model
    torch.mps.empty_cache()
    mean_ms = float(np.mean(latencies))
    p50_ms = float(np.median(latencies))
    return {"mean_ms": round(mean_ms, 2), "p50_ms": round(p50_ms, 2), "fps": round(1000.0 / mean_ms, 2)}


def benchmark_ort_cpu(onnx_path: Path, image_size: int, threads: int = 4, warmup: int = 10, iters: int = 40) -> dict:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    x_np = np.random.randn(1, 3, image_size, image_size).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {"images": x_np})

    latencies = []
    for _ in range(iters):
        t0 = time.perf_counter()
        session.run(None, {"images": x_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies))
    p50_ms = float(np.median(latencies))
    return {
        "size_mb": round(_artifact_size_mb(onnx_path), 2),
        "threads": threads,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "fps": round(1000.0 / mean_ms, 2),
    }


def benchmark_coreml_ane(mlpkg_path: Path, image_size: int, warmup: int = 15, iters: int = 50) -> dict:
    had_tf = "tensorflow" in sys.modules
    if not had_tf:
        sys.modules["tensorflow"] = None
    try:
        import coremltools as ct
    finally:
        if not had_tf and sys.modules.get("tensorflow") is None:
            sys.modules.pop("tensorflow", None)

    mlmodel = ct.models.MLModel(str(mlpkg_path), compute_units=ct.ComputeUnit.ALL)
    x_np = np.random.randn(1, 3, image_size, image_size).astype(np.float32)

    for _ in range(warmup):
        mlmodel.predict({"images": x_np})

    latencies = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict({"images": x_np})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies))
    p50_ms = float(np.median(latencies))
    return {
        "size_mb": round(_artifact_size_mb(mlpkg_path), 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50_ms, 2),
        "fps": round(1000.0 / mean_ms, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark Edge ONNX INT8 & Apple Neural Engine CoreML")
    parser.add_argument("--nano-ckpt", type=str, default="checkpoints/novadet_nano_best.pt")
    parser.add_argument("--slim-ckpt", type=str, default="checkpoints/novadet_v2_wise_ft.pt")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep exported ONNX/CoreML artifacts in checkpoints/exported/")
    args = parser.parse_args()

    export_dir = PROJECT_ROOT / "checkpoints" / "exported"
    export_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. Benchmark NovaDet-Nano (416x416) if available
    nano_ckpt = PROJECT_ROOT / args.nano_ckpt
    if nano_ckpt.exists():
        print(f"\n{'='*75}")
        print(f"⚡ BENCHMARKING NOVADET-NANO ({nano_ckpt.name} @ 416x416)")
        print(f"{'='*75}")
        m_nano, _ = NovaDet.load_checkpoint(str(nano_ckpt), device="cpu")
        params_m = m_nano.count_parameters()["total"] / 1e6

        onnx_fp32 = export_dir / "novadet_nano_fp32.onnx"
        onnx_int8 = export_dir / "novadet_nano_int8.onnx"
        cml_pkg = export_dir / "novadet_nano_ane.mlpackage"

        m_nano.export_onnx(str(onnx_fp32), image_size=416, fuse=True, fp16=False)
        m_nano, _ = NovaDet.load_checkpoint(str(nano_ckpt), device="cpu")
        m_nano.export_onnx_int8(str(onnx_int8), image_size=416, fuse=True)
        m_nano, _ = NovaDet.load_checkpoint(str(nano_ckpt), device="cpu")
        m_nano.export_coreml(str(cml_pkg), image_size=416, fuse=True, fp16=True)

        res_mps = benchmark_mps_fused(nano_ckpt, image_size=416)
        res_ort32 = benchmark_ort_cpu(onnx_fp32, image_size=416, threads=4)
        res_ort8 = benchmark_ort_cpu(onnx_int8, image_size=416, threads=4)
        res_ane = benchmark_coreml_ane(cml_pkg, image_size=416)

        report["novadet_nano_416"] = {
            "params_millions": round(params_m, 2),
            "mps_fused_fp32": res_mps,
            "ort_cpu_4thread_fp32": res_ort32,
            "ort_cpu_4thread_int8": res_ort8,
            "coreml_ane_fp16": res_ane,
        }
        print(f"  • Params:                {params_m:.2f}M")
        print(f"  • PyTorch MPS Fused:     {res_mps['mean_ms']:.2f} ms ({res_mps['fps']:.2f} FPS)")
        print(f"  • ORT 4-Core ARM FP32:   {res_ort32['mean_ms']:.2f} ms ({res_ort32['fps']:.2f} FPS) | {res_ort32['size_mb']:.2f} MB")
        print(f"  • ORT 4-Core ARM INT8:   {res_ort8['mean_ms']:.2f} ms ({res_ort8['fps']:.2f} FPS) | {res_ort8['size_mb']:.2f} MB")
        print(f"  • CoreML ANE FP16:       {res_ane['mean_ms']:.2f} ms ({res_ane['fps']:.2f} FPS) | {res_ane['size_mb']:.2f} MB")

    # 2. Benchmark NovaDet-Slim v2 WiSE-FT (576x576) on CoreML ANE & MPS
    slim_ckpt = PROJECT_ROOT / args.slim_ckpt
    if slim_ckpt.exists():
        print(f"\n{'='*75}")
        print(f"🚀 BENCHMARKING NOVADET-SLIM V2 WISE-FT ({slim_ckpt.name} @ 576x576)")
        print(f"{'='*75}")
        m_slim, _ = NovaDet.load_checkpoint(str(slim_ckpt), device="cpu")
        params_m = m_slim.count_parameters()["total"] / 1e6
        cml_slim = export_dir / "novadet_slim_v2_ane.mlpackage"
        m_slim.export_coreml(str(cml_slim), image_size=576, fuse=True, fp16=True)

        res_slim_mps = benchmark_mps_fused(slim_ckpt, image_size=576)
        res_slim_ane = benchmark_coreml_ane(cml_slim, image_size=576)

        report["novadet_slim_v2_576"] = {
            "params_millions": round(params_m, 2),
            "mps_fused_fp32": res_slim_mps,
            "coreml_ane_fp16": res_slim_ane,
        }
        print(f"  • Params:                {params_m:.2f}M")
        print(f"  • PyTorch MPS Fused:     {res_slim_mps['mean_ms']:.2f} ms ({res_slim_mps['fps']:.2f} FPS)")
        print(f"  • CoreML ANE FP16:       {res_slim_ane['mean_ms']:.2f} ms ({res_slim_ane['fps']:.2f} FPS) | {res_slim_ane['size_mb']:.2f} MB")

    out_json = PROJECT_ROOT / "benchmarks_edge_and_ane.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved hardware benchmark telemetry to {out_json}")

    if not args.keep_artifacts:
        shutil.rmtree(export_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
