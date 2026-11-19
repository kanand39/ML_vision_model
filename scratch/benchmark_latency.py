#!/usr/bin/env python3
"""
Benchmark Latency & FPS across Candidate Architectures on Apple Silicon MPS.

Architectures tested:
1. NovaDet-Slim (ResNet-50) Baseline Unfused
2. NovaDet-Slim (ResNet-50) Fused (Conv+BN)
3. NovaDet-Slim + C2->P3 lateral bridge (shallow small-object feature tap)
4. NovaDet-Base (ConvNeXt-Tiny backbone)
5. NovaDet-Base (ResNet-101 backbone)

Measures:
- Warmup iterations to stabilize MPS JIT/caching
- Wall-clock per-frame latency (mean, median, p95)
- Sustained FPS throughput
- Model parameter count (M)
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torchvision.models import resnet101, ResNet101_Weights

from config import get_device, CHECKPOINT_DIR
from novadet.model import NovaDet
from novadet.backbone import ResNetBackbone, ConvNeXtBackbone


class ResNet101Backbone(nn.Module):
    OUT_CHANNELS = {'C3': 512, 'C4': 1024, 'C5': 2048}

    def __init__(self, pretrained: bool = False, freeze_bn: bool = True):
        super().__init__()
        resnet = resnet101(weights=ResNet101_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )
        self.layer1 = resnet.layer1  # C2
        self.layer2 = resnet.layer2  # C3
        self.layer3 = resnet.layer3  # C4
        self.layer4 = resnet.layer4  # C5

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {'C3': c3, 'C4': c4, 'C5': c5}

    def get_out_channels(self):
        return [512, 1024, 2048]


class C2P3BridgeFPN(nn.Module):
    """Wraps baseline FPN with a shallow stride-4 C2->P3 lateral bridge."""
    def __init__(self, base_fpn, c2_channels=256, out_channels=256):
        super().__init__()
        self.base_fpn = base_fpn
        self.c2_lateral = nn.Sequential(
            nn.Conv2d(c2_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features):
        pyramid = self.base_fpn(features)
        # inject c2 into P3 (stride 8)
        if 'C2' in features:
            c2_down = self.c2_lateral(features['C2'])
            pyramid[0] = pyramid[0] + c2_down
        return pyramid


def benchmark_model(model: nn.Module, device: torch.device, name: str, runs: int = 100, warmup: int = 25, img_size: int = 576):
    model.eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
            if device.type == 'mps':
                torch.mps.synchronize()
            elif device.type == 'cuda':
                torch.cuda.synchronize()

    # Timed runs
    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            if device.type == 'mps':
                torch.mps.synchronize()
            elif device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)

    latencies.sort()
    mean_lat = sum(latencies) / len(latencies)
    median_lat = latencies[len(latencies) // 2]
    p95_lat = latencies[int(len(latencies) * 0.95)]
    fps = 1000.0 / mean_lat
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"{name:<38} | {mean_lat:6.2f} ms | {median_lat:6.2f} ms | {p95_lat:6.2f} ms | {fps:5.2f} FPS | {params_m:5.1f}M params")
    return {
        'name': name,
        'mean_ms': mean_lat,
        'median_ms': median_lat,
        'p95_ms': p95_lat,
        'fps': fps,
        'params_m': params_m,
    }


def main():
    device_str = get_device()
    device = torch.device(device_str)
    ckpt_path = Path(CHECKPOINT_DIR) / "novadet_best.pt"

    print("=" * 95)
    print(f"🚀 NOVADET ARCHITECTURE LATENCY & FPS BENCHMARK")
    print(f"Device: {device_str.upper()} | Resolution: 576x576 | Timed Iterations: 100 (Warmup: 25)")
    print("=" * 95)
    print(f"{'Candidate Architecture':<38} | {'Mean':<9} | {'Median':<9} | {'p95':<9} | {'FPS':<9} | {'Params'}")
    print("-" * 95)

    results = []

    # 1. Champion ResNet-50 Unfused
    model_r50, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    res = benchmark_model(model_r50, device, "1. NovaDet-Slim (R50 Baseline Unfused)")
    results.append(res)

    # 2. Champion ResNet-50 Fused
    model_r50_fused, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model_r50_fused.fuse()
    res = benchmark_model(model_r50_fused, device, "2. NovaDet-Slim (R50 Fused Conv+BN)")
    results.append(res)

    # 3. ResNet-50 with C2->P3 bridge simulation
    model_r50_c2 = NovaDet(
        num_classes=20,
        backbone_type="resnet50",
        pretrained_backbone=False,
        use_pafpn=True,
        use_task_aligned=True,
        use_sppf=True,
        use_bifpn_skips=True,
        use_coord_attn=True,
        use_dense_head=True,
        use_aniso_scale=True,
    ).to(device)
    # Monkey-patch forward on backbone to extract C2 and add lateral bridge
    orig_bb_fwd = model_r50_c2.backbone.forward
    def bb_fwd_with_c2(x):
        x = model_r50_c2.backbone.stem(x)
        c2 = model_r50_c2.backbone.layer1(x)
        c3 = model_r50_c2.backbone.layer2(c2)
        c4 = model_r50_c2.backbone.layer3(c3)
        c5 = model_r50_c2.backbone.layer4(c4)
        return {'C2': c2, 'C3': c3, 'C4': c4, 'C5': c5}
    model_r50_c2.backbone.forward = bb_fwd_with_c2
    model_r50_c2.fpn = C2P3BridgeFPN(model_r50_c2.fpn, c2_channels=256, out_channels=256).to(device)
    model_r50_c2.fuse()
    res = benchmark_model(model_r50_c2, device, "3. NovaDet-Slim + C2->P3 Bridge (Fused)")
    results.append(res)

    # 4. ConvNeXt-Tiny Backbone
    model_convnext = NovaDet(
        num_classes=20,
        backbone_type="convnext_tiny",
        pretrained_backbone=False,
        use_pafpn=True,
        use_task_aligned=True,
        use_sppf=True,
        use_bifpn_skips=True,
        use_coord_attn=True,
        use_dense_head=True,
        use_aniso_scale=True,
    ).to(device)
    res = benchmark_model(model_convnext, device, "4. NovaDet-Base (ConvNeXt-Tiny)")
    results.append(res)

    # 5. ResNet-101 Backbone
    model_r101 = NovaDet(
        num_classes=20,
        backbone_type="resnet50",
        pretrained_backbone=False,
        use_pafpn=True,
        use_task_aligned=True,
        use_sppf=True,
        use_bifpn_skips=True,
        use_coord_attn=True,
        use_dense_head=True,
        use_aniso_scale=True,
    ).to(device)
    model_r101.backbone = ResNet101Backbone(pretrained=False).to(device)
    model_r101.fuse()
    res = benchmark_model(model_r101, device, "5. NovaDet-Base (ResNet-101 Fused)")
    results.append(res)

    print("-" * 95)
    print("\nSummary & Pareto Tradeoff Takeaways:")
    baseline_fps = results[1]['fps']
    for r in results:
        fps_diff = r['fps'] - baseline_fps
        pct = (r['fps'] / baseline_fps - 1.0) * 100
        print(f" • {r['name']:<40}: {r['fps']:5.2f} FPS ({pct:+5.1f}% vs Fused Baseline)")


if __name__ == "__main__":
    main()
