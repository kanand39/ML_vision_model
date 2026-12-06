# NovaDet v2.2 Architecture — Technical Deep Dive

## 1. System Overview & Multi-Tier Stack

NovaDet is a high-throughput, anchor-free object detection & tracking framework built in PyTorch and optimized for Apple Silicon (MPS + CoreML Neural Engine), CUDA, and ARM Edge (ONNX Runtime). Across 199 controlled experiments under a zero-leakage Pascal VOC 07+12 split (`14,041` train / `2,510` val / `4,952` test), the system spans four deployment tiers:

| Tier | Model / Configuration | Input Res | VOC07 Test 11p | VOC07 Test Cont | Hardware Latency / Throughput |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Tier 0 (Edge Nano)** | `NovaDet-Nano` (`MobileNetV3-Large`, `5.34M` params) | `416²` | **`69.79%`** | **`71.78%`** | **`1.72ms` (`581.8 FPS` ANE) / `14.61ms` (`68.5 FPS` 4-Core ARM) / `5.7 MB` INT8** |
| **Tier 1 (Real-Time)** | `NovaDet-Slim v2` WiSE-FT (`novadet_v2_wise_ft.pt`) | `576²` | **`85.95%`** | **`90.30%`** | **`18.62ms` (`53.71 FPS` ANE) / `42.8ms` (`23.35 FPS` MPS Fwd)** |
| **Tier 2 (High-Acc Single)** | `NovaDet-Pro` (`novadet_pro_best.pt`, MaskRCNN-v2 basin) | `640²` | **`86.10%`** | **`90.79%`** | **`69.4ms` (`14.42 FPS` MPS E2E)** |
| **Tier 2+ (Custom 2-Basin)** | `Slim v2` + `Pro` 4-View WBF Ensemble | `640²` | **`87.19%`** | **`92.47%`** | `242.1ms` (`4.13 FPS` MPS) |
| **Offline SOTA (4-Basin)** | `NovaDet` 2-Basin + `RT-DETR-R101-O365` + `D-FINE-XLarge-O365` | `640²` | **`90.00%`** | **`95.09%`** | `621.1ms` (`1.61 FPS` MPS, `99.91%` GT Recall) |

---

## 2. Core Architectural Components (`NovaDet-Slim v2` & `NovaDet-Pro`)

### A. Detection-Pretrained Backbone Basins (`novadet/backbone.py`)
Empirically, ImageNet-1K classification pretraining underperforms on cluttered indoor categories (`chair`, `pottedplant`, `bottle`, `diningtable`) when fine-tuned on 14k VOC images. NovaDet maps two orthogonal COCO multi-object supervision basins 1:1 into `ResNetBackbone`:
1. **`FasterRCNN_ResNet50_FPN_V2` Basin (`NovaDet-Slim v2`)**: Box-regression pretraining prior.
2. **`MaskRCNN_ResNet50_FPN_V2` Basin (`NovaDet-Pro`)**: Dense pixel-level instance-mask supervision prior, sharpening occluded object boundaries (`+3.18%` on `pottedplant`).
- **Inference Fusion (`model.fuse()`)**: Fuses all 53 `Conv2d + BatchNorm2d` pairs algebraically into single `Conv2d` kernels at inference time, eliminating BatchNorm memory bandwidth overhead with zero numerical drift.

### B. Balanced PAFPN + SPPF + BiFPN Skips (`novadet/fpn.py`)
- **SPPF Context Bottleneck**: Applies sequential `(5×5)` max-pooling cascades (equivalent to `5×5, 9×9, 13×13` receptive fields) atop `C5` (`2048 -> 256` ch).
- **Bidirectional Aggregation**: Combines top-down semantic upsampling (`P5 -> P3`) with bottom-up PANet localization pathways (`N3 -> N7`, strides `8, 16, 32, 64, 128`) and residual cross-scale skip connections.

### C. Latency-Pruned Coordinate Attention + CBAM (`novadet/attention.py`)
- Uses factorized 1D horizontal and vertical Coordinate Attention + lightweight CBAM gating across `P3–P7`.
- **Surgical Pruning**: Hardware profiling showed the legacy 5-branch `UnifiedStructuralContext` (USC) cost `4.74ms/frame`. Pruning USC cut attention parameters by `91%` and pushed real-time throughput above `23.3 FPS` with zero mAP loss.

### D. Decoupled Dense-Highway Head & Task-Aligned Learning (`novadet/head.py`, `novadet/losses.py`)
- **Inter-Tower Dense Highways**: Four-layer classification and box-regression `Conv2d + GroupNorm + SiLU` towers exchange intermediate features via learned cross-task highway projections (`+1.38%` mAP).
- **Task-Aligned Learning (TAL)**: Dynamically assigns foreground anchors using joint classification-localization alignment $t = s^\alpha \cdot \text{IoU}^\beta$, supervised by continuous **Quality Focal Loss (QFL)** and **Complete IoU (CIoU)** regression (`centerness_power = 0.0` at inference).

---

## 3. Weight-Space & Cross-Paradigm Ensembling

1. **Cross-Basin Distillation + Same-Basin WiSE-FT (`Exp 194–195`)**:
   - Distilling the `92.47%` 2-Basin WBF teacher into `Slim v2` (`CrossBasinDistillationLoss`: soft QFL-KD + confidence-weighted CIoU-KD) lifted occluded tail classes (`pottedplant` `+4.87%` on dev).
   - Linear weight interpolation $\theta_{0.5} = 0.5\theta_{\text{best}} + 0.5\theta_{\text{kd}}$ (`novadet_v2_wise_ft.pt`) combined sharp salient peaks with tail boundary gains, lifting Official VOC2007 Test 11p from `85.75% -> 85.95%` at **`0 ms` extra latency**.
2. **4-Basin Cross-Backbone WBF (`Exp 196–197`)**:
   - In 11-point VOC2007 AP, missing even 1 GT object sets `p(r=1.0) = 0`, capping a class at `10/11 = 90.91%`.
   - Fusing our two local CNN basins (`Slim v2 WiSE-FT` + `Pro`) with global NMS-free Objects365 query Transformers (`RT-DETR-R101-O365` + `D-FINE-XLarge-O365` `HGNetv2-B5`) via validation-calibrated Soft-Tail WBF recovers **`99.91%` (`12,021 / 12,032`)** of all test objects, achieving **`90.00%` (`0.900028`) 11-point mAP and `95.09%` (`0.950915`) Continuous Area mAP**.

---

## 4. Production Export & Live Tracking (`export.py`, `novadet/tracker.py`)

`NovaDet` wraps the fused detector in a static 15-tensor tuple output (`cls_p3..p7, bbox_p3..p7, ctr_p3..p7`), supporting:
- **CoreML ANE FP16 (`.mlpackage`)**: Runs natively on the Apple Neural Engine (`18.62ms` / `53.71 FPS` @ `79.69 MB` for `Slim v2`; `1.72ms` / `581.77 FPS` @ `10.62 MB` for `Nano`).
- **Dynamic INT8 ONNX (`export_onnx_int8`)**: Compresses `NovaDet-Nano` to `5.70 MB` (`3.6x` reduction) for Raspberry Pi 5 / ARM edge deployment (`36.02 FPS` INT8 / `68.46 FPS` FP32 on 4-core ARM CPU).
- **Fused FP32 / FP16 TorchScript**: `158.9 MB` FP32 / `79.7 MB` FP16.
- **Zero-Training ByteTrack MOT (`novadet/tracker.py`)**: 8-state constant-velocity Kalman filter (`cx, cy, w, h, vx, vy, vw, vh`) with two-stage Hungarian IoU association (high-confidence first, then low-score occlusion recovery) integrated directly into `demo.py` (`t` hotkey).
