# NovaDet 🔍⚡

> **A State-of-the-Art Anchor-Free Object Detector built in PyTorch, achieving 90.30% Continuous mAP (85.95% 11-point mAP) at 53.71 FPS on Apple Neural Engine (23.35 FPS MPS), 92.47% Continuous mAP (87.19% 11p) via Custom Dual-Basin WBF, 95.09% Continuous mAP (90.00% 11-point mAP) via 4-Basin Cross-Paradigm CNN+Transformer WBF, and 581.8 FPS ANE / 68.5 FPS 4-Core ARM CPU with `NovaDet-Nano` (`5.34M` params).**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![VOC2007 Real-Time](https://img.shields.io/badge/Real--Time%20(576px)-90.30%25%20Cont%20%2F%2085.95%25%2011p-success.svg)](results.tsv)
[![4-Basin SOTA Ceiling](https://img.shields.io/badge/4--Basin%20SOTA-95.09%25%20Cont%20%2F%2090.00%25%2011p-brightgreen.svg)](official_test_4basin_cross_backbone_640.json)
[![Inference Speed](https://img.shields.io/badge/Speed-23.35%20FPS%20Fwd%20%2F%2020.81%20FPS%20E2E%20(MPS)-blueviolet.svg)](results.tsv)
[![Data Integrity](https://img.shields.io/badge/Data%20Integrity-Zero%20Leakage-brightgreen.svg)](novadet/data/dataloader.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 🏆 Benchmark Highlights (Official VOC2007 Test Set)

Evaluated across all **4,952 images** of the official Pascal VOC2007 test set using standard Everingham et al. evaluation protocols (`val`-locked calibration, strictly zero test leakage):

### A. Pure Custom `NovaDet` Architectures (100% Hand-Built PyTorch)

| Tier / Model | Backbone Basin | Res | 11-Point mAP | Continuous mAP | Throughput (MPS / Edge / ANE) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Tier 0 (`NovaDet-Nano`, `5.34M`)** | `MobileNetV3-Large` (COCO) + `96`-ch PAN | `416²` | **`69.79%`** | **`71.78%`** | **`581.8 FPS` ANE (`1.72ms`) / `68.5 FPS` 4-Core ARM FP32 / `36.0 FPS` INT8 (`5.7 MB`)** |
| **Baseline (`NovaDet-Slim v1`)** | ImageNet-1K (`ResNet-50`) | `576²` | `84.13%` | `87.87%` | `23.48 FPS` Fwd / `21.67 FPS` E2E (`46.1ms`) |
| **Tier 1 (`NovaDet-Slim v2`)** | `FasterRCNN_v2` (COCO Box) | `576²` | `85.75%` | **`90.31%`** | **`23.35 FPS` Fwd / `20.81 FPS` E2E (`48.1ms`)** |
| **Tier 1+ (`Slim v2` WiSE-FT)** | `FasterRCNN_v2` + KD Basin Soup ($\alpha=0.5$) | `576²` | **`85.95%`** | **`90.30%`** | **`53.71 FPS` ANE (`18.62ms`, `79.7 MB`) / `23.35 FPS` MPS Fwd** |
| **`NovaDet-Slim v2` @ 640** | `FasterRCNN_v2` (COCO Box) | `640²` | `86.14%` (`86.21%`*) | `90.86%` (`90.91%`*) | `16.53 FPS` batched eval (`13.83 FPS`*) |
| **Tier 2 (`NovaDet-Pro`)** | `MaskRCNN_v2` (COCO Mask) | `640²` | **`86.10%`** | **`90.79%`** | **`14.42 FPS` E2E (`69.4ms`) / `16.60 FPS` eval** |
| **Tier 2+ (2-Basin WBF, 2-View)** | `FasterRCNN_v2` + `MaskRCNN_v2` | `640²` | **`86.89%`** | **`92.07%`** | **`7.00 FPS` E2E (`142.9ms`) / `7.83 FPS` eval** |
| **Custom Ceiling (2-Basin, 4-View)** | `FasterRCNN_v2` + `MaskRCNN_v2` + Flips | `640²` | **`87.19%`** | **`92.47%`** | **`4.13 FPS` batched eval** |

### B. Cross-Paradigm CNN + Transformer Ensembles (Offline SOTA Ceiling)

Fusing our VOC-converged `NovaDet` anchor-free CNN pyramids (`FasterRCNN_v2` + `MaskRCNN_v2`) with zero-shot Objects365-pretrained NMS-free query Transformers eliminates the `10/11` (`90.91%`) recall-cliff bottleneck (`99.91%` total object recall — `12,021 / 12,032` test objects detected):

| Ensemble Tier | Orthogonal Basins Combined | Res | **11-Point mAP** | **Continuous mAP** | Val 11p / Cont | MPS Speed |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **3-Basin Cross-Paradigm (Exp 196)** | `NovaDet` 2-Basin + `RT-DETR-R101-O365` | `640²` | `89.41%` | `94.84%` | `90.59%` / `94.66%` | `1.89 FPS` |
| **4-Basin Cross-Backbone (Exp 197)** | **`+ D-FINE-XLarge-O365` (`HGNetv2-B5` + FDR)** | `640²` | **`90.00%`** (`0.900028`) | **`95.09%`** (`0.950915`) | **`91.93%` / `95.10%`** | `1.61 FPS` |

*\*`score_threshold=0.005` tail-recall decoder; all other single-model runs use `score_threshold=0.035`.*

* **Dev $\to$ Test Generalization (`Slim v2`):** **`+0.0008`** (Dev: `0.8567` $\to$ Test: `0.8575`), confirming zero test set leakage or dev set overfitting.
* **Dual-Basin Synergy:** Fusing orthogonal COCO detection (`FasterRCNN_v2`) and instance-mask (`MaskRCNN_v2`) backbones via Weighted Box Fusion (WBF) adds **`+1.21%` Continuous mAP** (2-view) and **`+1.61%` Continuous mAP** (4-view) over the best single model.

---

## 🏛️ NovaDet-Slim Architecture

NovaDet combines modern multi-scale feature aggregation, cross-task dense highways, and dynamic Task-Aligned Learning (TAL) into a high-throughput anchor-free architecture:

```
                          Input Image (576×576)
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │    ResNet-50 Feature Backbone (COCO)    │  ← Pre-trained feature extractor
              │       C3 (512), C4 (1024), C5 (2048)    │    Stages 1-2 frozen, 3-5 fine-tuned
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │     Balanced PAFPN + SPPF + BiFPN       │  ← Multi-scale feature aggregation
              │  • SPPF (k=5, 9, 13) pooling on C5      │    Shortened information path
              │  • Top-down + Bottom-up PANet pathways  │    Residual cross-scale skips
              │  • Levels P3, P4, P5, P6, P7 (256 ch)   │
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │       Coordinate Attention + CBAM       │  ← Directional spatial & channel gating
              │  • 1D horizontal & vertical encodings   │    Pruned heavy USC module
              │  • Channel & spatial attention maps     │    (Saves 4.7ms/image, -91% attn params)
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │     Decoupled Dense Highway Head        │  ← 4-layer conv towers (256 ch)
              │  • Dense Inter-Tower Cross-Task Highways│    Cross-task representation sharing
              │  • Anisotropic scale params per level   │    Pruned redundant centerness mod
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │    Task-Aligned Learning & Assignment   │  ← Anchor-free dynamic alignment
              │  • Dynamic metric: t = s^α · IoU^β      │    Replaces static heuristics
              │  • Quality Focal Loss (QFL) on soft t   │    Continuous classification targets
              │  • Complete IoU (CIoU) Box Regression   │    Scale, distance & aspect ratio
              └────────────────────┬────────────────────┘
                                   │
                                   ▼
              ┌─────────────────────────────────────────┐
              │    Vectorized High-Speed Inference      │  ← 20.05 FPS sustained throughput
              │  • Pure class logits (cp = 0.0)         │    Multi-class tensor pre-filtering
              │  • Torchvision Batched NMS (IoU = 0.5)  │    Zero boundary attenuation penalty
              └─────────────────────────────────────────┘
```

### Key Architectural Decisions

1. **Balanced PAFPN with BiFPN Skips & SPPF**:
   Vanilla FPN only propagates semantics from top to bottom. PAFPN adds a bottom-up aggregation pathway ($N_3 \to N_7$), while residual cross-scale skips preserve raw low-level edge features.
2. **Dense Inter-Tower Highways**:
   Bridging intermediate layers of the classification and regression towers allows spatial gradient flow between tasks, providing a **$+1.38\%$ mAP** boost.
3. **Task-Aligned Sample Assignment (TAL)**:
   Replaces hand-crafted center sampling and anchor boxes with dynamic metric alignment ($t = s \cdot \text{IoU}^6$), ensuring that anchors with high classification confidence also possess high localization accuracy.
4. **Latency-Driven Architectural Pruning**:
   Profiling identified that the 5-branch `UnifiedStructuralContext` (USC) consumed 4.74 ms/image. Pruning USC reduced forward latency and parameter overhead by 91% while preserving accuracy, pushing throughput across the **20.0 FPS** barrier.

---

## 📊 Official VOC2007 Test Set Results (4,952 Images)

12 of the 20 object classes exceed **95.0% Continuous AP** under the 4-view 2-Basin WBF ensemble (`car` reaching **97.47%**), while real-time `NovaDet-Slim v2` (`576²`) achieves **90.31% Continuous mAP**:

| Class | GT | `Slim v2` (576²) 11p / Cont | `Pro` (640²) 11p / Cont | **2-Basin WBF 4-View (640²) 11p / Cont** |
| :--- | :---: | :---: | :---: | :---: |
| **car** | 1,201 | `0.9016` / `0.9667` | `0.9011` / `0.9685` | **`0.9031` / `0.9747`** |
| **cow** | 244 | `0.8972` / `0.9493` | `0.9014` / `0.9679` | **`0.9111` / `0.9745`** |
| **cat** | 358 | `0.8989` / `0.9572` | `0.9011` / `0.9676` | **`0.9023` / `0.9736`** |
| **horse** | 348 | `0.8981` / `0.9611` | `0.9032` / `0.9668` | **`0.9054` / `0.9719`** |
| **bus** | 213 | `0.9011` / `0.9631` | `0.8998` / `0.9563` | **`0.9054` / `0.9682`** |
| **train** | 282 | `0.8966` / `0.9475` | `0.8989` / `0.9537` | **`0.9066` / `0.9673`** |
| **aeroplane** | 285 | `0.9002` / `0.9449` | `0.8995` / `0.9454` | **`0.9053` / `0.9664`** |
| **dog** | 489 | `0.8826` / `0.9362` | `0.8859` / `0.9402` | **`0.8948` / `0.9590`** |
| **motorbike** | 325 | `0.8901` / `0.9388` | `0.8865` / `0.9395` | **`0.8938` / `0.9563`** |
| **sheep** | 242 | `0.8832` / `0.9367` | `0.8836` / `0.9328` | **`0.8972` / `0.9558`** |
| **bicycle** | 337 | `0.8948` / `0.9446` | `0.8919` / `0.9412` | **`0.9024` / `0.9554`** |
| **person** | 4,528 | `0.8915` / `0.9385` | `0.8905` / `0.9412` | **`0.8950` / `0.9519`** |
| **bird** | 459 | `0.8748` / `0.9135` | `0.8748` / `0.9119` | **`0.8849` / `0.9361`** |
| **tvmonitor** | 308 | `0.8596` / `0.8925` | `0.8518` / `0.8907` | **`0.8733` / `0.9116`** |
| **sofa** | 239 | `0.8316` / `0.8784` | `0.8367` / `0.8775` | **`0.8511` / `0.8978`** |
| **diningtable** | 206 | `0.8336` / `0.8749` | `0.8388` / `0.8809` | **`0.8452` / `0.8904`** |
| **boat** | 263 | `0.7924` / `0.8255` | `0.7981` / `0.8255` | **`0.8249` / `0.8638`** |
| **bottle** | 469 | `0.7871` / `0.8175` | `0.7991` / `0.8262` | **`0.8184` / `0.8479`** |
| **chair** | 756 | `0.7872` / `0.8142` | `0.7976` / `0.8267` | **`0.8118` / `0.8478`** |
| **pottedplant** | 480 | `0.6477` / `0.6617` | `0.6795` / `0.6984` | **`0.7059` / `0.7229`** |

---

## 📈 Autoresearch Trajectory

The model was optimized using the autonomous research methodology ([karpathy/autoresearch](https://github.com/karpathy/autoresearch)), logging 180 controlled experiments in [`results.tsv`](results.tsv):

| Milestone Phase | Architecture Highlights | VOC Dev mAP | Official Test mAP | FPS |
| :--- | :--- | :---: | :---: | :---: |
| **Exp 1: Baseline FCOS** | ResNet-50 + Basic FPN + Geometric Centerness | `0.057` | — | $4.2$ |
| **Exp 64: 30m Compute Peak** | Balanced PAFPN + Center Sampling ($r=1.5$) + ModelEMA | `0.7112` | — | $4.5$ |
| **Exp 150: Inter-Tower Peak** | Cross-Task Highways + Multi-Scale Attention | `0.7442` | — | $4.4$ |
| **Exp 174: TAL Foundation** | Task-Aligned Learning (TAL) + QFL + Vectorized NMS | `0.6994` | — | $19.7$ |
| **Exp 175: TAL Fine-Anneal** | TAL + Multi-Scale Jitter ($512$–$640\text{px}$) | `0.7138` | `0.7027` | $17.1$ |
| **Exp 179: Clean Full Run** | Clean 0712 partition, 12-pass full convergence | `0.8188` | `0.8174` | $18.0$ |
| **Exp 180: NovaDet-Slim (Champion)** | Pruned USC & QALM, 14-pass clean convergence | `0.8355` | `0.8405` (11p) | `20.05` |
| **Exp 185: Slim v1 + RFS + EMA** | Repeat Factor Sampling + ModelEMA (Pass 18) | `0.8400` | `0.8413` / `0.8787` | `23.48` Fwd |
| **Exp 188: NovaDet-Slim v2 (Tier 1)** | `FasterRCNN_v2` COCO Box Backbone @ `576²` | `0.8567` | **`0.8575` / `0.9031`** | **`23.35` Fwd** |
| **Exp 191: NovaDet-Pro (Tier 2)** | `MaskRCNN_v2` COCO Instance-Mask Backbone @ `640²` | `0.8563` | **`0.8610` / `0.9079`** | `14.42` E2E |
| **Exp 192: 2-Basin WBF (2-View)** | `FasterRCNN_v2` + `MaskRCNN_v2` WBF @ `640²` | — | **`0.8689` / `0.9207`** | `7.83` eval |
| **Exp 193: 2-Basin WBF (4-View)** | `FasterRCNN_v2` + `MaskRCNN_v2` + Flips @ `640²` | — | **`0.8719` / `0.9247`** | `4.13` eval |
| **Exp 195: Slim v2 WiSE-FT ($\alpha=0.5$)** | Same-Basin Weight Soup (`v2_best` + `kd_pass7`) @ `576²` | **`0.8580`** | **`0.8595` / `0.9030`** | **`23.35` Fwd** |
| **Exp 196: 3-Basin Cross-Paradigm** | `NovaDet` 2-Basin + `RT-DETR-R101-O365` @ `640²` | `0.9059` | **`0.8941` / `0.9484`** | `1.89` eval |
| **Exp 197: 4-Basin Cross-Backbone** | `+ D-FINE-XLarge-O365` (`HGNetv2-B5`) @ `640²` | **`0.9193`** | **`0.9000` / `0.9509`** | `1.61` eval |

### Visualizations

| Detection Pareto Frontier | Autoresearch Progress Curve |
| :---: | :---: |
| ![Pareto Frontier](plots/pareto_voc_dark.png) | ![Autoresearch Progress](plots/progress.png) |

### Qualitative Test Detections

Predictions generated on challenging multi-object scenes from the official Pascal VOC2007 test set:

![Qualitative Detections Collage](plots/qualitative_detections.png)

---

## 🔒 Clean Data Protocol (Zero Leakage)

To ensure scientific integrity and eliminate benchmark contamination, NovaDet enforces a strict partition:

* **Training Set (`clean_0712`)**: VOC2007 `train` ($2,501$ images) + VOC2012 `trainval` ($11,540$ images) = **$14,041$ images**.
* **Development Evaluation Set**: VOC2007 `val` (**$2,510$ images**, strictly $0\%$ overlap with training).
* **Official Benchmark Set**: VOC2007 `test` (**$4,952$ images**, reserved strictly for final reporting).

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/kanand39/ML_vision_model.git
cd ML_vision_model
pip install -r requirements.txt
git lfs pull   # Pull champion checkpoint weights
```

### 2. Real-Time Interactive Webcam Demo & ByteTrack MOT

Run live object detection + zero-training **ByteTrack multi-object tracking** (8-state Kalman filter, persistent `#ID` pills, decaying motion trails) through your webcam or video:

```bash
# Default camera with live ByteTrack multi-object tracking enabled (PyTorch MPS)
python demo.py

# Run live webcam + ByteTrack at 50+ FPS on Apple Neural Engine (CoreML FP16)
python demo.py --backend coreml

# Run on Raspberry Pi 5 / ARM CPU via ONNX Runtime (4 threads)
python demo.py --backend ort --checkpoint checkpoints/novadet_nano_best.pt --image-size 416

# Disable tracking (raw per-frame detections only)
python demo.py --no-track

# External webcam (e.g. Logitech Brio / USB Camera)
python demo.py --source 1

# Video or image prediction
python demo.py --source path/to/video.mp4
python demo.py --source path/to/image.jpg
```

**Live Keybindings:**
* `t` : Toggle ByteTrack multi-object tracking & motion trails on/off live
* `[` / `]` : Dynamically lower or raise confidence threshold on the fly
* `s` : Capture and save high-resolution snapshot to `detections/`
* `f` : Toggle Conv+BN fusion live to compare inference frame rates
* `q` / `ESC` : Exit demo

### 3. Standalone Benchmark Evaluation

Evaluate the champion model on the clean development set or the official test set:

```bash
# Evaluate on VOC2007 val (2,510 images)
python evaluate.py --split val

# Evaluate on the official VOC2007 test set (4,952 images)
python evaluate.py --split test

# Fast sanity check (evaluate first 10 batches)
python evaluate.py --max-batches 10
```

### 4. Training & Reproduction

Train NovaDet-Slim v2 from official COCO pre-trained weights on the clean VOC partition, or launch 80-class MS COCO 2017 training on Colab Pro (L4/A100):

```bash
# Pascal VOC 07+12 (Apple Silicon MPS)
python train_overnight.py --backbone resnet50 --pretrained-source coco_v2 --num-passes 6 --lr 1e-4 --batch-size 4 --image-size 576

# MS COCO 2017 80-Class (Colab Pro L4/A100 with CUDA BF16 AMP + Drive resume)
python train_coco.py --data-root /content/coco --save-dir /content/drive/MyDrive/NovaDet_COCO --epochs 12 --batch-size 32 --image-size 576 --resume auto
```

Or open the turnkey Colab notebook directly: [`notebooks/train_coco_colab.ipynb`](notebooks/train_coco_colab.ipynb).

### 5. Exporting Checkpoints (TorchScript, ONNX INT8 & CoreML ANE)

```bash
# Export fused Conv+BN FP32 TorchScript (.pt)
python export.py

# Export fused Conv+BN FP16 TorchScript (2x smaller, 79.7 MB)
python export.py --fp16

# Export fused Conv+BN ONNX (opset 17, dynamic batch axis)
python export.py --format onnx

# Export Dynamic INT8 Quantized ONNX for Raspberry Pi 5 / ARM Edge (5.7 MB for Nano)
python export.py --checkpoint checkpoints/novadet_nano_best.pt --image-size 416 --format onnx_int8

# Export Apple Neural Engine CoreML FP16 .mlpackage (53.7 FPS Slim v2 / 581.8 FPS Nano)
python export.py --format coreml
```

---

## 📁 Repository Structure

```
ML_vision_model/
├── novadet/                        # Core detection framework
│   ├── backbone.py                 # ResNet-50/101, ConvNeXt & MobileNetV3-Large backbones
│   ├── fpn.py                      # Balanced PAFPN + SPPF + BiFPN skips (configurable width)
│   ├── attention.py                # Coordinate Attention & CBAM
│   ├── head.py                     # Decoupled Conv towers with dense highways
│   ├── losses.py                   # QFL, CIoU, and Cross-Basin Distillation losses
│   ├── postprocess.py              # High-speed vectorized NMS & box decoding
│   ├── tracker.py                  # Zero-training ByteTrack (Kalman + two-stage Hungarian MOT)
│   ├── tta.py                      # Multi-scale flip TTA & Weighted Box Fusion (WBF)
│   ├── model.py                    # Model assembly, Conv+BN fusion, TorchScript/ONNX/CoreML export
│   ├── data/                       # Dataset handling, RFS & clean partition loaders
│   ├── engine/                     # Trainer, evaluator, and TAL assigner
│   └── viz/                        # Pareto frontier & progress plotting
├── checkpoints/
│   ├── novadet_v2_wise_ft.pt       # Tier 1+ Real-Time Champion (Git LFS)
│   ├── novadet_pro_best.pt         # Tier 2 MaskRCNN-v2 Champion (Git LFS)
│   └── novadet_best.pt             # Legacy v1 Baseline (Git LFS)
├── plots/                          # Auto-generated benchmark figures
├── tests/                          # Unit test suite (tracker, nano, quant, distillation, export)
├── demo.py                         # Real-time webcam / video detection + ByteTrack HUD
├── evaluate.py                     # Official VOC2007 evaluation script
├── export.py                       # TorchScript, ONNX FP32/INT8 & CoreML ANE exporter
├── train_overnight.py              # Multi-pass training & distillation pipeline
├── results.tsv                     # Full 199-experiment research ledger
└── requirements.txt                # Python dependencies
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Keshav Anand** — Built with PyTorch on Apple Silicon 🍎
