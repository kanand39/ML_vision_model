# NovaDet 🔍⚡

> **A novel anchor-free object detection architecture built from scratch in PyTorch, designed to compete with and potentially surpass YOLO-class detectors.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 🏗️ Architecture

NovaDet is a hybrid anchor-free detector combining the best ideas from FCOS, DETR, and modern attention-based designs:

```
Input Image (512×512)
       │
       ▼
┌──────────────────┐
│  ResNet-50        │  ← Pretrained ImageNet backbone
│  Backbone         │    Multi-scale features (C3, C4, C5)
└──────────────────┘
       │
       ▼
┌──────────────────┐
│  Feature Pyramid  │  ← FPN producing P3–P7
│  Network (FPN)    │    Top-down + lateral connections
└──────────────────┘
       │
       ▼
┌──────────────────┐
│  CBAM Attention   │  ← Channel + Spatial attention
│  (per FPN level)  │    Enhances feature discrimination
└──────────────────┘
       │
       ▼
┌──────────────────┐
│  FCOS Detection   │  ← Anchor-free detection head
│  Head             │    Classification + Box Regression + Centerness
└──────────────────┘
       │
       ▼
┌──────────────────┐
│  Post-Processing  │  ← NMS with centerness-weighted scores
└──────────────────┘
```

### Key Innovations

| Feature | Description |
|:---|:---|
| **Anchor-Free** | No hand-designed anchor boxes — learns to predict directly from feature maps |
| **Multi-Scale Attention** | CBAM attention at each FPN level focuses on discriminative regions |
| **Centerness Scoring** | Suppresses low-quality detections at object boundaries |
| **Anchor-Free** | No hand-designed anchor boxes — predicts directly from feature map grid points |
| **Multi-Scale CBAM Attention** | Channel + Spatial attention at each FPN level focuses on discriminative object features |
| **FCOS Center Sampling** | Restricts foreground positives to $1.5\times\text{stride}$ from GT centroids, eliminating boundary noise |
| **Geometric Mean Scoring** | $\text{score} = \sqrt{s_{\text{cls}} \times s_{\text{ctr}}}$ per official FCOS, preserving true positive confidences |
| **Complete IoU (CIoU) Loss** | Accounts for overlap area, central point distance, and aspect ratio consistency |
| **ModelEMA** | Exponential Moving Average ($\beta=0.995$) eliminates SGD minibatch noise for peak evaluation precision |
| **Mosaic 4-Image Augmentation** | YOLO-style 4-image stitching for scale invariance and small object detection |

---

## 📈 Autoresearch Progress (Karpathy Methodology)

NovaDet utilizes an autonomous experimentation loop modeled directly after [karpathy/autoresearch](https://github.com/karpathy/autoresearch). Each experiment runs with a fixed training budget, evaluates validation mAP@0.5, automatically decides `KEEP` vs. `DISCARD`, logs to `results.tsv`, and generates the real-time progress plot below:

![NovaDet Autoresearch Progress](plots/progress.png)

### Benchmark Trajectory

| Exp # | Commit | mAP@0.5 | Status | Key Modification / Hypothesis |
|:---:|:---:|:---:|:---:|:---|
| 0 | `7025176` | 0.0566 | `KEEP` | Initial pipeline verification |
| 1 | `2b9f67c` | 0.2014 | `KEEP` | COCO pre-trained initialization + CIoU loss |
| 2 | `cb42d5d` | 0.2358 | `KEEP` | Deformable convolutions (DCNv2) in detection head |
| 3 | `e690b9e` | 0.3915 | `KEEP` | Mosaic 4-image data augmentation ($p=0.4$) |
| 4 | `bf49772` | 0.3664 | `DISCARD` | Focal Loss tuning ($\alpha=0.30, \gamma=1.8$) — regressed, discarded |
| 5 | `bf49772` | 0.4617 | `KEEP` | Fine-tuning LR $8\times 10^{-5}$ + Calibrated ScoreThresh $0.05$ |
| 6 | `31f00d0` | 0.5223 | `KEEP` | Batch Size 8 + LR $6\times 10^{-5}$ (crossed 50% milestone) |
| 7 | `b5b78e9` | 0.5759 | `KEEP` | ModelEMA parameter smoothing ($\text{decay}=0.995$) |
| 8 | `849b74f` | 0.5859 | `KEEP` | Unfreeze all ResNet-50 backbone stages (`freeze_stages=0`) |
| 9 | `d211455` | 0.5950 | `KEEP` | CIoU weight 2.5 + Centerness weight 1.2 |
| 10 | `26145ff` | 0.6048 | `KEEP` | Cosine LR $1.8\times 10^{-5}$ + Mosaic $p=0.6$ (crossed 60% milestone) |
| 11 | `6989086` | 0.6057 | `KEEP` | FCOS Center Sampling ($r=1.5\times\text{stride}$) |
| 12 | `0bba10b` | 0.6088 | `KEEP` | Deep Annealing LR $1.2\times 10^{-5}$ + ModelEMA |
| 13 | `f23d41f` | 0.6219 | `KEEP` | Higher Resolution ($576\times 576$) — boost on small objects |
| 14 | `be0743d` | 0.6192 | `DISCARD` | Native Res $640\times 640$ (budget constraint) — discarded |
| 15 | `5b8b278` | 0.6259 | `KEEP` | Geometric Mean Scoring $\sqrt{s_{\text{cls}} \times s_{\text{ctr}}}$ |
| 16 | `f2444a2` | 0.6293 | `KEEP` | Calibrated ScoreThresh 0.08 + LR $5\times 10^{-6}$ |
| 17 | `2aa27b9` | 0.6340 | `KEEP` | Deep Convergence Run (15 min) + Res 576 + Center Sampling |
| 18 | `9e752e6` | 0.6306 | `DISCARD` | Bilinear FPN Upsampling (grid noise on small objects) |
| 19 | `02d99c2` | 0.6304 | `DISCARD` | Adaptive Relative Box Clamping (starved slender objects) |
| 20 | `f79a6fb` | 0.6310 | `DISCARD` | Centerness Loss Weight $\lambda_{\text{ctr}} = 0.5$ (bottle +2.1%, plant +2.4%) |
| 21 | `b592543` | 0.6325 | `DISCARD` | Aspect-Preserving Mosaic (plant +5.1%, bottle +2.6%) |
| 22 | `a6fb204` | 0.6321 | `DISCARD` | Aspect-Preserving Mosaic + Balanced Loss ($\lambda_{\text{ctr}}=0.8$) |
| 23 | `0fc2ede` | 0.6368 | `KEEP` | Cosine Warmup Restart ($lr=2.0\times 10^{-5}$) — broke through plateau |
| 24 | `70cebc9` | 0.6415 | `KEEP` | Deep Anneal in New Basin ($lr=8.0\times 10^{-6}$) — broke 0.64 milestone |
| 25 | `fd71152` | **0.6450** | `KEEP` | Fine Polyak Anneal ($lr=4.0\times 10^{-6}$, $\text{EMA}=0.997$) — broke 0.645 peak |
| 26 | `077366e` | 0.6448 | `DISCARD` | Ultra-Fine Polish Anneal ($lr=2.0\times 10^{-6}$, $\text{EMA}=0.998$) |
| 27 | `2f877f6` | 0.6406 | `DISCARD` | Enhanced Aspect-Preserving Mosaic ($p=0.7$) |
| 28 | `8c015f6` | **0.6509** | `KEEP` 🎯 | **Deep Convergence Target Run (30 min)** + Aspect-Preserving Mosaic + Res 576 |

### Per-Category Performance Highlights
* **Car**: `82.6% AP`
* **Train**: `82.6% AP` (Record)
* **Person**: `81.2% AP`
* **Dog**: `81.0% AP` (Record)
* **Bicycle**: `77.3% AP` (Record)
* **Horse**: `76.8% AP` (Record)
* **Motorbike**: `73.8% AP`
* **Bird**: `73.5% AP` (Record)
* **Aeroplane**: `73.4% AP` (Record)
* **Bus**: `71.0% AP`
* **Cat**: `71.8% AP`
* **TV Monitor**: `67.6% AP` (Record)
* **Boat**: `66.2% AP` (Record, +4.5% jump)
* **Sofa**: `59.7% AP`
* **Chair**: `51.9% AP`
* **Dining Table**: `48.7% AP` (Record)
* **Sheep**: `43.7% AP`
* **Cow**: `42.7% AP` (Record, +4.8% jump)
* **Potted Plant**: `38.3% AP`
* **Bottle**: `38.2% AP`

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/kanand39/ML_vision_model.git
cd ML_vision_model
pip install -r requirements.txt
```

### Run Autoresearch Experiment (5-minute budget)

```bash
python autoresearch.py --time-limit 300 --mosaic --ema --desc "my experiment"
```

### Run Continuous Autoresearch Loop

```bash
python run_autoresearch_loop.py
```

### Export Model (.pt)

```bash
python export.py
```

---

## 📁 Project Structure

```
ML_vision_model/
├── novadet/                    # Core model package
│   ├── backbone.py             # ResNet-50 feature extractor
│   ├── fpn.py                  # Feature Pyramid Network
│   ├── attention.py            # CBAM attention modules
│   ├── head.py                 # FCOS detection head
│   ├── losses.py               # Focal + GIoU losses
│   ├── postprocess.py          # NMS + box decoding
│   ├── model.py                # Full model assembly
│   ├── data/                   # Data pipeline
│   │   ├── voc_dataset.py      # Pascal VOC dataset
│   │   ├── transforms.py       # Detection augmentations
│   │   └── dataloader.py       # DataLoader factory
│   ├── engine/                 # Training engine
│   │   ├── trainer.py          # Time-limited trainer
│   │   ├── evaluator.py        # VOC mAP evaluator
│   │   └── benchmark.py        # Benchmark tracker
│   └── viz/                    # Visualization
│       ├── plots.py            # Auto-updating plots
│       └── detection_viz.py    # Detection visualization
├── tests/                      # Unit tests (38 tests)
│   ├── test_backbone.py
│   ├── test_fpn.py
│   ├── test_head.py
│   ├── test_losses.py
│   ├── test_model.py
│   ├── test_data.py
│   └── test_postprocess.py
├── docs/                       # Documentation
│   ├── ARCHITECTURE.md         # Detailed architecture docs
│   ├── TRAINING_LOG.md         # Auto-updated training log
│   └── plots/                  # Generated benchmark plots
├── train.py                    # Single training run
├── run_continuous.py           # Continuous training loop
├── evaluate.py                 # Standalone evaluation
├── export.py                   # Model export (.pt)
├── config.py                   # Central configuration
└── requirements.txt            # Dependencies
```

---

## 🧪 Testing

```bash
python -m pytest tests/ -v
```

All 38 unit tests cover:
- Backbone output shapes & layer freezing
- FPN multi-scale feature production
- Detection head predictions
- Loss function properties (focal, GIoU)
- End-to-end model forward pass
- Data transforms & collation
- Post-processing (NMS, box decoding)

---

## 📈 Benchmark Methodology

Each training run:
1. **Trains** for a configurable time limit (default: 5 min)
2. **Evaluates** mAP@0.5 on Pascal VOC 2012 validation set
3. **Measures** inference speed (FPS)
4. **Updates** benchmark plots automatically
5. **Saves** best model checkpoint

Tracked metrics:
- **mAP@0.5** — primary accuracy metric
- **Training Loss** — convergence indicator
- **FPS** — inference speed
- **Model Size** — deployment footprint

---

## 🔧 Configuration

All hyperparameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|:---|:---|:---|
| `image_size` | 512 | Input resolution |
| `batch_size` | 4 | Training batch size |
| `learning_rate` | 1e-4 | AdamW learning rate |
| `focal_alpha` | 0.25 | Focal loss alpha |
| `focal_gamma` | 2.0 | Focal loss gamma |
| `fpn_channels` | 256 | FPN output channels |
| `time_limit` | 300s | Training time per run |

---

## 🎯 Dataset

**Pascal VOC 2012** — 20 object classes, ~17k images

Classes: aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor

Dataset is auto-downloaded on first training run.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Keshav Anand** — Built with PyTorch on Apple Silicon 🍎

---

## 💾 Checkpoints

- **Storage:** Checkpoints in `checkpoints/*.pt` are tracked with Git LFS because they exceed GitHub's 100 MB limit.
- **If you pulled before the migration:** re-clone or reset your local branch to pick up LFS pointers:

```bash
git fetch origin
git reset --hard origin/develop
```

- **After cloning or resetting:** install LFS and pull the real files:

```bash
git lfs install
git lfs pull
```

- **Notes:** Checkpoints can be large (example: `novadet_best.pt` ≈ 414 MB). Consider hosting frequent/older checkpoints in GitHub Releases, S3, or other artifact storage to avoid consuming LFS quota.
