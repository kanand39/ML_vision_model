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
| **Modern Losses** | Focal Loss (class imbalance) + GIoU Loss (better box regression gradients) |
| **Learnable Scales** | Per-FPN-level scale parameters for box regression |

---

## 📊 Training Progress

Training runs are tracked iteratively with auto-updating benchmarks.

### Model Accuracy Over Runs
![mAP over runs](docs/plots/map_over_runs.png)

### Training Dashboard
![Dashboard](docs/plots/dashboard.png)

### Loss Curves
![Loss over runs](docs/plots/loss_over_runs.png)

### Inference Speed
![FPS over runs](docs/plots/fps_over_runs.png)

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/ML_vision_model.git
cd ML_vision_model
pip install -r requirements.txt
```

### Train (5-minute run)

```bash
python train.py --time-limit 300
```

### Train (30-minute deep run)

```bash
python train.py --time-limit 1800 --resume
```

### Continuous Training

```bash
python run_continuous.py --runs 10 --time-limit 300
```

### Evaluate

```bash
python evaluate.py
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
