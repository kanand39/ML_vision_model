# NovaDet Architecture — Deep Dive

## Overview

NovaDet is an anchor-free, single-stage object detector built from scratch in PyTorch. It combines four key components into a unified end-to-end architecture.

## Component Details

### 1. Backbone: ResNet-50

**Why ResNet-50?**
- Proven feature extraction capability with ImageNet pretraining
- Residual connections enable deep feature learning without gradient degradation
- Multi-scale feature maps at strides 8, 16, 32 provide rich spatial and semantic information

**Transfer Learning Strategy:**
- Stem (conv1 + bn1) is always frozen — these learn low-level features (edges, textures) that generalize perfectly
- Layer1 is frozen by default — mid-level features (shapes, patterns) are also highly transferable
- Layers 2-4 are trainable — high-level semantic features are fine-tuned for detection
- All BatchNorm layers are frozen to prevent statistics drift with small batch sizes

| Layer | Output | Stride | Channels | Trainable |
|:------|:-------|:-------|:---------|:----------|
| Stem  | C1     | 4      | 64       | ❌ Frozen |
| Layer1| C2     | 4      | 256      | ❌ Frozen |
| Layer2| C3     | 8      | 512      | ✅ Fine-tuned |
| Layer3| C4     | 16     | 1024     | ✅ Fine-tuned |
| Layer4| C5     | 32     | 2048     | ✅ Fine-tuned |

### 2. Feature Pyramid Network (FPN)

**Purpose:** Create a multi-scale feature hierarchy where every level has both strong semantics AND high spatial resolution.

**Architecture:**
- **Lateral connections:** 1×1 convolutions reduce backbone channels to 256
- **Top-down pathway:** Upsampled higher-level features are added to lower-level features
- **Output convolutions:** 3×3 convolutions reduce aliasing from upsampling
- **Extra levels:** P6 and P7 are generated via strided convolution from C5/P6

**Why 5 Levels (P3-P7)?**
- P3 (stride 8): Detects small objects (< 64px)
- P4 (stride 16): Detects medium objects (64-128px)
- P5 (stride 32): Detects large objects (128-256px)
- P6 (stride 64): Detects very large objects (256-512px)
- P7 (stride 128): Catches the largest objects (> 512px)

### 3. CBAM Attention

**Convolutional Block Attention Module** applied at each FPN level:

1. **Channel Attention:**
   - Global average + max pooling → shared MLP → sigmoid
   - Learns WHAT features to emphasize
   
2. **Spatial Attention:**
   - Channel-wise avg + max pooling → 7×7 conv → sigmoid
   - Learns WHERE to focus in the feature map

**Impact:** Especially beneficial for:
- Small objects (attention focuses on relevant regions)
- Cluttered scenes (suppresses background noise)
- Similar-looking objects (enhances discriminative features)

### 4. FCOS Detection Head

**Anchor-Free Design Philosophy:**
Instead of predicting offsets from predefined anchor boxes, FCOS predicts:
- **Classification:** What class is at this pixel? (Focal Loss)
- **Box Regression:** How far are the box edges from this pixel? (l, t, r, b distances → GIoU Loss)
- **Centerness:** How close is this pixel to the object center? (BCE Loss)

**Shared Conv Tower:**
- 4 × (3×3 Conv → GroupNorm → ReLU) for classification branch
- 4 × (3×3 Conv → GroupNorm → ReLU) for regression branch (separate for better gradient flow)

**Centerness Branch:**
The centerness score is defined as:
```
centerness = sqrt(min(l,r)/max(l,r) × min(t,b)/max(t,b))
```
This naturally down-weights predictions at object edges where box quality is poor.

## Comparison with YOLO

| Aspect | YOLO (v8/v11) | NovaDet |
|:-------|:-------------|:--------|
| **Anchors** | Anchor-free (implicit) | Anchor-free (explicit FCOS) |
| **Attention** | Limited (C2f block) | Full CBAM at every FPN level |
| **Backbone** | Custom CSPDarknet | Pretrained ResNet-50 |
| **Box Loss** | CIoU | GIoU |
| **Cls Loss** | BCE | Focal Loss |
| **NMS** | Standard | Centerness-weighted |
| **Detection** | Grid-based assignment | Point-based assignment |

## Loss Functions

### Focal Loss (Classification)
```
FL(p_t) = -α_t × (1 - p_t)^γ × log(p_t)
```
- **α = 0.25:** Down-weights easy negatives
- **γ = 2.0:** Focuses training on hard examples
- Handles massive foreground/background imbalance in dense detection

### GIoU Loss (Box Regression)
```
GIoU = IoU - |C \ (A ∪ B)| / |C|
Loss = 1 - GIoU
```
- Provides gradient even for non-overlapping boxes (unlike IoU)
- Scale-invariant (unlike L1/L2 losses)
- Range: [0, 2] (0 = perfect, 2 = worst)

## Training Strategy

1. **AdamW Optimizer:** Better weight decay handling than SGD
2. **Cosine Annealing LR:** Smooth learning rate decay
3. **Gradient Clipping:** Prevents exploding gradients (max_norm=10)
4. **Warmup:** 1 epoch of linear warmup for stable early training
5. **Frozen BN:** Prevents batch statistics drift with small batches

---

## Benchmark & Pareto Tiers (Official VOC2007 Test Set)

Unified MPS hardware latency benchmark (batch=1, $576\times 576$, 25 warmup + 100 timed iterations):

| Configuration | Parameters | Forward Latency | Sustained FPS | Official Test 11p mAP | Continuous Area mAP | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NovaDet-Slim (Fused, Exp 185 Champion)** | **41.51M** | **43.07 ms** | **23.22 FPS** | **0.8413** | **0.8787** | **Pareto SOTA Leader** |
| NovaDet-Slim (Baseline, Exp 180) | 41.51M | 43.07 ms | 23.22 FPS | 0.8405 | 0.8781 | Prior Baseline |
| NovaDet-Bridge (Tier 2, Exp 183) | 42.55M | 52.18 ms | 19.16 FPS | 0.8390 | 0.8748 | Ablated (+9.1ms cost) |
| NovaDet-Base (Tier 3 ConvNeXt-T, Exp 184) | 43.33M | 60.51 ms | 16.53 FPS | 0.8284 | 0.8642 | Unfused Baseline |
| NovaDet-Slim + TTA (Multi-Scale + WBF, Exp 186) | 41.51M | ~317 ms | 3.15 FPS | 0.8553 | 0.8985 | Peak Offline Accuracy |
