# Phase 1: Zero-Training Post-Processing & TTA Sweep Report

**Dataset Evaluated:** VOC2007 `val` (2,510 images, strictly isolated from test)  
**Model Weights:** `checkpoints/novadet_best.pt` (Exp 180 Champion)  
**Device:** Apple Silicon MPS  

---

## 1. Development Set Sweep Summary

| Configuration | 11-Point mAP | Continuous Area mAP | Throughput (FPS) | Δ 11-pt mAP | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (Hard NMS, IoU 0.50)** | **`0.8355`** | **`0.8723`** | **`19.51 FPS`** | **`+0.00%`** | 🥇 Best for real-time inference |
| **Soft-NMS Gaussian ($\sigma=0.3$)** | `0.8338` | `0.8701` | `7.12 FPS` | `-0.18%` | ❌ Decays high-conf true boxes |
| **Soft-NMS Gaussian ($\sigma=0.5$)** | `0.8326` | `0.8671` | `7.25 FPS` | `-0.29%` | ❌ Increases low-scoring false positives |
| **Soft-NMS Gaussian ($\sigma=0.7$)** | `0.8233` | `0.8571` | `6.39 FPS` | `-1.22%` | ❌ Severe over-retention of clutter |
| **Soft-NMS Linear** | `0.8357` | `0.8741` | `6.72 FPS` | `+0.02%` | 🟡 Marginal gain, 3× slower |
| **TTA (Multi-Scale 512, 576, 640 + Flips + WBF)** | **`0.8477`** | **`0.8907`** | **`2.08 FPS`** | **`+1.22%`** | 🚀 **SOTA Offline Benchmark Peak** |

---

## 2. Key Empirical Insights

### A. Why Soft-NMS Fails to Outperform Vectorized Hard NMS
1. **TAL Target Assignment Synergy:**  
   NovaDet's anchor-free Task-Aligned Learning (TAL) directly optimizes alignment metric $t = s^\alpha \cdot \text{IoU}^\beta$ ($\beta=6.0$). Consequently, true positive detections already have high localized peak scores with sharp spatial drop-offs.
2. **False Positive Clutter:**  
   Soft-NMS decays duplicate box scores rather than suppressing them outright. In Pascal VOC's 11-point precision-recall calculation, these decayed background duplicates accumulate in the lower recall bins and penalize high-recall precision.
3. **Throughput Penalty:**  
   Vectorized `torchvision.ops.batched_nms` runs in hardware C++ at ~19.5 FPS, whereas Soft-NMS iterative score updates drop throughput to ~7.1 FPS.
4. **Conclusion:** For real-time deployment (webcam demo / NovaDet-Slim), **Hard NMS remains the Pareto-optimal choice.**

### B. Why TTA + WBF Delivers a Massive Leap (+1.22% 11-pt, +1.84% Continuous)
1. **Multi-Scale Invariance:**  
   Small objects (`bottle`, `pottedplant`, `chair`) that are difficult to localize at $576\text{px}$ gain significant resolution when upsampled to $640\text{px}$, while broad objects benefit from contextual compression at $512\text{px}$.
2. **Horizontal Symmetry:**  
   Pascal VOC objects (`dog`, `cat`, `horse`, `bicycle`) are largely horizontally invariant. Flips provide an independent second opinion.
3. **Weighted Box Fusion (WBF):**  
   Unlike NMS which chooses *one* winner, WBF computes a score-weighted average of coordinates across all 6 views ($3\text{ scales} \times 2\text{ flips}$), sharpening box boundary precision.
4. **Near 90% Milestone:**  
   Continuous Area mAP on dev reached **`0.8907`** (**89.07%**), within $0.93\%$ of the $90.0\%$ target!

---

## 3. Per-Class Impact Breakdown (TTA vs Baseline on Dev)

| Class | Baseline AP | TTA + WBF AP | Absolute Δ | Benchmark Status |
| :--- | :---: | :---: | :---: | :--- |
| **`pottedplant`** | $0.6233$ | **`0.6600`** | **`+3.67%`** | 🚀 Highest single-class boost! |
| **`diningtable`** | $0.7546$ | **`0.7849`** | **`+3.03%`** | 🚀 Solves indoor table occlusions |
| **`chair`** | $0.7491$ | **`0.7785`** | **`+2.94%`** | 🚀 Dramatic boost on dense chairs |
| **`bird`** | $0.8245$ | **`0.8533`** | **`+2.88%`** | 🚀 Catches distant multi-scale birds |
| **`boat`** | $0.7840$ | **`0.8038`** | **`+1.98%`** | Marine scale invariance |
| **`cow`** | $0.8681$ | **`0.8823`** | **`+1.42%`** | Solid boundary refinement |
| **`tvmonitor`** | $0.8430$ | **`0.8584`** | **`+1.54%`** | Crisp screen borders |
| **`bottle`** | $0.7675$ | **`0.7764`** | **`+0.89%`** | Small object improvement |
| **`person`** | $0.8688$ | **`0.8768`** | **`+0.80%`** | 2,332 ground-truth instances |
| **`train`** | $0.9037$ | **`0.9065`** | **`+0.28%`** | SOTA precision preserved |
