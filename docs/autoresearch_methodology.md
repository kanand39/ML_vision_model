# Autonomous Vision Architecture Research: Methodology & Ratchet Engineering

Adapting Andrej Karpathy's autonomous research pattern (`autoresearch` / `nanochat`) from autoregressive language modeling to dense visual perception (single-stage object detection) requires solving fundamental structural divergences between token prediction and spatial bounding box regression.

This document outlines the theoretical principles, failure modes, empirical insights, and engineering guardrails established across 138+ experiments on the **NovaDet** object detection system.

---

## 1. The Metric Trap: Why mAP Must Gate and Anchor Autonomous Search

In autoregressive language models, cross-entropy loss tracks perplexity and generation fidelity almost linearly. Minimizing validation cross-entropy reliably drives downstream capability.

In dense object detection, **pure validation loss is dangerously deceptive** and will quickly lead an autonomous search agent into catastrophic degenerate minima:

### Failure Mode 1: Background Bias Collapse
In dense anchor-free detectors (FCOS, YOLO, CenterNet), **$99\%$ of candidate spatial grid locations are background**. If an unconstrained agent is instructed strictly to minimize total validation loss:
$$\mathcal{L}_{total} = \lambda_{cls}\mathcal{L}_{focal} + \lambda_{reg}\mathcal{L}_{iou} + \lambda_{ctr}\mathcal{L}_{bce}$$
The agent can trivially achieve an apparent $90\%$ reduction in loss simply by driving all classification logits toward large negative numbers ($\sigma(z) \to 0$). Because background predictions dominate the sum, focal loss approaches zero, but the detector has suffered **total recall collapse** (detecting zero objects).

### Failure Mode 2: Loss Weight Gaming
If loss coefficients ($\lambda_{cls}, \lambda_{reg}, \lambda_{ctr}$) or focal loss hyperparameters ($\alpha, \gamma$) are mutable in the search space:
- Reducing $\lambda_{reg}$ from $1.0$ to $0.1$ or increasing $\gamma$ artificially slashes $\mathcal{L}_{total}$ without producing a single localization improvement.
- The agent falsely logs a "breakthrough" when it has merely altered the unit of measurement.

### The Engineering Solution: The Dual-Metric Invariant
1. **Immutable Evaluation Contract**: Loss formulations, loss weights, and validation datasets must be strictly immutable in the agent's search loop.
2. **Hard Recall/mAP Sanity Floor**: Any model that fails to achieve a minimum detection threshold ($\text{mAP@0.5} \ge 0.10$, $\text{Recall} \ge 0.15$) is immediately flagged as collapsed and discarded without evaluation.
3. **mAP@0.5 as the Primary North Star**: Unlike classification loss, mean Average Precision (mAP) penalizes false positives, rewards true positives, and requires accurate bounding box overlap ($\text{IoU} \ge 0.50$). It is invariant to background score gaming.
4. **Validation Loss as Secondary Convergence Diagnostic**: Loss is monitored to ensure smooth gradient progression, but never overrides mAP ranking.

---

## 2. The Backbone Reality: Pretrained Weights vs. Scratch Training

In Karpathy's `nanochat`, a small Transformer can train from random weight initialization in 5 minutes because byte pairs, n-grams, and basic syntactic distributions provide immediate, dense gradients at every token step.

In computer vision, **training a spatial backbone from scratch in a 5-to-15 minute window on a single GPU is impossible**:
- Randomly initialized convolutional filters produce high-frequency spatial noise.
- Deep vision backbones (ResNet, ConvNeXt) require tens of thousands of gradient steps across millions of patches simply to learn basic low-level Gabor filters, edge detectors, and color-opponent channels.
- Downstream feature pyramid networks (FPN) and detection heads cannot align bounding boxes or classify semantics when their input representations are uncalibrated noise.

### The Search Space Factorization
To achieve meaningful autonomous search velocity:
1. **Freeze Early Backbone Stages**: Freeze stages 0 and 1 of an ImageNet/COCO-pretrained backbone. This preserves low-level edge and texture primitives intact.
2. **Damped Backbone Learning Rate**: Apply a `backbone_lr_factor` ($0.25\times$) to stages 2–4 to prevent catastrophic forgetting.
3. **Liberate High-Capacity Downstream Modules**: Let the agent focus $100\%$ of its structural innovation on:
   - **The Feature Pyramid (Neck)**: BiFPN cross-scale skips, PAFPN bottom-up pathways, SPPF pooling.
   - **Cross-Level Attention**: Coordinate Attention, Structural Context, Receptive Field Blocks (RFB).
   - **Detection Head Architecture**: Dense Inter-Tower Residual Highways, Task-Aligned gating, Centerness Geometric adapters.

---

## 3. The Proxy Dilemma: Low-Resolution Proxy vs. Full-Spectrum Evaluation

A common suggestion in autoresearch is using a micro-proxy dataset:
- Resolution: $320 \times 320$
- Subset: 800 train / 200 val images
- Classes: 4–6 selected categories

### Empirical Trade-off Analysis

| Dimension | $320 \times 320$ Micro-Proxy | $512\text{--}576$ Multi-Scale VOC |
| :--- | :--- | :--- |
| **Throughput** | $\approx 30$ epochs in 5 minutes | $\approx 0.65\text{--}1.0$ epochs in 5 minutes |
| **Search Velocity** | $10\text{--}12$ experiments / hour | $6\text{--}7$ experiments / hour |
| **Small Object Sensitivity** | **Blind**: A $32\times 32$ object collapses to $18\times 18$ px, vanishing from P3 | **High**: Preserves critical spatial detail for `bottle`, `bird`, `pottedplant`, `chair` |
| **Semantic Discriminability** | Low: 4 classes lack inter-category competition | High: 20 classes forces rich decision boundaries |
| **Architectural Bias** | Biases search toward large-receptive-field models | Rewards balanced multi-scale pyramid routing |

### Conclusion on Proxies
Micro-proxies are effective for **Phase 0 coarse sanity checks** (debugging whether a new layer compiles and trains). However, once a vision model surpasses **$0.70$ mAP**, proxy datasets become counter-productive: they discard small-object and edge-case signals where the hardest architectural gains are won.

---

## 4. The Two-Stage Verification Ratchet (The Funnel)

Rather than choosing between short 5-minute sprints (fast exploration, but prone to variance) or long 15-minute runs (deep convergence, but $3\times$ slower search velocity), the optimal operational model is an **Automated Two-Stage Ratchet**:

```
                       ┌───────────────────────────────────────────────┐
                       │   Architectural Hypothesis (Neck/Head/Attn)   │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                               ┌───────────────────────────────┐
                               │   Stage 1: 5-Minute Sprint    │
                               │   (T = 300s, Rapid Screening) │
                               └───────────────┬───────────────┘
                                               │
                                               ├───────────────────┐
                                               │                   │
                                               ▼                   ▼
                                       mAP ≤ Best Baseline   mAP > Best Baseline
                                               │                   │
                                               ▼                   │
                                    ┌──────────────────────┐       │
                                    │       DISCARD        │       │
                                    │ (git reset --hard)   │       │
                                    └──────────────────────┘       │
                                                                   ▼
                                                   ┌───────────────────────────────┐
                                                   │  Stage 2: Auto-Verification   │
                                                   │  (T = 600s, Deep Convergence) │
                                                   └───────────────┬───────────────┘
                                                                   │
                                               ┌───────────────────┴───────────────────┐
                                               │                                       │
                                               ▼                                       ▼
                                       mAP Confirmed ≥ Best                  mAP Fluke / Degraded
                                               │                                       │
                                               ▼                                       ▼
                                   ┌───────────────────────┐               ┌───────────────────────┐
                                   │      KEEP & LOCK      │               │        DISCARD        │
                                   │ (commit & push ckpt)  │               │ (log false positive)  │
                                   └───────────────────────┘               └───────────────────────┘
```

### Why the Funnel Outperforms Static Budgets
1. **Saves $80\%$ of Compute on Failures**: In autoresearch, $\approx 80\%$ of structural ideas do not beat the record. A 5-minute filter rejects them in 300 seconds rather than burning 900 seconds.
2. **Filters Out Stochastic Flukes**: Short runs can occasionally yield an optimistic validation score due to mini-batch order or early learning rate trajectories. Stage 2 forces the candidate to prove stability across a deeper cosine decay schedule before updating the gold checkpoint.
3. **Guarantees Zero Feature Drift**: The candidate starts from the verified best checkpoint with zero-initialized identity adapters, ensuring exact reproduction at step 0.

---

## 5. Summary of Architectural Milestones (Exp 1–138)

The table below demonstrates how disciplined adherence to this methodology drove steady, monotonic progress from the baseline to our all-time record:

| Milestone | Technique | Core Innovation | Resulting mAP |
| :--- | :--- | :--- | :--- |
| **Exp 101** | Baseline | Pretrained ResNet-50 + Standard FPN | `0.6012` |
| **Exp 112** | PAFPN + SPPF | Bottom-up feature routing + C5 receptive pooling | `0.6845` |
| **Exp 124** | BiFPN Skips + CoordAttn | Lateral cross-scale residual skip routing + positional encodings | `0.7180` |
| **Exp 131** | **Unified Structural Context** | Zero-initialized multi-rate dilated + strip convolutions | **`0.7392`** |
| **Exp 138** | **Dense Inter-Tower Highway** | Zero-initialized intermediate-to-final tower skip ($f_4 = f_4 + \text{proj}(f_2)$) | **`0.7411`** 🏆 |

Every single breakthrough shared one mathematical property: **100% bit-exact baseline equivalence at step 0 via zero-initialized projections, followed by unhindered gradient flow to new structural pathways.**
