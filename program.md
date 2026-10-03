# program.md: Autonomous Research Protocol for NovaDet

> This file serves as the operational contract and specification for autonomous AI research agents working on this codebase. Read and adhere to this file before proposing, editing, or executing any experiment.

---

## 1. Mission & Objective

- **Target**: Push validation mean Average Precision ($\text{mAP@0.5}$) on Pascal VOC 2007 from the active best checkpoint toward $\mathbf{\ge 0.80}$.
- **Active Record**: **`0.7411` mAP** (Exp 138, checkpoint: [`checkpoints/novadet_best.pt`](file:///Users/keshavanand/Documents/ML_vision_model/checkpoints/novadet_best.pt)).
- **Primary Operational Metric**: $\text{mAP@0.5}$ on the validation set.
- **Branch Target**: `develop`.

---

## 2. Invariant vs. Mutable Boundaries

To prevent search divergence, metric gaming, or catastrophic regressions, the codebase is partitioned into **Mutable Research Spaces** and **Immutable System Invariants**:

### ✅ Mutable Research Space (You May Modify)
1. **Feature Pyramid & Neck** ([`novadet/neck.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/neck.py)):
   - Multi-scale feature routing (PAFPN, BiFPN, cross-scale connections).
   - Receptive field expansion (SPPF, atrous/dilated spatial pooling).
2. **Attention & Context Adapters** ([`novadet/attention.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/attention.py)):
   - Spatial and channel attention (CoordAttn, CBAM).
   - Multi-scale structural context modules (USC, strip convolutions).
3. **Detection Head** ([`novadet/head.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/head.py)):
   - Shared tower depth, intra-tower residual highways, dense cross-layer skips.
   - Cross-task feature interaction (Task-Aligned gating, geometric centerness fusion).
4. **Optimization & Training Strategy** ([`novadet/engine/trainer.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/engine/trainer.py), [`config.py`](file:///Users/keshavanand/Documents/ML_vision_model/config.py)):
   - Parameter grouping (differentiated scale layer LR, backbone decay).
   - Learning rate schedules, EMA decay rates, gradient clipping.
5. **Autoresearch Flags & Orchestration** ([`autoresearch.py`](file:///Users/keshavanand/Documents/ML_vision_model/autoresearch.py)):
   - Adding new architectural CLI flags, two-stage verification hooks.

### ⛔ Immutable System Invariants (DO NOT Modify)
1. **Evaluation Ground Truth & Protocols** ([`novadet/engine/evaluator.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/engine/evaluator.py), [`novadet/data/voc.py`](file:///Users/keshavanand/Documents/ML_vision_model/novadet/data/voc.py)):
   - The validation set split, bounding box format, and VOC 11-point interpolated mAP calculation are strictly fixed.
2. **Loss Formulation Gaming**:
   - Do NOT alter loss weights ($\lambda_{cls}, \lambda_{reg}, \lambda_{ctr}$) to artificially reduce total validation loss. The model's worth is proven exclusively by downstream $\text{mAP@0.5}$.
3. **Input Resolution Sanity**:
   - Validation resolution must remain standardized at $512$–$576$ to evaluate real-world multi-scale object detection.

---

## 3. The Autonomous Ratchet Protocol

Every experiment must strictly follow the **Gated Ratchet Workflow**:

```mermaid
flowchart TD
    A[Formulate Architectural Hypothesis] --> B[Implement with Zero-Init Baseline Guarantee]
    B --> C[Stage 1: 5-Minute Sprint (T=300s)]
    C --> D{val_mAP > current_best?}
    D -->|No (mAP ≤ best)| E[DISCARD: git reset --hard, log to results.tsv]
    D -->|Yes (mAP > best)| F[Stage 2: Auto-Verification (T=600s)]
    F --> G{Confirmed mAP ≥ best?}
    G -->|No (Fluke / Drift)| E
    G -->|Yes| H[KEEP: Lock novadet_best.pt, commit & push to develop]
```

### The Rules of the Ratchet:
1. **The Step-0 Baseline Invariant**:
   Whenever introducing a new module (residual highway, attention adapter, cross-task gate), it MUST be initialized such that its initial output is mathematically identity ($0.0$ additive delta).
   - Use `nn.init.zeros_` on the final linear or $1\times 1$ conv projection layer.
   - Verify that loading the existing best checkpoint evaluates bit-exactly to the record score before training starts.
2. **Stage 1 (Screening Budget)**:
   - Run duration: 300 seconds ($5$ minutes).
   - If $\text{val\_mAP} \le \text{running\_best\_mAP}$, mark **DISCARD**. Log the experiment in [`results.tsv`](file:///Users/keshavanand/Documents/ML_vision_model/results.tsv) and discard uncommitted changes.
3. **Stage 2 (Verification Budget)**:
   - Triggered automatically only when Stage 1 breaks the all-time record.
   - Run duration: 600 seconds ($10$ minutes) on the new architecture to confirm stability across a longer cosine decay schedule.
   - If confirmed, mark **KEEP**, update [`checkpoints/novadet_best.pt`](file:///Users/keshavanand/Documents/ML_vision_model/checkpoints/novadet_best.pt), update [`plots/progress.png`](file:///Users/keshavanand/Documents/ML_vision_model/plots/progress.png), commit with a rich commit message, and push to `origin/develop`.

---

## 4. Standard Execution Command

To run an autonomous iteration:
```bash
python3 autoresearch.py \
  --time-limit 300 \
  --eval-batches 50 \
  --pafpn \
  --sppf \
  --bifpn-skips \
  --coord-attn \
  --struct-context \
  --dense-head \
  --multiscale \
  --mosaic --mosaic-prob 0.30 \
  --ema --ema-decay 0.9980 \
  --image-size 576 \
  --lr 3.5e-5 \
  --ctr-weight 0.37 \
  --center-sampling-radius 2.16 \
  --desc "Exp <ID>: <Hypothesis Description>"
```

For two-stage auto-verification:
```bash
python3 autoresearch.py --two-stage --verify-time 600 ...
```

---

## 5. Experiment Tracking & Artifacts

- **Log File**: All experiments must append a row to [`results.tsv`](file:///Users/keshavanand/Documents/ML_vision_model/results.tsv):
  `experiment_id \t commit_hash \t val_mAP \t val_loss \t runtime_sec \t status \t description`
- **Plot**: The visual progress chart at [`plots/progress.png`](file:///Users/keshavanand/Documents/ML_vision_model/plots/progress.png) is automatically regenerated upon every run.
- **Checkpoint**: Only `KEEP` experiments overwrite [`checkpoints/novadet_best.pt`](file:///Users/keshavanand/Documents/ML_vision_model/checkpoints/novadet_best.pt).
