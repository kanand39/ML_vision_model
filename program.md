# autoresearch (Vision Object Detection)

Autonomous research protocol for **NovaDet**, an anchor-free object detection model.
Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

## Objective

Train and evolve an anchor-free vision object detection architecture (ResNet-50 + FPN + CBAM + FCOS head) to reach **0.85 – 0.90 mAP@0.5** on the Pascal VOC benchmark.

## Setup & Workflow

1. **Branch Structure**:
   - `develop`: Working branch where autonomous experiments are conducted, evaluated, and committed if kept.
   - `main`: Production release branch. Merged **only** when test suite passes AND the 0.85 - 0.90 mAP benchmark threshold is met.

2. **Fixed Time Budget**:
   - Each training run lasts **5 minutes** (300 seconds) wall clock time.
   - For deeper architectural verification, extended 30-minute runs may be scheduled.
   - Fixed time budget ensures fair comparison across architectural modifications, optimizers, learning rate schedules, and resolutions.

3. **Ground Truth Metric**:
   - Primary metric: **Validation mAP@0.5** (higher is better).
   - Secondary metrics: Validation Loss, Inference FPS.
   - Target: **0.85 – 0.90 mAP**.

4. **Experiment Decision Rule**:
   - **KEEP**: If the experiment improves validation mAP (or achieves equal mAP with simpler code/fewer parameters). Save best checkpoint (`checkpoints/novadet_best.pt`), commit changes to `develop`, record as `KEEP` in `results.tsv`.
   - **DISCARD**: If validation mAP regresses or does not improve. Revert changes (`git checkout -- .`), record as `DISCARD` in `results.tsv`.
   - **CRASH**: If training or evaluation fails. Revert immediately, diagnose root cause, record as `CRASH`.

5. **Tracking & Visualization**:
   - Ledger: `results.tsv` with columns:
     ```
     experiment	commit	mAP	val_loss	fps	status	description
     ```
   - Chart: `progress.png` automatically updated after every experiment, showing:
     - Discarded experiments as light grey dots
     - Kept experiments as green circles
     - Running best frontier as a green step-line
     - Angled annotations on kept improvements

6. **What the Agent Can Modify**:
   - Architecture: backbone layers (freezing/unfreezing), FPN lateral channels, CBAM attention placement, head conv depth/normalization (GN vs BN), scale layers.
   - Loss formulation: Focal loss parameters ($\alpha, \gamma$), GIoU vs DIoU/CIoU, centerness weights, loss balance ratios.
   - Optimizer & Schedule: AdamW vs SGD+momentum, initial learning rate, weight decay, warmup epochs, cosine annealing $\eta_{min}$.
   - Data & Augmentation: resolution (384, 448, 512), multiscale jitter, color jitter, horizontal flip, batch size.
   - Target assignment: object size ranges per FPN level, center sampling radius.
