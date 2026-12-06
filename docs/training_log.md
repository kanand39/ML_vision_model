# NovaDet Milestone Training & Benchmark Ledger

> Summary of major training campaigns and official Pascal VOC 2007 evaluation milestones (`clean_0712` zero-leakage split: `14,041` train / `2,510` val / `4,952` test). Full 197-experiment log is tracked in [`../results.tsv`](../results.tsv).

## Major Campaign Milestones

| Exp | Milestone / Checkpoint | Backbone / Prior | Res | Dev (`val`) 11p / Cont | Official `test` 11p / Cont | MPS FPS |
| :-- | :--- | :--- | :-: | :---: | :---: | :---: |
| **1** | Baseline Anchor-Free FCOS | ResNet-50 (ImageNet-1K) | `512²` | `5.70%` / — | — | `4.20` |
| **64** | 30-Min Compute Exploration Peak | ResNet-50 + PAFPN + EMA | `576²` | `71.12%` / — | — | `4.50` |
| **150** | Inter-Tower Dense Highway Peak | ResNet-50 + Highways + Attn | `576²` | `74.42%` / — | — | `4.40` |
| **179** | 12-Pass Clean `0712` Convergence | ResNet-50 + TAL + QFL | `576²` | `81.88%` / — | `81.74%` / — | `18.31` |
| **180** | Latency-Pruned `NovaDet-Slim v1` | ResNet-50 (Pruned USC/QALM) | `576²` | `83.55%` / — | `84.05%` / — | `20.05` |
| **185** | `Slim v1` + RFS + ModelEMA (`novadet_best.pt`) | ResNet-50 (ImageNet-1K, Pass 18) | `576²` | `84.00%` / — | `84.13%` / `87.87%` | `23.48` Fwd |
| **188** | `NovaDet-Slim v2` (`novadet_v2_best.pt`) | `FasterRCNN_v2` (COCO Box, 6p) | `576²` | `85.67%` / `89.92%` | `85.75%` / **`90.31%`** | **`23.35` Fwd** |
| **190** | `NovaDet-Slim v2` @ `640²` Recall Floor | `FasterRCNN_v2` (`s=0.005`) | `640²` | — | `86.21%` / `90.91%` | `13.83` |
| **191** | `NovaDet-Pro` (`novadet_pro_best.pt`) | `MaskRCNN_v2` (COCO Mask, 4p) | `640²` | `85.63%` / `89.95%` | `86.10%` / `90.79%` | `14.42` E2E |
| **193** | Custom 2-Basin WBF (4-View + Flips) | `FasterRCNN_v2` + `MaskRCNN_v2` | `640²` | `87.41%` / `92.16%` | `87.19%` / `92.47%` | `4.13` |
| **194** | Cross-Basin KD Pass 7 (`novadet_v2_kd_pass_7.pt`) | Distilled from 92.47% 2-Basin | `576²` | `85.17%` / `89.16%` | — (`pottedplant` `69.64%` dev) | `23.35` Fwd |
| **195** | **`Slim v2` WiSE-FT (`novadet_v2_wise_ft.pt`)** | `0.5*v2_best + 0.5*kd_pass7` | `576²` | **`85.80%`** / `89.88%` | **`85.95%` / `90.30%`** | **`23.35` Fwd** |
| **196** | 3-Basin Cross-Paradigm WBF | `2-Basin` + `RT-DETR-R101-O365` | `640²` | `90.59%` / `94.66%` | `89.41%` / `94.84%` | `1.89` |
| **197** | **4-Basin Cross-Backbone WBF (SOTA Ceiling)** | `+ D-FINE-XLarge-O365` (`HGNetv2`) | `640²` | **`91.93%` / `95.10%`** | **`90.00%` / `95.09%`** | `1.61` |
| **198** | **`NovaDet-Nano` Edge Tier (`5.34M` params, KD)** | `MobileNetV3-Large` + `96`-ch PAN | `416²` | `64.51%` / `65.90%` | **`66.22%` / `67.82%`** | `68.5` ARM / `581.8` ANE |
| **199** | **`Slim v2` WiSE-FT CoreML ANE FP16** | `FasterRCNN_v2` `.mlpackage` (`79.7 MB`) | `576²` | `85.80%` / `89.88%` | **`85.95%` / `90.30%`** | **`53.71` ANE (`18.62ms`)** |
| **200** | **`NovaDet-Nano` Converged (Pass 9, KD + EMA)** | `MobileNetV3-Large` + `96`-ch PAN | `416²` | `68.18%` / `70.08%` | **`69.79%` / `71.78%`** | `68.5` ARM / `581.8` ANE |
