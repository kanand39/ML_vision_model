"""
Detailed Profiling and Module Pruning Ablation for NovaDet Champion.

Evaluates latency per module on Apple Silicon MPS and measures the exact
mAP impact of pruning or bypassing individual modules on the clean dev set.
"""

import sys
import time
from pathlib import Path
from collections import defaultdict
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device

def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()

def profile_fine_grained(model, device, image_size=576, num_warmup=10, num_repeats=60):
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    
    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(x)
        sync(device)
        
    timings = defaultdict(list)
    
    with torch.no_grad():
        for _ in range(num_repeats):
            sync(device)
            t_start = time.perf_counter()
            
            # 1. Backbone
            t0 = time.perf_counter()
            bb_feats = model.backbone(x)
            sync(device)
            t1 = time.perf_counter()
            timings['1. Backbone (ResNet-50)'].append((t1 - t0) * 1000)
            
            # 2. FPN
            fpn_feats = model.fpn(bb_feats)
            sync(device)
            t2 = time.perf_counter()
            timings['2. FPN (PAFPN + BiFPN)'].append((t2 - t1) * 1000)
            
            # 3. Attention Breakdown
            # 3a. CBAM
            cbam_feats = [attn(f) for attn, f in zip(model.attention.attention_modules, fpn_feats)]
            sync(device)
            t3a = time.perf_counter()
            timings['3a. Attn: CBAM'].append((t3a - t2) * 1000)
            
            # 3b. CoordAttention
            if model.attention.use_coord_attn:
                coord_feats = [c(f) for c, f in zip(model.attention.coord_attn_modules, cbam_feats)]
            else:
                coord_feats = cbam_feats
            sync(device)
            t3b = time.perf_counter()
            timings['3b. Attn: CoordAttention'].append((t3b - t3a) * 1000)
            
            # 3c. StructContext
            if model.attention.use_struct_context:
                struct_feats = [s(f) for s, f in zip(model.attention.struct_context_modules, coord_feats)]
            else:
                struct_feats = coord_feats
            sync(device)
            t3c = time.perf_counter()
            timings['3c. Attn: StructContext (USC)'].append((t3c - t3b) * 1000)
            
            # 4. Head Breakdown
            # 4a. Towers + Dense Highways
            head = model.head
            t4_start = time.perf_counter()
            cls_logits = []
            bbox_preds = []
            centerness_preds = []
            
            t_towers = 0.0
            t_tal_gate = 0.0
            t_ctr = 0.0
            t_pred = 0.0
            
            for level_idx, feature in enumerate(struct_feats):
                # Towers
                ta = time.perf_counter()
                if head.use_dense_head:
                    cls_mid = head.cls_tower[:6](feature)
                    cls_end = head.cls_tower[6:](cls_mid)
                    cls_feat = head.dense_cls_highway(cls_mid, cls_end)
                    
                    reg_mid = head.reg_tower[:6](feature)
                    reg_end = head.reg_tower[6:](reg_mid)
                    reg_feat = head.dense_reg_highway(reg_mid, reg_end)
                else:
                    cls_feat = head.cls_tower(feature)
                    reg_feat = head.reg_tower(feature)
                sync(device)
                tb = time.perf_counter()
                t_towers += (tb - ta)
                
                # TAL Gating
                tc = time.perf_counter()
                if head.use_task_aligned:
                    cls_gate = head.gate_cls(reg_feat)
                    reg_gate = head.gate_reg(cls_feat)
                    cls_feat = cls_feat + head.alpha_cls * (cls_feat * cls_gate)
                    reg_feat = reg_feat + head.alpha_reg * (reg_feat * reg_gate)
                sync(device)
                td = time.perf_counter()
                t_tal_gate += (td - tc)
                
                # Box Regression
                stride = head.strides[level_idx] if level_idx < len(head.strides) else 8
                bbox_reg = head.scales[level_idx](head.bbox_pred(reg_feat))
                bbox_preds.append(torch.exp(bbox_reg.clamp(-5.0, 5.0)) * stride)
                
                # Centerness
                te = time.perf_counter()
                ctr_out = head.centerness(cls_feat)
                centerness_preds.append(ctr_out)
                sync(device)
                tf = time.perf_counter()
                t_ctr += (tf - te)
                
                # Cls Logits + Modulation
                tg = time.perf_counter()
                cls_out = head.cls_logits(cls_feat)
                if head.use_ctr_modulation:
                    cls_out = head.ctr_modulator(cls_out, ctr_out)
                cls_logits.append(cls_out)
                sync(device)
                th = time.perf_counter()
                t_pred += (th - tg)
                
            timings['4a. Head: Conv Towers + Highways'].append(t_towers * 1000)
            timings['4b. Head: Task-Aligned Gating'].append(t_tal_gate * 1000)
            timings['4c. Head: Centerness Branch'].append(t_ctr * 1000)
            timings['4d. Head: Predictors (Cls+Reg+Mod)'].append(t_pred * 1000)
            
            # 5. Postprocessing
            t5_start = time.perf_counter()
            dets = model.predict(
                x,
                image_sizes=[(image_size, image_size)],
                score_threshold=0.035,
                nms_threshold=0.5,
                centerness_power=0.0,
            )
            sync(device)
            t5_end = time.perf_counter()
            timings['5. Total End-to-End Predict'].append((t5_end - t_start) * 1000)
            
    print(f"\n{'='*75}")
    print(f"🔬 FINE-GRAINED LATENCY PROFILE ON {device.type.upper()} ({image_size}x{image_size})")
    print(f"{'='*75}")
    mean_e2e = np.mean(timings['5. Total End-to-End Predict'])
    fps = 1000.0 / mean_e2e
    
    for comp, times in timings.items():
        if comp.startswith('5.'):
            continue
        m = np.mean(times)
        pct = (m / mean_e2e) * 100
        print(f"  {comp:<38}: {m:6.2f} ms ({pct:5.1f}%)")
        
    print(f"  {'-'*65}")
    print(f"  {'Total End-to-End (Model + Postprocess)':<38}: {mean_e2e:6.2f} ms ({fps:5.1f} FPS)")
    print(f"{'='*75}\n")
    return timings

def run_dev_ablation(model, device, val_loader, evaluator, name="Baseline"):
    sync(device)
    t0 = time.time()
    res = evaluator.evaluate(model, val_loader, max_batches=None) # Full clean dev set
    elapsed = time.time() - t0
    m11 = res['mAP_11point']
    m_cont = res['mAP_continuous']
    fps = res['fps']
    print(f"  ▶ {name:<35}: 11p mAP = {m11:.4f} | Cont = {m_cont:.4f} | FPS = {fps:5.2f} ({elapsed:.1f}s)")
    return {'name': name, 'mAP_11p': m11, 'mAP_cont': m_cont, 'fps': fps}

def main():
    device = torch.device(get_device())
    print(f"Device: {device}")
    
    ckpt_path = "checkpoints/novadet_best.pt"
    print(f"Loading champion from {ckpt_path}...")
    model, ckpt_meta = NovaDet.load_checkpoint(ckpt_path, device=device)
    model.eval()
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile-only', action='store_true', help='Run latency profiling only')
    args = parser.parse_args()

    # 1. Profile Latency Breakdown
    profile_fine_grained(model, device)
    if args.profile_only:
        return
    
    # 2. Setup Clean Dev Set Loader
    print("Preparing clean dev set (VOC2007 val, 2,510 images)...")
    val_loader = create_val_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )
    
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    print(f"\n{'='*75}")
    print(f"🧪 STEP 4: ZERO-COST ABLATIONS ON CLEAN DEV SET (2,510 IMAGES)")
    print(f"{'='*75}")
    
    # Baseline
    ablations = []
    r_base = run_dev_ablation(model, device, val_loader, evaluator, name="0. Baseline (Full Champion)")
    ablations.append(r_base)
    
    # Ablation 1: Bypass QALM Centerness Logit Modulation
    # What happens if we don't modulate cls logits with centerness?
    model.head.use_ctr_modulation = False
    r_no_qalm = run_dev_ablation(model, device, val_loader, evaluator, name="1. Bypass QALM (use_ctr_mod=False)")
    ablations.append(r_no_qalm)
    model.head.use_ctr_modulation = True # restore
    
    # Ablation 2: Bypass Dense Head Highways
    # In head, dense_cls_highway and dense_reg_highway are 1x1 convs
    model.head.use_dense_head = False
    r_no_dense = run_dev_ablation(model, device, val_loader, evaluator, name="2. Bypass Dense Head Highways")
    ablations.append(r_no_dense)
    model.head.use_dense_head = True # restore
    
    # Ablation 3: Bypass StructContext in Attention
    model.attention.use_struct_context = False
    r_no_struct = run_dev_ablation(model, device, val_loader, evaluator, name="3. Bypass StructContext (USC)")
    ablations.append(r_no_struct)
    model.attention.use_struct_context = True # restore
    
    # Ablation 4: Bypass CoordAttention
    model.attention.use_coord_attn = False
    r_no_coord = run_dev_ablation(model, device, val_loader, evaluator, name="4. Bypass CoordAttention")
    ablations.append(r_no_coord)
    model.attention.use_coord_attn = True # restore

    print(f"\n{'='*75}")
    print(f"📊 SUMMARY OF ZERO-COST MODULE ABLATIONS")
    print(f"{'='*75}")
    base_map = r_base['mAP_11p']
    base_fps = r_base['fps']
    for r in ablations:
        d_map = r['mAP_11p'] - base_map
        d_fps = r['fps'] - base_fps
        print(f"  {r['name']:<35}: {r['mAP_11p']:.4f} ({d_map:+.4f}) | {r['fps']:5.2f} FPS ({d_fps:+5.2f} FPS)")
    print(f"{'='*75}\n")

if __name__ == '__main__':
    main()
