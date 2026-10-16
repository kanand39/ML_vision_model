"""
NovaDet Autoresearch Experiment Runner.
Inspired by Karpathy's autoresearch (https://github.com/karpathy/autoresearch).

Runs time-budgeted experiments, evaluates mAP@0.5, decides KEEP vs DISCARD,
logs to results.tsv, updates progress.png, and manages checkpoints.
"""

import sys
import time
import argparse
import subprocess
import pandas as pd
from pathlib import Path

# Add project root
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from config import TrainConfig, EvalConfig, CHECKPOINT_DIR, get_device
from novadet.model import NovaDet
from novadet.data.dataloader import create_train_dataloader, create_val_dataloader
from novadet.engine.trainer import Trainer
from novadet.engine.evaluator import Evaluator
from novadet.viz.autoresearch_plot import plot_autoresearch_progress, plot_val_loss_progress, plot_pareto_frontier


TSV_PATH = PROJECT_ROOT / "results.tsv"
PROGRESS_PNG = PROJECT_ROOT / "plots" / "progress.png"
LOSS_PNG = PROJECT_ROOT / "plots" / "val_loss.png"
PARETO_PNG = PROJECT_ROOT / "plots" / "pareto_frontier.png"


def get_current_commit() -> str:
    """Get current short git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, cwd=str(PROJECT_ROOT)
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_best_map(standard_runs_only: bool = True) -> float:
    """Read the best mAP recorded so far from results.tsv."""
    if not TSV_PATH.exists():
        return 0.0
    try:
        df = pd.read_csv(TSV_PATH, sep='\t')
        if len(df) == 0:
            return 0.0
        df['mAP'] = pd.to_numeric(df['mAP'], errors='coerce').fillna(0.0)
        df['status'] = df['status'].astype(str).str.strip().str.upper()
        if standard_runs_only:
            is_30min = df['description'].astype(str).str.contains('30 min|30-min|1800s', case=False, regex=True)
            df = df[~is_30min]
        kept = df[df['status'] == 'KEEP']
        if len(kept) == 0:
            return 0.0
        return float(kept['mAP'].max())
    except Exception:
        return 0.0


def log_experiment(exp_num: int, commit: str, map_val: float, val_loss: float,
                   fps: float, status: str, description: str):
    """Append experiment result to results.tsv."""
    line = f"{exp_num}\t{commit}\t{map_val:.6f}\t{val_loss:.6f}\t{fps:.2f}\t{status}\t{description}\n"
    with open(TSV_PATH, 'a') as f:
        f.write(line)
    print(f"Logged to {TSV_PATH}")


def run_experiment(
    description: str,
    time_limit: int = 300,
    eval_batches: int = 50,
    resume_from_best: bool = True,
    use_coco_pretrained: bool = False,
    use_deformable: bool = False,
    use_pafpn: bool = False,
    use_task_aligned: bool = False,
    use_sppf: bool = False,
    use_bifpn_skips: bool = False,
    use_geom_centerness: bool = False,
    use_coord_attn: bool = False,
    use_residual_tower: bool = False,
    use_strip_conv: bool = False,
    use_rfb: bool = False,
    use_dilated_context: bool = False,
    use_scale_aware: bool = False,
    use_level_scales: bool = False,
    use_struct_context: bool = False,
    use_dense_head: bool = False,
    use_ctr_modulation: bool = False,
    use_cross_task_highway: bool = False,
    scale_gated_highway: bool = False,
    use_aniso_refine: bool = False,
    use_hierarchical_dense: bool = False,
    scale_gated_hierarchical: bool = False,
    use_aniso_scale: bool = False,
    use_res_upsample: bool = False,
    use_dfl: bool = False,
    reg_max: int = 16,
    use_mosaic: bool = False,
    mosaic_prob: float = 0.5,
    two_stage: bool = False,
    verify_time_limit: int = 600,
    map_sanity_floor: float = 0.10,
    score_threshold: float = 0.05,
    nms_threshold: float = 0.5,
    centerness_power: float = 0.25,
    batch_budget: int = None,
    num_workers: int = 0,
    seed: int = None,
    lr: float = None,
    batch_size: int = None,
    model_config_kwargs: dict = None,
    train_config_kwargs: dict = None,
    train_split: str = "2007_train",
    eval_set: str = "val",
    voc0712: bool = False,
    baseline_map: float = None,
    auto_commit: bool = True,
) -> dict:
    """
    Execute a single autoresearch experiment.
    
    Args:
        description: Brief description of the hypothesis / modification
        time_limit: Training duration in seconds (default: 300s / 5 min)
        eval_batches: Validation batches for mAP evaluation
        resume_from_best: If True, resumes from checkpoints/novadet_best.pt if available
        use_coco_pretrained: Load COCO-pretrained weights if starting fresh
        use_deformable: Use deformable convs in detection head
        use_pafpn: Use PANet bottom-up path aggregation network
        use_task_aligned: Use cross-task feature interaction in detection head
        use_sppf: Use Spatial Pyramid Pooling - Fast (SPPF) on C5
        use_bifpn_skips: Use BiFPN cross-scale lateral skip connections in neck
        use_geom_centerness: Use Dual-Tower geometric centerness feature fusion
        use_coord_attn: Use Coordinate Attention positional encoding in MultiScaleAttention
        use_residual_tower: Use Residual shortcut connection across head convolution towers
        use_strip_conv: Use Asymmetric Strip Convolution Context in MultiScaleAttention
        use_rfb: Use Receptive Field Block multi-dilation context in detection head
        use_dilated_context: Use Depthwise Dilated Pyramid (D=1,2,3) in MultiScaleAttention
        use_scale_aware: Use Scale-Aware Attention (DyHead) in MultiScaleAttention
        use_level_scales: Use learnable per-level classification and centerness scales in FCOS head
        use_struct_context: Use Unified Structural Context (multi-rate dilation + strip convs) with zero-init projection
        use_mosaic: Use 4-image Mosaic augmentation
        mosaic_prob: Probability of applying Mosaic (default: 0.5)
        lr: Override learning rate
        batch_size: Override batch size
        model_config_kwargs: Optional kwargs for NovaDet model
        train_config_kwargs: Optional kwargs for TrainConfig
        auto_commit: If True, commits on KEEP
    """
    device = get_device()
    if seed is not None:
        import random
        import numpy as np
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        print(f"🌱 Fixed random seed: {seed}")
        
    print(f"\n{'='*70}")
    print(f"AUTORESEARCH EXPERIMENT: {description}")
    if batch_budget is not None:
        print(f"Batch Budget: {batch_budget} batches | Device: {device} | Eval batches: {eval_batches}")
    else:
        print(f"Time Budget: {time_limit}s | Device: {device} | Eval batches: {eval_batches}")
    print(f"COCO Init: {use_coco_pretrained} | Deformable: {use_deformable} | PAFPN: {use_pafpn} | TAL: {use_task_aligned} | SPPF: {use_sppf} | BiFPN: {use_bifpn_skips} | GeomCtr: {use_geom_centerness} | CoordAttn: {use_coord_attn} | ResTower: {use_residual_tower} | StripConv: {use_strip_conv} | RFB: {use_rfb} | DilatedCtx: {use_dilated_context} | ScaleAware: {use_scale_aware} | LevelScales: {use_level_scales} | StructContext: {use_struct_context} | Mosaic: {use_mosaic} (p={mosaic_prob})")
    print(f"{'='*70}\n")
    
    train_kwargs = train_config_kwargs or {}
    if lr is not None:
        train_kwargs['learning_rate'] = lr
    if batch_size is not None:
        train_kwargs['batch_size'] = batch_size
    train_cfg = TrainConfig(time_limit_seconds=time_limit, **train_kwargs)
    
    # Initialize model
    model_kwargs = model_config_kwargs or {}
    best_ckpt_path = CHECKPOINT_DIR / "novadet_best.pt"
    loaded_from_ckpt = False
    requested_bb = model_kwargs.get('backbone_type', 'resnet50')
    
    if resume_from_best and best_ckpt_path.exists():
        try:
            print(f"Resuming weights from best checkpoint: {best_ckpt_path}")
            ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
            ckpt_has_deform = any('offset_conv' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_deformable', ckpt_has_deform or use_deformable)
            ckpt_has_pafpn = any('pafpn' in k or 'downsample_convs' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_pafpn', ckpt_has_pafpn or use_pafpn)
            ckpt_has_tal = any('gate_cls' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_task_aligned', ckpt_has_tal or use_task_aligned)
            ckpt_has_sppf = any('sppf' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_sppf', ckpt_has_sppf or use_sppf)
            ckpt_has_bifpn = any('bifpn_betas' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_bifpn_skips', ckpt_has_bifpn or use_bifpn_skips)
            ckpt_has_geom_ctr = any('ctr_adapter' in k or 'alpha_ctr' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_geom_centerness', ckpt_has_geom_ctr or use_geom_centerness)
            ckpt_has_coord = any('coord_attn_modules' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_coord_attn', ckpt_has_coord or use_coord_attn)
            ckpt_has_res_tower = any('res_scale_cls' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_residual_tower', ckpt_has_res_tower or use_residual_tower)
            ckpt_has_strip_conv = any('strip_conv_modules' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_strip_conv', ckpt_has_strip_conv or use_strip_conv)
            ckpt_has_rfb = any('rfb' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_rfb', ckpt_has_rfb or use_rfb)
            ckpt_has_dilated = any('dilated_context_modules' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_dilated_context', ckpt_has_dilated or use_dilated_context)
            ckpt_has_scale_aware = any('scale_aware' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_scale_aware', ckpt_has_scale_aware or use_scale_aware)
            ckpt_has_level_scales = any('cls_scales' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_level_scales', ckpt_has_level_scales or use_level_scales)
            ckpt_has_struct_context = any('struct_context_modules' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_struct_context', ckpt_has_struct_context or use_struct_context)
            ckpt_has_dense_head = any('dense_cls_highway' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_dense_head', ckpt_has_dense_head or use_dense_head)
            ckpt_has_ctr_mod = any('ctr_modulator' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_ctr_modulation', ckpt_has_ctr_mod or use_ctr_modulation)
            ckpt_has_cross_task = any('cross_task_highway' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_cross_task_highway', ckpt_has_cross_task or use_cross_task_highway)
            model_kwargs.setdefault('scale_gated_highway', ckpt.get('scale_gated_highway', False) or scale_gated_highway)
            ckpt_has_aniso = any('aniso_refine' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_aniso_refine', ckpt_has_aniso or use_aniso_refine)
            ckpt_has_hier = any('proj_early' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_hierarchical_dense', ckpt_has_hier or use_hierarchical_dense)
            model_kwargs.setdefault('scale_gated_hierarchical', ckpt.get('scale_gated_hierarchical', False) or scale_gated_hierarchical)
            ckpt_has_aniso_scale = any('delta_scale' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_aniso_scale', ckpt_has_aniso_scale or use_aniso_scale)
            ckpt_has_res_up = any('upsample_alphas' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_res_upsample', ckpt_has_res_up or use_res_upsample)
            ckpt_has_dfl = any('dfl_integral' in k for k in ckpt['model_state_dict'].keys())
            model_kwargs.setdefault('use_dfl', ckpt_has_dfl or use_dfl)
            model_kwargs.setdefault('reg_max', reg_max)
            
            ckpt_bb = ckpt.get('backbone_type', 'resnet50')
            if requested_bb == ckpt_bb:
                model = NovaDet(num_classes=20, **model_kwargs)
                model_state = model.state_dict()
                filtered_ckpt = {
                    k: v for k, v in ckpt['model_state_dict'].items()
                    if k in model_state and model_state[k].shape == v.shape
                }
                missing, unexpected = model.load_state_dict(filtered_ckpt, strict=False)
                loaded_from_ckpt = True
                ckpt_map = ckpt.get('metrics', {}).get('mAP', 'unknown')
                print(f"✅ Successfully loaded checkpoint (mAP: {ckpt_map}, transferred: {len(filtered_ckpt)} layers, missing: {len(missing)})")
            else:
                print(f"🔄 Switching backbone from {ckpt_bb} to {requested_bb}. Initializing new backbone and transferring neck/head weights...")
                model = NovaDet(num_classes=20, **model_kwargs)
                model.load_head_from_checkpoint(str(best_ckpt_path))
                loaded_from_ckpt = True
        except Exception as e:
            print(f"Could not load best checkpoint ({e}), starting fresh.")
            model_kwargs.setdefault('use_deformable', use_deformable)
            model_kwargs.setdefault('use_pafpn', use_pafpn)
            model_kwargs.setdefault('use_task_aligned', use_task_aligned)
            model_kwargs.setdefault('use_dfl', use_dfl)
            model_kwargs.setdefault('reg_max', reg_max)
            model = NovaDet(num_classes=20, **model_kwargs)
    else:
        model_kwargs.setdefault('use_deformable', use_deformable)
        model_kwargs.setdefault('use_pafpn', use_pafpn)
        model_kwargs.setdefault('use_task_aligned', use_task_aligned)
        model_kwargs.setdefault('use_dfl', use_dfl)
        model_kwargs.setdefault('reg_max', reg_max)
        model = NovaDet(num_classes=20, **model_kwargs)
            
    if not loaded_from_ckpt and use_coco_pretrained:
        print("🌟 Transferring COCO detection pre-trained weights into NovaDet...")
        model.load_coco_pretrained_weights()
    
    model = model.to(device)
    
    # DataLoaders
    actual_split = "clean_0712" if voc0712 else train_split
    print(f"Preparing DataLoaders (Train: {actual_split}, Eval: {eval_set})...")
    train_loader = create_train_dataloader(
        image_size=train_cfg.image_size,
        batch_size=train_cfg.batch_size,
        num_workers=num_workers,
        use_mosaic=use_mosaic,
        mosaic_prob=mosaic_prob,
        dataset_split=actual_split,
    )
    val_loader = create_val_dataloader(
        image_size=train_cfg.image_size,
        batch_size=train_cfg.batch_size,
        num_workers=num_workers,
        image_set=eval_set,
        keep_difficult=True,
    )
    
    # Train
    trainer = Trainer(model=model, train_config=train_cfg, device=device)
    train_start = time.time()
    train_metrics = trainer.train_one_run(dataloader=train_loader, time_limit=time_limit, batch_budget=batch_budget)
    train_time = time.time() - train_start
    
    # Evaluate
    print(f"\nEvaluating mAP on {eval_set} split (VOC protocol with difficult handling)...")
    eval_model = trainer.get_eval_model() if hasattr(trainer, 'get_eval_model') else model
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        centerness_power=centerness_power,
        device=device,
        use_07_metric=True,
    )
    eval_max_batches = eval_batches if (eval_batches is not None and eval_batches > 0) else None
    eval_metrics = evaluator.evaluate(eval_model, val_loader, max_batches=eval_max_batches)
    
    mAP = eval_metrics.get('mAP', 0.0)
    fps = eval_metrics.get('fps', 0.0)
    
    print("Computing true validation loss in eval mode...")
    val_loss = trainer.compute_val_loss(val_loader, max_batches=eval_max_batches)
    final_loss = val_loss
    
    # Compare with running best (or calibrated baseline floor if provided)
    prev_best_mAP = baseline_map if baseline_map is not None else get_best_map(standard_runs_only=(time_limit < 1000))
    
    # Count total experiments so far
    exp_count = 0
    if TSV_PATH.exists():
        try:
            df = pd.read_csv(TSV_PATH, sep='\t')
            exp_count = len(df)
        except Exception:
            exp_count = 0
    
    # Decision rule:
    # 1. Hard sanity check: reject degenerate / collapsed detectors
    # 2. Stage 1 pass -> optional Stage 2 verification -> KEEP
    is_baseline = (exp_count == 0)
    if mAP < map_sanity_floor and not is_baseline:
        status = "DISCARD"
        running_best = prev_best_mAP
        print(f"⚠️ MODEL COLLAPSED: mAP={mAP:.4f} < sanity floor {map_sanity_floor:.2f} -> AUTO-DISCARD")
    elif is_baseline or (mAP > prev_best_mAP):
        if two_stage and not is_baseline:
            print(f"\n{'='*70}")
            print(f"🎯 STAGE 1 PASSED: mAP={mAP:.4f} > baseline={prev_best_mAP:.4f}")
            print(f"🚀 TRIGGERING STAGE 2 VERIFICATION ({verify_time_limit}s from baseline)...")
            print(f"{'='*70}\n")
            stage2_model = NovaDet(num_classes=20, **model_kwargs).to(device)
            stage2_model.load_state_dict(ckpt['model_state_dict'], strict=False)
            stage2_train_cfg = TrainConfig(time_limit_seconds=verify_time_limit, **train_kwargs)
            stage2_trainer = Trainer(model=stage2_model, train_config=stage2_train_cfg, device=device)
            stage2_train_res = stage2_trainer.train_one_run(dataloader=train_loader, time_limit=verify_time_limit)
            stage2_eval_model = stage2_trainer.get_eval_model() if hasattr(stage2_trainer, 'get_eval_model') else stage2_model
            stage2_eval_res = evaluator.evaluate(stage2_eval_model, val_loader, max_batches=eval_batches)
            stage2_mAP = stage2_eval_res.get('mAP', 0.0)
            stage2_loss = stage2_train_res.get('final_loss', final_loss)
            print(f"\n📊 STAGE 2 VERIFICATION RESULT: mAP={stage2_mAP:.4f} (baseline: {prev_best_mAP:.4f})")
            
            if stage2_mAP >= prev_best_mAP:
                status = "KEEP"
                mAP = stage2_mAP
                final_loss = stage2_loss
                eval_model = stage2_eval_model
                running_best = mAP
                best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                if hasattr(eval_model, 'save_checkpoint'):
                    eval_model.save_checkpoint(str(best_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
                else:
                    model.save_checkpoint(str(best_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
                print(f"🌟 STAGE 2 CONFIRMED & LOCKED: mAP={mAP:.4f} (previous: {prev_best_mAP:.4f}) -> KEEP")
            else:
                status = "DISCARD"
                running_best = prev_best_mAP
                print(f"⚠️ STAGE 2 FAILED (FLUKE FILTERED): mAP={stage2_mAP:.4f} < baseline={prev_best_mAP:.4f} -> DISCARD")
        else:
            status = "KEEP"
            running_best = mAP
            best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            if hasattr(eval_model, 'save_checkpoint'):
                eval_model.save_checkpoint(str(best_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
            else:
                model.save_checkpoint(str(best_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
            if time_limit >= 1000:
                target_ckpt = CHECKPOINT_DIR / "novadet_30min_target.pt"
                if hasattr(eval_model, 'save_checkpoint'):
                    eval_model.save_checkpoint(str(target_ckpt), metrics={'mAP': mAP, 'val_loss': final_loss})
                else:
                    model.save_checkpoint(str(target_ckpt), metrics={'mAP': mAP, 'val_loss': final_loss})
            print(f"🌟 NEW BEST ACHIEVED: mAP={mAP:.4f} (previous: {prev_best_mAP:.4f}) -> KEEP")
    else:
        status = "DISCARD"
        running_best = prev_best_mAP
        print(f"❌ REGRESSION/NO GAIN: mAP={mAP:.4f} <= best={prev_best_mAP:.4f} -> DISCARD")
    
    # Always persist latest checkpoint for inspection and post-processing tuning
    latest_ckpt_path = CHECKPOINT_DIR / "novadet_latest.pt"
    if hasattr(eval_model, 'save_checkpoint'):
        eval_model.save_checkpoint(str(latest_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
    else:
        model.save_checkpoint(str(latest_ckpt_path), metrics={'mAP': mAP, 'val_loss': final_loss})
        
    commit_hash = get_current_commit()
    log_experiment(
        exp_num=exp_count,
        commit=commit_hash,
        map_val=mAP,
        val_loss=final_loss,
        fps=fps,
        status=status,
        description=description,
    )
    
    # Update progress plots (mAP and validation loss)
    plot_autoresearch_progress(
        tsv_path=str(TSV_PATH),
        output_path=str(PROGRESS_PNG),
        metric_name="mAP",
        higher_is_better=True,
    )
    plot_val_loss_progress(
        tsv_path=str(TSV_PATH),
        output_path=str(LOSS_PNG),
    )
    plot_pareto_frontier(
        tsv_path=str(TSV_PATH),
        output_path=str(PARETO_PNG),
    )
    
    # Summary Output
    print(f"\n{'='*30} SUMMARY {'='*30}")
    print(f"experiment:       #{exp_count}")
    print(f"val_mAP:          {mAP:.4f}")
    print(f"val_loss:         {final_loss:.4f}")
    print(f"training_seconds: {train_time:.1f}")
    print(f"inference_fps:    {fps:.1f}")
    print(f"status:           {status}")
    print(f"description:      {description}")
    print(f"running_best_mAP: {running_best:.4f}")
    print(f"{'='*69}\n")
    
    return {
        'experiment': exp_count,
        'mAP': mAP,
        'final_loss': final_loss,
        'fps': fps,
        'status': status,
        'running_best': running_best,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="NovaDet Autoresearch Runner")
    parser.add_argument("--desc", type=str, default="experiment", help="Description of experiment")
    parser.add_argument("--time-limit", type=int, default=300, help="Training time in seconds")
    parser.add_argument("--batches", type=int, default=None, help="Exact number of batches to train (overrides time-limit)")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of dataloader workers (default: 0)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--eval-batches", type=int, default=50, help="Number of validation batches to evaluate (0 or None for full set)")
    parser.add_argument("--fresh", action="store_true", help="Do not resume from previous best checkpoint")
    parser.add_argument("--coco", action="store_true", help="Initialize from COCO pre-trained detection weights")
    parser.add_argument("--deformable", action="store_true", help="Use deformable convs in detection head")
    parser.add_argument("--mosaic", action="store_true", help="Use Mosaic 4-image data augmentation")
    parser.add_argument("--mosaic-prob", type=float, default=0.5, help="Mosaic augmentation probability")
    parser.add_argument("--image-size", type=int, default=None, help="Input resolution (default: 512)")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--focal-alpha", type=float, default=None, help="Override focal loss alpha")
    parser.add_argument("--focal-gamma", type=float, default=None, help="Override focal loss gamma")
    parser.add_argument("--cls-weight", type=float, default=None, help="Override classification loss weight")
    parser.add_argument("--reg-weight", type=float, default=None, help="Override CIoU regression loss weight")
    parser.add_argument("--ctr-weight", type=float, default=None, help="Override centerness loss weight")
    parser.add_argument("--freeze-stages", type=int, default=None, help="Override backbone freeze stages (0=train all stages)")
    parser.add_argument("--center-sampling-radius", type=float, default=None, help="FCOS center sampling radius (e.g. 1.5)")
    parser.add_argument("--score-thresh", type=float, default=0.035, help="Detection score threshold for evaluation (default: 0.035)")
    parser.add_argument("--ctr-power", type=float, default=0.25, help="Centerness weighting power for post-processing (default: 0.25)")
    parser.add_argument("--ema", action="store_true", help="Use Exponential Moving Average (EMA) for model weights")
    parser.add_argument("--backbone", type=str, default="resnet50", help="Backbone architecture ('resnet50', 'convnext_tiny')")
    parser.add_argument("--atss", action="store_true", help="Use Adaptive Training Sample Selection (ATSS) dynamic assigner")
    parser.add_argument("--pafpn", action="store_true", help="Use PANet bottom-up path aggregation network (PAFPN)")
    parser.add_argument("--tal", action="store_true", help="Use Task-Aligned cross-gating head (TOOD / TAL)")
    parser.add_argument("--qfl", action="store_true", help="Use Quality Focal Loss (continuous centerness quality targets)")
    parser.add_argument("--backbone-lr-factor", type=float, default=None, help="Multiplier for backbone LR (e.g. 0.25)")
    parser.add_argument("--multiscale", action="store_true", help="Enable multi-scale training resolution jitter (512-608)")
    parser.add_argument("--ema-decay", type=float, default=None, help="EMA decay rate (e.g. 0.997, 0.998)")
    parser.add_argument("--nms-thresh", type=float, default=0.5, help="NMS IoU threshold for evaluation (default: 0.5)")
    parser.add_argument("--fpn-overlap", action="store_true", help="Enable overlapping multi-scale FPN level object size ranges")
    parser.add_argument("--fpn-surgical", action="store_true", help="Clean P3 + Overlapping P4/P5/P6 surgical ranges")
    parser.add_argument("--sppf", action="store_true", help="Use Spatial Pyramid Pooling - Fast (SPPF) on C5 features")
    parser.add_argument("--bifpn-skips", action="store_true", help="Use BiFPN cross-scale lateral skip connections in neck")
    parser.add_argument("--geom-centerness", action="store_true", help="Use Dual-Tower geometric centerness feature fusion in head")
    parser.add_argument("--coord-attn", action="store_true", help="Use Coordinate Attention positional encoding in MultiScaleAttention")
    parser.add_argument("--res-tower", action="store_true", help="Use Residual shortcut connection across head convolution towers")
    parser.add_argument("--strip-conv", action="store_true", help="Use Asymmetric Strip Convolution Context in MultiScaleAttention")
    parser.add_argument("--rfb", action="store_true", help="Use Receptive Field Block multi-dilation context in detection head")
    parser.add_argument("--dilated-context", action="store_true", help="Use Depthwise Dilated Pyramid (D=1,2,3) in MultiScaleAttention")
    parser.add_argument("--scale-aware", action="store_true", help="Use Scale-Aware Attention (DyHead) in MultiScaleAttention")
    parser.add_argument("--level-scales", action="store_true", help="Use learnable per-level classification and centerness scales in FCOS head")
    parser.add_argument("--struct-context", action="store_true", help="Use Unified Structural Context (multi-rate dilation + strip convs) with zero-init projection")
    parser.add_argument("--dense-head", action="store_true", help="Use Dense Inter-Tower Residual Highway connecting intermediate convs to head output")
    parser.add_argument("--ctr-modulation", action="store_true", help="Use Quality-Aware Centerness Logit Modulation in FCOS head")
    parser.add_argument("--cross-task-highway", action="store_true", help="Use Bi-directional Cross-Task Interaction Highway between cls and reg towers")
    parser.add_argument("--scale-gated-highway", action="store_true", help="Restrict Cross-Task Highway to P4-P7 (preserves P3 fine features)")
    parser.add_argument("--aniso-refine", action="store_true", help="Use Anisotropic Multi-Kernel Head Refinement (horizontal 1x5 + vertical 5x1 depthwise convs)")
    parser.add_argument("--hierarchical-dense", action="store_true", help="Use Hierarchical Multi-Stage Dense Highway (f1 3x3 + f2 5x5 -> f4 9x9) in head")
    parser.add_argument("--scale-gated-hierarchical", action="store_true", help="Restrict Hierarchical Highway early f1 features to P4-P7 (preserves P3 fine features)")
    parser.add_argument("--aniso-scale", action="store_true", help="Use Aspect-Ratio Disentangled 4D Coordinate Scale Layer (l, t, r, b) per level")
    parser.add_argument("--res-upsample", action="store_true", help="Use Residual Bilinear-Nearest Cross-Scale Blending in FPN Top-Down Pathway")
    parser.add_argument("--eiou", action="store_true", help="Use Efficient IoU (EIoU) loss decomposing width/height aspect ratios")
    parser.add_argument("--ctr-reg-weight", action="store_true", help="Weight positive sample IoU regression loss by target centerness (Tian et al., ICCV 2019)")
    parser.add_argument("--two-stage", action="store_true", help="Enable automated two-stage ratchet (auto 10-min verification on new highs)")
    parser.add_argument("--verify-time", type=int, default=600, help="Stage 2 verification training time in seconds (default: 600)")
    parser.add_argument("--sanity-floor", type=float, default=0.10, help="Hard minimum mAP sanity floor (default: 0.10)")
    parser.add_argument("--overlap-criterion", type=str, default="area", choices=["area", "centerness"], help="Target assignment overlap contention resolution ('area' or 'centerness')")
    parser.add_argument("--close-mosaic", action="store_true", help="Zero out mosaic_prob in final 15%% of training budget")
    parser.add_argument("--ctr-target-power", type=float, default=0.5, help="Exponent for target centerness computation (default: 0.5 = sqrt)")
    parser.add_argument("--eval-set", type=str, default="val", choices=["val", "test"], help="Dataset split for evaluation ('val' or 'test')")
    parser.add_argument("--train-split", type=str, default="2007_train", choices=["2007_train", "2007_trainval", "0712_trainval", "clean_0712"], help="Training data split ('2007_train', '2007_trainval', 'clean_0712')")
    parser.add_argument("--voc0712", action="store_true", help="Shortcut to train on clean VOC07+12 combined train set (14,041 images)")
    parser.add_argument("--dfl", action="store_true", help="Use Distribution Focal Loss (DFL) with general distribution regression (Li et al., 2020)")
    parser.add_argument("--baseline-map", type=float, default=None, help="Explicit baseline reference floor for KEEP/DISCARD decision")
    args = parser.parse_args()
    
    train_kwargs = {}
    if args.ctr_target_power != 0.5:
        train_kwargs['centerness_target_power'] = args.ctr_target_power
    if args.overlap_criterion != 'area':
        train_kwargs['overlap_criterion'] = args.overlap_criterion
    if args.close_mosaic:
        train_kwargs['close_mosaic'] = True
    if args.ctr_reg_weight:
        train_kwargs['use_ctr_reg_weight'] = True
    if args.eiou:
        train_kwargs['reg_loss_type'] = 'eiou'
    if args.fpn_surgical:
        train_kwargs['object_sizes_of_interest'] = [
            [-1, 64],
            [64, 144],
            [120, 288],
            [240, 512],
            [480, 100000],
        ]
    elif args.fpn_overlap:
        train_kwargs['object_sizes_of_interest'] = [
            [-1, 72],
            [56, 144],
            [112, 288],
            [224, 512],
            [448, 100000],
        ]
    if args.qfl:
        train_kwargs['use_quality_focal'] = True
    if args.ema_decay is not None:
        train_kwargs['ema_decay'] = args.ema_decay
    if args.backbone_lr_factor is not None:
        train_kwargs['backbone_lr_factor'] = args.backbone_lr_factor
    if args.image_size is not None:
        train_kwargs['image_size'] = args.image_size
    if args.focal_alpha is not None:
        train_kwargs['focal_alpha'] = args.focal_alpha
    if args.focal_gamma is not None:
        train_kwargs['focal_gamma'] = args.focal_gamma
    if args.cls_weight is not None:
        train_kwargs['cls_weight'] = args.cls_weight
    if args.reg_weight is not None:
        train_kwargs['reg_weight'] = args.reg_weight
    if args.ctr_weight is not None:
        train_kwargs['ctr_weight'] = args.ctr_weight
    if args.center_sampling_radius is not None:
        train_kwargs['center_sampling_radius'] = args.center_sampling_radius
    if args.ema:
        train_kwargs['use_ema'] = True
    if args.atss:
        train_kwargs['use_atss'] = True
    if args.multiscale:
        train_kwargs['multiscale_training'] = True
        
    model_kwargs = {
        'backbone_type': args.backbone,
    }
    if args.freeze_stages is not None:
        model_kwargs['freeze_backbone_stages'] = args.freeze_stages
    if args.pafpn:
        model_kwargs['use_pafpn'] = True
    if args.tal:
        train_kwargs['use_tal'] = True
        train_kwargs['ctr_weight'] = 0.0
        train_kwargs['use_quality_focal'] = True
        model_kwargs['use_task_aligned'] = True
    if args.sppf:
        model_kwargs['use_sppf'] = True
    if args.bifpn_skips:
        model_kwargs['use_bifpn_skips'] = True
    if args.geom_centerness:
        model_kwargs['use_geom_centerness'] = True
    if args.coord_attn:
        model_kwargs['use_coord_attn'] = True
    if args.res_tower:
        model_kwargs['use_residual_tower'] = True
    if args.strip_conv:
        model_kwargs['use_strip_conv'] = True
    if args.rfb:
        model_kwargs['use_rfb'] = True
    if args.dilated_context:
        model_kwargs['use_dilated_context'] = True
    if args.scale_aware:
        model_kwargs['use_scale_aware'] = True
    if args.level_scales:
        model_kwargs['use_level_scales'] = True
    if args.struct_context:
        model_kwargs['use_struct_context'] = True
    if args.dense_head:
        model_kwargs['use_dense_head'] = True
    if args.ctr_modulation:
        model_kwargs['use_ctr_modulation'] = True
    if args.cross_task_highway:
        model_kwargs['use_cross_task_highway'] = True
    if args.scale_gated_highway:
        model_kwargs['scale_gated_highway'] = True
    if args.aniso_refine:
        model_kwargs['use_aniso_refine'] = True
    if args.hierarchical_dense:
        model_kwargs['use_hierarchical_dense'] = True
    if args.scale_gated_hierarchical:
        model_kwargs['scale_gated_hierarchical'] = True
    if args.aniso_scale:
        model_kwargs['use_aniso_scale'] = True
    if args.res_upsample:
        model_kwargs['use_res_upsample'] = True
    if args.dfl:
        model_kwargs['use_dfl'] = True
        
    run_experiment(
        description=args.desc,
        time_limit=args.time_limit,
        batch_budget=args.batches,
        num_workers=args.num_workers,
        seed=args.seed,
        eval_batches=args.eval_batches,
        resume_from_best=not args.fresh,
        use_coco_pretrained=args.coco,
        use_deformable=args.deformable,
        use_pafpn=args.pafpn,
        use_task_aligned=args.tal,
        use_sppf=args.sppf,
        use_bifpn_skips=args.bifpn_skips,
        use_geom_centerness=args.geom_centerness,
        use_coord_attn=args.coord_attn,
        use_residual_tower=args.res_tower,
        use_strip_conv=args.strip_conv,
        use_rfb=args.rfb,
        use_dilated_context=args.dilated_context,
        use_scale_aware=args.scale_aware,
        use_level_scales=args.level_scales,
        use_struct_context=args.struct_context,
        use_dense_head=args.dense_head,
        use_ctr_modulation=args.ctr_modulation,
        use_cross_task_highway=args.cross_task_highway,
        scale_gated_highway=args.scale_gated_highway,
        use_aniso_refine=args.aniso_refine,
        use_hierarchical_dense=args.hierarchical_dense,
        scale_gated_hierarchical=args.scale_gated_hierarchical,
        use_aniso_scale=args.aniso_scale,
        use_res_upsample=args.res_upsample,
        use_dfl=args.dfl,
        use_mosaic=args.mosaic,
        mosaic_prob=args.mosaic_prob,
        two_stage=args.two_stage,
        verify_time_limit=args.verify_time,
        map_sanity_floor=args.sanity_floor,
        score_threshold=args.score_thresh,
        nms_threshold=args.nms_thresh,
        centerness_power=0.0 if args.tal and args.ctr_power == 0.25 else args.ctr_power,
        lr=args.lr,
        batch_size=args.batch_size,
        model_config_kwargs=model_kwargs if model_kwargs else None,
        train_config_kwargs=train_kwargs if train_kwargs else None,
        train_split=args.train_split,
        eval_set=args.eval_set,
        voc0712=args.voc0712,
        baseline_map=args.baseline_map,
    )

