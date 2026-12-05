#!/usr/bin/env python3
"""
NovaDet Multi-Pass Overnight Training Pipeline.

Trains on clean combined dataset (VOC2007 train + VOC2012 trainval = 14,041 images)
and validates on uncontaminated development set (VOC2007 val = 2,510 images)
after each full pass over the dataset.
"""

import sys
import time
import json
import math
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from novadet.model import NovaDet
from novadet.data.dataloader import create_train_dataloader, create_val_dataloader
from novadet.engine.trainer import (
    Trainer,
    ModelEMA,
    TaskAlignedAssigner,
    generate_points,
    decode_boxes,
    compute_iou_boxes,
)
from novadet.engine.evaluator import Evaluator
from config import TrainConfig, ModelConfig, get_device, CHECKPOINT_DIR

def run_overnight_training(
    num_passes: int = 8,
    lr: float = 3e-5,
    backbone_lr_factor: float = 0.25,
    batch_size: int = 4,
    image_size: int = 576,
    multiscale: bool = True,
    use_mosaic: bool = True,
    mosaic_prob: float = 0.4,
    use_copy_paste: bool = False,
    copy_paste_prob: float = 0.4,
    use_repeat_factor_sampler: bool = True,
    rfs_threshold: float = 0.10,
    use_ema: bool = True,
    ema_decay: float = 0.9998,
    close_mosaic_last_epochs: int = 2,
    resume_ckpt: str = "checkpoints/novadet_best.pt",
    seed: int = 42,
    max_batches_per_pass: int = None,
    enable_c2_bridge: bool = False,
    use_struct_context: bool = False,
    use_ctr_modulation: bool = False,
    tal_scale_aware: bool = False,
    freeze_backbone_stages: int = 1,
    backbone_type: str = "resnet50",
    pretrained_source: str = "coco_v2",
    fpn_channels: int = 256,
    head_convs: int = 4,
    init_head_from: str = None,
    ckpt_prefix: str = None,
    teacher_cache_path: str = None,
    kd_cls_weight: float = 0.5,
    kd_reg_weight: float = 0.25,
):
    device = torch.device(get_device())
    if ckpt_prefix is None:
        if backbone_type in ("mobilenet_v3_large", "mobilenetv3", "nano"):
            ckpt_prefix = "novadet_nano"
        elif backbone_type == "convnext_tiny":
            ckpt_prefix = "novadet_base"
        elif backbone_type == "resnet101" or pretrained_source in ("maskrcnn_coco_v2", "maskrcnn_v2"):
            ckpt_prefix = "novadet_pro"
        else:
            ckpt_prefix = "novadet_v2"
    print(f"\n{'='*70}")
    print(f"🌙 NOVADET OVERNIGHT TRAINING PIPELINE (SLIM + RFS + EMA)")
    print(f"Device: {device} | Total Passes: {num_passes} | Base LR: {lr:.2e} (Backbone: {lr*backbone_lr_factor:.2e})")
    print(f"Backbone: {backbone_type} (source={pretrained_source}, freeze_stages={freeze_backbone_stages}) | Ckpt Prefix: {ckpt_prefix}")
    print(f"Batch Size: {batch_size} | Base Image Size: {image_size} | Seed: {seed}")
    print(
        f"Data: Mosaic (p={mosaic_prob if use_mosaic else 0.0}) | "
        f"RFS (enabled={use_repeat_factor_sampler}, t={rfs_threshold}) | "
        f"Copy-Paste (p={copy_paste_prob if use_copy_paste else 0.0}) | "
        f"EMA (enabled={use_ema}, decay={ema_decay})"
    )
    print(
        f"Arch Flags: struct_context={use_struct_context} | "
        f"ctr_modulation={use_ctr_modulation} | c2_bridge={enable_c2_bridge}"
    )
    if teacher_cache_path:
        print(f"🔥 Distillation: ENABLED from {teacher_cache_path} (kd_cls={kd_cls_weight}, kd_reg={kd_reg_weight})")
    if tal_scale_aware:
        print("Loss Assign: Scale-Aware TAL ENABLED (beta=3.5 on small objects, beta=6.0 on large)")
    print(f"{'='*70}\n")
    
    # Set seed
    torch.manual_seed(seed)
    random.seed(seed)
    
    # 1. Load Model
    ckpt_path = Path(resume_ckpt) if resume_ckpt else None
    if init_head_from and Path(init_head_from).exists():
        print(f"✨ Instantiating NovaDet ({backbone_type}, source={pretrained_source}) and transferring neck/head from {init_head_from}...")
        model = NovaDet(
            num_classes=20,
            backbone_type=backbone_type,
            pretrained_backbone=True,
            pretrained_source=pretrained_source,
            use_pafpn=True,
            use_task_aligned=True,
            use_sppf=True,
            use_bifpn_skips=True,
            use_coord_attn=True,
            use_struct_context=use_struct_context,
            use_dense_head=True,
            use_ctr_modulation=use_ctr_modulation,
            use_aniso_scale=True,
            use_c2_bridge=enable_c2_bridge,
            freeze_backbone_stages=freeze_backbone_stages,
        ).to(device)
        model.load_head_from_checkpoint(init_head_from)
        start_pass = 0
        best_dev_map = 0.0
    elif ckpt_path and ckpt_path.exists():
        print(f"📦 Resuming/initializing from checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        ckpt_backbone = ckpt.get('backbone_type', 'resnet50')
        
        if ckpt_backbone == backbone_type:
            # Same backbone architecture
            if enable_c2_bridge and not ckpt.get('use_c2_bridge', False):
                print(f"✨ Instantiating NovaDet ({backbone_type}) with C2 -> P3 Feature Bridge (warm-starting from champion)...")
                model = NovaDet(
                    num_classes=20,
                    backbone_type=backbone_type,
                    pretrained_backbone=False,
                    use_pafpn=True,
                    use_task_aligned=True,
                    use_sppf=True,
                    use_bifpn_skips=True,
                    use_coord_attn=True,
                    use_struct_context=use_struct_context,
                    use_dense_head=True,
                    use_ctr_modulation=use_ctr_modulation,
                    use_aniso_scale=True,
                    use_c2_bridge=True,
                    freeze_backbone_stages=freeze_backbone_stages,
                ).to(device)
                model.load_state_dict(ckpt['model_state_dict'], strict=False)
                ckpt_meta = ckpt
            else:
                model, ckpt_meta = NovaDet.load_checkpoint(str(ckpt_path), device=device)
                if freeze_backbone_stages == 0:
                    for p in model.backbone.parameters():
                        p.requires_grad = True
                    print("🔓 Unfroze all backbone stages for end-to-end precision adaptation.")
            start_pass = ckpt_meta.get('metrics', {}).get('pass', ckpt_meta.get('epoch', 0))
            best_dev_map = ckpt_meta.get('metrics', {}).get('mAP', 0.8300 if backbone_type == 'convnext_tiny' else 0.8355)
        else:
            # Cross-backbone transfer (e.g., resnet50 -> convnext_tiny)
            print(f"🔄 Cross-backbone initialization: from {ckpt_backbone} to {backbone_type}...")
            model = NovaDet(
                num_classes=20,
                backbone_type=backbone_type,
                pretrained_backbone=True,
                pretrained_source=pretrained_source,
                use_pafpn=True,
                use_task_aligned=True,
                use_sppf=True,
                use_bifpn_skips=True,
                use_coord_attn=True,
                use_struct_context=use_struct_context,
                use_dense_head=True,
                use_ctr_modulation=use_ctr_modulation,
                use_aniso_scale=True,
                use_c2_bridge=enable_c2_bridge,
                freeze_backbone_stages=freeze_backbone_stages,
            ).to(device)
            model.load_head_from_checkpoint(str(ckpt_path))
            start_pass = 0
            best_dev_map = 0.0
    else:
        print(f"⚠️ Initializing fresh NovaDet with backbone {backbone_type} (source={pretrained_source}, fpn={fpn_channels}, convs={head_convs})...")
        model = NovaDet(
            num_classes=20,
            backbone_type=backbone_type,
            pretrained_backbone=True,
            pretrained_source=pretrained_source,
            fpn_channels=fpn_channels,
            head_convs=head_convs,
            use_pafpn=True,
            use_task_aligned=True,
            use_sppf=True,
            use_bifpn_skips=True,
            use_coord_attn=True,
            use_struct_context=use_struct_context,
            use_dense_head=True,
            use_ctr_modulation=use_ctr_modulation,
            use_aniso_scale=True,
            use_c2_bridge=enable_c2_bridge,
            freeze_backbone_stages=freeze_backbone_stages,
        ).to(device)
        start_pass = 0
        best_dev_map = 0.0
        
    print(f"Starting at Pass {start_pass + 1}/{start_pass + num_passes} (Current Best Dev mAP: {best_dev_map:.4f})")
    
    # 2. Setup DataLoaders
    print("Preparing clean training dataloader (14,041 base images)...")
    train_loader = create_train_dataloader(
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0, # zero workers for safe & fast MPS loading
        use_mosaic=use_mosaic,
        mosaic_prob=mosaic_prob,
        use_copy_paste=use_copy_paste,
        copy_paste_prob=copy_paste_prob,
        use_repeat_factor_sampler=use_repeat_factor_sampler,
        rfs_threshold=rfs_threshold,
        seed=seed,
        dataset_split="clean_0712",
        teacher_cache_path=teacher_cache_path,
    )
    batches_per_pass = len(train_loader)
    print(f"Clean train loader: {len(train_loader.dataset)} base images across {batches_per_pass} sampled batches")
    
    print("Preparing clean dev dataloader (2,510 images)...")
    val_loader = create_val_dataloader(
        image_size=image_size,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )
    
    # 3. Setup Trainer
    train_cfg = TrainConfig(
        learning_rate=lr,
        backbone_lr_factor=backbone_lr_factor,
        batch_size=batch_size,
        image_size=image_size,
        use_tal=True,
        tal_scale_aware=tal_scale_aware,
        tal_beta_small=3.5,
        ctr_weight=0.0,
        use_quality_focal=True,
        multiscale_training=multiscale,
    )
    trainer = Trainer(model=model, train_config=train_cfg, device=device)
    ema = ModelEMA(model, decay=ema_decay) if use_ema else None
    
    # Optional Cross-Basin Distillation Loss
    if teacher_cache_path:
        from novadet.losses import CrossBasinDistillationLoss
        kd_loss_fn = CrossBasinDistillationLoss(
            num_classes=20,
            cls_weight=kd_cls_weight,
            reg_weight=kd_reg_weight,
        )
    else:
        kd_loss_fn = None
    
    # Evaluator for dev set
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )
    
    # Total steps across requested passes
    total_passes = start_pass + num_passes
    total_steps = num_passes * batches_per_pass
    warmup_steps = min(200, int(total_steps * 0.03))
    
    def lr_schedule(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(progress, 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_schedule)
    
    global_step = 0
    history_file = f"{ckpt_prefix}_training_history.json" if ckpt_prefix != "novadet" else "overnight_training_history.json"
    history_log = []
    if Path(history_file).exists():
        try:
            with open(history_file, "r") as f:
                history_log = json.load(f)
        except Exception:
            history_log = []
    
    for current_pass in range(start_pass + 1, total_passes + 1):
        pass_start_time = time.time()
        print(f"\n{'='*70}")
        print(f"▶ STARTING PASS {current_pass}/{total_passes} ({batches_per_pass} batches)")
        print(f"{'='*70}")
        
        # Check close mosaic for tail passes
        if current_pass > (total_passes - close_mosaic_last_epochs):
            if hasattr(train_loader.dataset, 'mosaic_prob'):
                train_loader.dataset.mosaic_prob = 0.0
                print(f"🎯 [Tail Fine-Tuning] Pass {current_pass} > {total_passes - close_mosaic_last_epochs}: Mosaic shut off (prob=0.0)")
                
        model.train()
        pass_losses = []
        last_log_time = time.time()
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            
            # Multi-scale training jitter: randomly sample resolution centered around image_size every 8 batches
            if multiscale and batch_idx % 8 == 0:
                cur_sz = random.choice([max(320, image_size + d) for d in (-64, -32, 0, 32, 64)])
            else:
                cur_sz = getattr(trainer, 'cur_sz', image_size)
            trainer.cur_sz = cur_sz
            
            if cur_sz != images.shape[2]:
                scale_factor = float(cur_sz) / float(images.shape[2])
                images = F.interpolate(images, size=(cur_sz, cur_sz), mode='bilinear', align_corners=False)
                for t in targets:
                    if t['boxes'].shape[0] > 0:
                        t['boxes'] = t['boxes'] * scale_factor
                    if 'teacher_boxes' in t and t['teacher_boxes'].shape[0] > 0:
                        t['teacher_boxes'] = t['teacher_boxes'] * scale_factor
            
            predictions = model(images)
            feature_sizes = [(p.shape[2], p.shape[3]) for p in predictions['cls_logits']]
            points_per_level = generate_points(feature_sizes, [8, 16, 32, 64, 128], device)
            all_points = torch.cat(points_per_level, dim=0)
            
            total_batch_loss = torch.tensor(0.0, device=device)
            loss_components = {'cls': 0.0, 'reg': 0.0}
            
            for img_idx in range(images.shape[0]):
                gt_boxes = targets[img_idx]['boxes'].to(device)
                gt_labels = targets[img_idx]['labels'].to(device)
                
                cls_logits = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, p.shape[1]) for p in predictions['cls_logits']], dim=0)
                bbox_pred = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, 4) for p in predictions['bbox_pred']], dim=0)
                centerness = torch.cat([p[img_idx].permute(1, 2, 0).reshape(-1, 1) for p in predictions['centerness']], dim=0)
                pred_boxes = decode_boxes(all_points, bbox_pred)
                
                target_scores, target_boxes, pos_mask = trainer.target_assigner.assign(
                    cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, gt_boxes, gt_labels
                )
                
                loss_dict = trainer.criterion(
                    cls_logits, pred_boxes, centerness,
                    target_scores, target_boxes, None
                )
                
                # Cross-basin distillation loss
                if kd_loss_fn is not None and 'teacher_boxes' in targets[img_idx]:
                    t_boxes = targets[img_idx]['teacher_boxes'].to(device)
                    t_scores = targets[img_idx]['teacher_scores'].to(device)
                    t_labels = targets[img_idx]['teacher_labels'].to(device)
                    
                    if t_boxes.shape[0] > 0:
                        _, assigned_t_boxes, kd_fg_mask = trainer.target_assigner.assign(
                            cls_logits.sigmoid().detach(), pred_boxes.detach(), all_points, t_boxes, t_labels
                        )
                        if kd_fg_mask.sum() > 0:
                            diff = (assigned_t_boxes[kd_fg_mask].unsqueeze(1) - t_boxes.unsqueeze(0)).abs().sum(dim=-1)
                            best_t_idx = diff.argmin(dim=-1)
                            assigned_t_scores = torch.zeros(cls_logits.shape[0], device=device)
                            assigned_t_labels = torch.zeros(cls_logits.shape[0], dtype=torch.long, device=device)
                            assigned_t_scores[kd_fg_mask] = t_scores[best_t_idx]
                            assigned_t_labels[kd_fg_mask] = (t_labels[best_t_idx] - 1).clamp(min=0)
                            
                            kd_dict = kd_loss_fn(
                                pred_logits=cls_logits,
                                pred_bboxes=pred_boxes,
                                assigned_teacher_boxes=assigned_t_boxes,
                                assigned_teacher_scores=assigned_t_scores,
                                assigned_teacher_labels=assigned_t_labels,
                                fg_mask=kd_fg_mask,
                            )
                            loss_dict['total'] = loss_dict['total'] + kd_dict['total']
                            if 'kd' not in loss_components:
                                loss_components['kd'] = 0.0
                            loss_components['kd'] += kd_dict['total'].item() / images.shape[0]
                
                total_batch_loss = total_batch_loss + loss_dict['total'] / images.shape[0]
                loss_components['cls'] += loss_dict['cls'].item() / images.shape[0]
                loss_components['reg'] += loss_dict['reg'].item() / images.shape[0]
                
            if not torch.isfinite(total_batch_loss):
                print(f"⚠️ Warning: Non-finite loss at batch {batch_idx+1}, skipping step.")
                trainer.optimizer.zero_grad()
                continue
                
            trainer.optimizer.zero_grad()
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            trainer.optimizer.step()
            trainer.scheduler.step()
            if ema is not None:
                ema.update(model)
            
            global_step += 1
            loss_val = total_batch_loss.item()
            pass_losses.append(loss_val)
            
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == batches_per_pass:
                interval = time.time() - last_log_time
                s_per_b = interval / 50 if (batch_idx + 1) % 50 == 0 else (interval / max(1, (batch_idx + 1) % 50))
                last_log_time = time.time()
                cur_lr = trainer.optimizer.param_groups[0]['lr']
                kd_info = f" | kd: {loss_components.get('kd', 0.0):.4f}" if kd_loss_fn else ""
                print(f"  [Pass {current_pass:2d} | {s_per_b:.3f}s/b] Batch {batch_idx+1:4d}/{batches_per_pass} | lr: {cur_lr:.2e} | loss: {loss_val:.4f} | cls: {loss_components['cls']:.4f} | reg: {loss_components['reg']:.4f}{kd_info}")
                
            if device.type == 'mps' and (batch_idx + 1) % 100 == 0:
                torch.mps.empty_cache()
                
            if max_batches_per_pass is not None and (batch_idx + 1) >= max_batches_per_pass:
                print(f"  Reached test limit ({max_batches_per_pass} batches), finishing pass.")
                break
                
        pass_duration = time.time() - pass_start_time
        avg_pass_loss = sum(pass_losses) / len(pass_losses)
        print(f"\n🏁 Finished Pass {current_pass} in {pass_duration/60:.1f} min (Avg Loss: {avg_pass_loss:.4f})")
        
        # Evaluate clean dev set (both raw and EMA if enabled)
        print(f"\n📊 Evaluating Clean Dev Set (VOC2007 val, 2,510 images)...")
        model.eval()
        t_eval = time.time()
        dev_res = evaluator.evaluate(model, val_loader, max_batches=2 if max_batches_per_pass else None)
        eval_time = time.time() - t_eval
        raw_map = dev_res['mAP_11point']
        raw_cont = dev_res['mAP_continuous']
        print(f"⭐ Pass {current_pass} [Raw] Dev 11-point mAP = {raw_map:.4f} (Cont: {raw_cont:.4f}) | FPS = {dev_res['fps']:.2f} ({eval_time:.1f}s)")

        eval_model_to_save = model
        dev_map = raw_map
        dev_cont = raw_cont
        ema_map = None
        if ema is not None:
            ema_res = evaluator.evaluate(ema.ema, val_loader, max_batches=2 if max_batches_per_pass else None)
            ema_map = ema_res['mAP_11point']
            ema_cont = ema_res['mAP_continuous']
            print(f"⭐ Pass {current_pass} [EMA] Dev 11-point mAP = {ema_map:.4f} (Cont: {ema_cont:.4f})")
            if ema_map >= raw_map:
                eval_model_to_save = ema.ema
                dev_map = ema_map
                dev_cont = ema_cont

        # Save per-pass and champion checkpoints only on full passes (never on --test-run)
        is_new_best = (max_batches_per_pass is None) and (dev_map > best_dev_map)
        if max_batches_per_pass is None:
            pass_ckpt_path = CHECKPOINT_DIR / f"{ckpt_prefix}_pass_{current_pass}.pt"
            eval_model_to_save.save_checkpoint(
                str(pass_ckpt_path),
                metrics={'pass': current_pass, 'loss': avg_pass_loss, 'mAP': dev_map, 'raw_mAP': raw_map, 'ema_mAP': ema_map},
            )
            if is_new_best:
                best_dev_map = dev_map
                best_ckpt = CHECKPOINT_DIR / f"{ckpt_prefix}_best.pt"
                eval_model_to_save.save_checkpoint(
                    str(best_ckpt),
                    metrics={'mAP': dev_map, 'epoch': current_pass, 'pass': current_pass, 'val_loss': avg_pass_loss},
                )
                print(f"🏆 NEW CHAMPION CHECKPOINT SAVED: {best_dev_map:.4f} mAP -> {best_ckpt}")
            
        history_entry = {
            'pass': current_pass,
            'avg_loss': avg_pass_loss,
            'dev_mAP_11point': dev_map,
            'dev_mAP_raw': raw_map,
            'dev_mAP_ema': ema_map,
            'dev_mAP_continuous': dev_cont,
            'fps': dev_res['fps'],
            'pass_duration_min': pass_duration / 60,
            'is_best': is_new_best,
        }
        if max_batches_per_pass is None:
            history_file = f"{ckpt_prefix}_training_history.json" if ckpt_prefix != "novadet" else "overnight_training_history.json"
            history_log.append(history_entry)
            with open(history_file, "w") as f:
                json.dump(history_log, f, indent=2)
            
        if device.type == 'mps':
            torch.mps.empty_cache()
            
    print(f"\n🎉 ALL {num_passes} PASSES COMPLETE! Highest Dev mAP: {best_dev_map:.4f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="NovaDet Overnight Training Pipeline")
    parser.add_argument('--passes', type=int, default=8, help='Number of full passes over dataset (default: 8)')
    parser.add_argument('--lr', type=float, default=3e-5, help='Base learning rate (default: 3e-5)')
    parser.add_argument('--backbone-lr-factor', type=float, default=0.25, help='Backbone LR multiplier (default: 0.25)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size (default: 4)')
    parser.add_argument('--image-size', type=int, default=576, help='Base input resolution (default: 576)')
    parser.add_argument('--no-mosaic', action='store_true', help='Disable Mosaic augmentation completely')
    parser.add_argument('--close-mosaic-epochs', type=int, default=0, help='Number of final passes to disable mosaic (default: 0)')
    parser.add_argument('--use-copy-paste', action='store_true', help='Enable occlusion-safe rare-class copy-paste')
    parser.add_argument('--copy-paste-prob', type=float, default=0.4, help='Probability of applying copy-paste (default: 0.4)')
    parser.add_argument('--no-rfs', action='store_true', help='Disable LVIS Repeat-Factor Sampling')
    parser.add_argument('--rfs-threshold', type=float, default=0.10, help='Repeat-Factor Sampler threshold t (default: 0.10)')
    parser.add_argument('--no-ema', action='store_true', help='Disable ModelEMA weight averaging')
    parser.add_argument('--ema-decay', type=float, default=0.9998, help='ModelEMA decay factor (default: 0.9998)')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint path to resume from')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--test-run', action='store_true', help='Test run: 1 pass with only 5 batches')
    parser.add_argument('--c2-bridge', action='store_true', help='Enable C2 -> P3 Feature Bridge')
    parser.add_argument('--struct-context', action='store_true', help='Enable UnifiedStructuralContext')
    parser.add_argument('--ctr-modulation', action='store_true', help='Enable CenternessLogitModulator')
    parser.add_argument('--scale-aware-tal', action='store_true', help='Enable Scale-Aware TAL (beta=3.5 for small GT boxes)')
    parser.add_argument('--freeze-backbone-stages', type=int, default=1, help='Number of backbone stages to freeze (0-2, default: 1)')
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['resnet50', 'resnet101', 'convnext_tiny', 'mobilenet_v3_large'], help='Backbone architecture (default: resnet50)')
    parser.add_argument('--pretrained-source', type=str, default='coco_v2', choices=['coco_v2', 'maskrcnn_coco_v2', 'imagenet'], help='Pretrained weights source (default: coco_v2)')
    parser.add_argument('--fpn-channels', type=int, default=256, help='FPN & head channel width (default: 256, Nano: 128)')
    parser.add_argument('--head-convs', type=int, default=4, help='Number of conv layers per head tower (default: 4, Nano: 2)')
    parser.add_argument('--no-multiscale', action='store_true', help='Disable multi-scale spatial jitter')
    parser.add_argument('--init-head-from', type=str, default=None, help='Transfer neck/head weights from specified checkpoint')
    parser.add_argument('--ckpt-prefix', type=str, default=None, help='Checkpoint and history filename prefix (default: auto)')
    parser.add_argument('--teacher-cache', type=str, default=None, help='Path to offline teacher pseudo-labels JSON')
    parser.add_argument('--kd-cls-weight', type=float, default=0.5, help='Distillation classification loss weight (default: 0.5)')
    parser.add_argument('--kd-reg-weight', type=float, default=0.25, help='Distillation regression loss weight (default: 0.25)')
    args = parser.parse_args()

    run_overnight_training(
        num_passes=1 if args.test_run else args.passes,
        lr=args.lr,
        backbone_lr_factor=args.backbone_lr_factor,
        batch_size=args.batch_size,
        image_size=args.image_size,
        use_mosaic=not args.no_mosaic,
        close_mosaic_last_epochs=args.close_mosaic_epochs,
        use_copy_paste=args.use_copy_paste,
        copy_paste_prob=args.copy_paste_prob,
        use_repeat_factor_sampler=not args.no_rfs,
        rfs_threshold=args.rfs_threshold,
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
        resume_ckpt=args.resume,
        seed=args.seed,
        max_batches_per_pass=5 if args.test_run else None,
        enable_c2_bridge=args.c2_bridge,
        use_struct_context=args.struct_context,
        use_ctr_modulation=args.ctr_modulation,
        tal_scale_aware=args.scale_aware_tal,
        freeze_backbone_stages=args.freeze_backbone_stages,
        backbone_type=args.backbone,
        pretrained_source=args.pretrained_source,
        fpn_channels=args.fpn_channels,
        head_convs=args.head_convs,
        multiscale=not args.no_multiscale,
        init_head_from=args.init_head_from,
        ckpt_prefix=args.ckpt_prefix,
        teacher_cache_path=args.teacher_cache,
        kd_cls_weight=args.kd_cls_weight,
        kd_reg_weight=args.kd_reg_weight,
    )
