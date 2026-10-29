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
from novadet.engine.trainer import Trainer, TaskAlignedAssigner, generate_points, decode_boxes, compute_iou_boxes
from novadet.engine.evaluator import Evaluator
from config import TrainConfig, ModelConfig, get_device, CHECKPOINT_DIR

def run_overnight_training(
    num_passes: int = 12,
    lr: float = 4e-5,
    backbone_lr_factor: float = 0.25,
    batch_size: int = 4,
    image_size: int = 576,
    multiscale: bool = True,
    use_mosaic: bool = True,
    mosaic_prob: float = 0.5,
    use_copy_paste: bool = True,
    copy_paste_prob: float = 0.4,
    close_mosaic_last_epochs: int = 2,
    resume_ckpt: str = "checkpoints/novadet_best.pt",
    seed: int = 42,
    max_batches_per_pass: int = None,
    enable_c2_bridge: bool = False,
    tal_scale_aware: bool = False,
    freeze_backbone_stages: int = 1,
):
    device = torch.device(get_device())
    print(f"\n{'='*70}")
    print(f"🌙 NOVADET OVERNIGHT TRAINING PIPELINE (PHASE 2 DATA-AUGMENTED)")
    print(f"Device: {device} | Total Passes: {num_passes} | Base LR: {lr:.2e} (Backbone: {lr*backbone_lr_factor:.2e})")
    print(f"Batch Size: {batch_size} | Base Image Size: {image_size} | Seed: {seed}")
    print(f"Augmentations: Mosaic (p={mosaic_prob}) | Copy-Paste (p={copy_paste_prob if use_copy_paste else 0.0})")
    if enable_c2_bridge:
        print("Architecture: C2 -> P3 Feature Bridge ENABLED (+2.2ms latency, small object recovery)")
    if tal_scale_aware:
        print("Loss Assign: Scale-Aware TAL ENABLED (beta=3.5 on small objects, beta=6.0 on large)")
    print(f"{'='*70}\n")
    
    # Set seed
    torch.manual_seed(seed)
    random.seed(seed)
    
    # 1. Load Model
    ckpt_path = Path(resume_ckpt)
    if ckpt_path.exists():
        print(f"📦 Resuming from champion checkpoint: {ckpt_path}")
        if enable_c2_bridge:
            print("✨ Instantiating NovaDet with C2 -> P3 Feature Bridge (warm-starting from champion)...")
            ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            model = NovaDet(
                num_classes=20,
                backbone_type="resnet50",
                pretrained_backbone=False,
                use_pafpn=True,
                use_task_aligned=True,
                use_sppf=True,
                use_bifpn_skips=True,
                use_coord_attn=True,
                use_struct_context=True,
                use_dense_head=True,
                use_ctr_modulation=True,
                use_aniso_scale=True,
                use_c2_bridge=True,
                freeze_backbone_stages=freeze_backbone_stages,
            ).to(device)
            model.load_state_dict(ckpt['model_state_dict'], strict=False)
            ckpt_meta = ckpt
        else:
            model, ckpt_meta = NovaDet.load_checkpoint(str(ckpt_path), device=device)
        start_pass = ckpt_meta.get('metrics', {}).get('pass', ckpt_meta.get('epoch', 0))
        best_dev_map = ckpt_meta.get('metrics', {}).get('mAP', 0.8355)
    else:
        print(f"⚠️ Checkpoint {ckpt_path} not found, initializing fresh NovaDet with TAL...")
        model = NovaDet(
            num_classes=20,
            backbone_type="resnet50",
            pretrained_backbone=True,
            use_pafpn=True,
            use_task_aligned=True,
            use_sppf=True,
            use_bifpn_skips=True,
            use_coord_attn=True,
            use_struct_context=True,
            use_dense_head=True,
            use_ctr_modulation=True,
            use_aniso_scale=True,
            use_c2_bridge=enable_c2_bridge,
        ).to(device)
        start_pass = 0
        best_dev_map = 0.0
        
    print(f"Starting at Pass {start_pass + 1}/{start_pass + num_passes} (Current Best Dev mAP: {best_dev_map:.4f})")
    
    # 2. Setup DataLoaders
    print("Preparing clean training dataloader (14,041 images)...")
    train_loader = create_train_dataloader(
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0, # zero workers for safe & fast MPS loading
        use_mosaic=use_mosaic,
        mosaic_prob=mosaic_prob,
        use_copy_paste=use_copy_paste,
        copy_paste_prob=copy_paste_prob,
        dataset_split="clean_0712",
    )
    batches_per_pass = len(train_loader) # ~3,510 batches
    print(f"Clean train loader: {len(train_loader.dataset)} images across {batches_per_pass} batches")
    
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
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
        
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_schedule)
    
    global_step = 0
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
            step_start = time.time()
            images = images.to(device)
            
            # Multi-scale training jitter: randomly sample resolution every 8 batches
            if multiscale and batch_idx % 8 == 0:
                cur_sz = random.choice([512, 544, 576, 608, 640])
            else:
                cur_sz = getattr(trainer, 'cur_sz', image_size)
            trainer.cur_sz = cur_sz
            
            if cur_sz != images.shape[2]:
                scale_factor = float(cur_sz) / float(images.shape[2])
                images = F.interpolate(images, size=(cur_sz, cur_sz), mode='bilinear', align_corners=False)
                for t in targets:
                    if t['boxes'].shape[0] > 0:
                        t['boxes'] = t['boxes'] * scale_factor
            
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
            
            global_step += 1
            loss_val = total_batch_loss.item()
            pass_losses.append(loss_val)
            
            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == batches_per_pass:
                interval = time.time() - last_log_time
                s_per_b = interval / 50 if (batch_idx + 1) % 50 == 0 else (interval / max(1, (batch_idx + 1) % 50))
                last_log_time = time.time()
                cur_lr = trainer.optimizer.param_groups[0]['lr']
                print(f"  [Pass {current_pass:2d} | {s_per_b:.3f}s/b] Batch {batch_idx+1:4d}/{batches_per_pass} | lr: {cur_lr:.2e} | loss: {loss_val:.4f} | cls: {loss_components['cls']:.4f} | reg: {loss_components['reg']:.4f}")
                
            if max_batches_per_pass is not None and (batch_idx + 1) >= max_batches_per_pass:
                print(f"  Reached test limit ({max_batches_per_pass} batches), finishing pass.")
                break
                
        pass_duration = time.time() - pass_start_time
        avg_pass_loss = sum(pass_losses) / len(pass_losses)
        print(f"\n🏁 Finished Pass {current_pass} in {pass_duration/60:.1f} min (Avg Loss: {avg_pass_loss:.4f})")
        
        # Save per-pass checkpoint
        pass_ckpt_path = CHECKPOINT_DIR / f"novadet_pass_{current_pass}.pt"
        model.save_checkpoint(str(pass_ckpt_path), metrics={'pass': current_pass, 'loss': avg_pass_loss})
        
        # Evaluate clean dev set
        print(f"\n📊 Evaluating Clean Dev Set (VOC2007 val, 2,510 images)...")
        model.eval()
        t_eval = time.time()
        dev_res = evaluator.evaluate(model, val_loader, max_batches=2 if max_batches_per_pass else None)
        eval_time = time.time() - t_eval
        dev_map = dev_res['mAP_11point']
        dev_cont = dev_res['mAP_continuous']
        print(f"⭐ Pass {current_pass} Results: Dev 11-point mAP = {dev_map:.4f} (Cont: {dev_cont:.4f}) | FPS = {dev_res['fps']:.2f} ({eval_time:.1f}s)")
        
        is_new_best = dev_map > best_dev_map
        if is_new_best:
            best_dev_map = dev_map
            best_ckpt = CHECKPOINT_DIR / "novadet_best.pt"
            model.save_checkpoint(str(best_ckpt), metrics={'mAP': dev_map, 'epoch': current_pass, 'pass': current_pass, 'val_loss': avg_pass_loss})
            print(f"🏆 NEW CHAMPION CHECKPOINT SAVED: {best_dev_map:.4f} mAP -> {best_ckpt}")
            
        history_entry = {
            'pass': current_pass,
            'avg_loss': avg_pass_loss,
            'dev_mAP_11point': dev_map,
            'dev_mAP_continuous': dev_cont,
            'fps': dev_res['fps'],
            'pass_duration_min': pass_duration / 60,
            'is_best': is_new_best,
        }
        history_log.append(history_entry)
        with open("overnight_training_history.json", "w") as f:
            json.dump(history_log, f, indent=2)
            
        if device.type == 'mps':
            torch.mps.empty_cache()
            
    print(f"\n🎉 ALL {num_passes} PASSES COMPLETE! Highest Dev mAP: {best_dev_map:.4f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="NovaDet Overnight Training Pipeline")
    parser.add_argument('--passes', type=int, default=12, help='Number of full passes over dataset (default: 12)')
    parser.add_argument('--lr', type=float, default=4e-5, help='Base learning rate (default: 4e-5)')
    parser.add_argument('--backbone-lr-factor', type=float, default=0.25, help='Backbone LR multiplier (default: 0.25)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size (default: 4)')
    parser.add_argument('--image-size', type=int, default=576, help='Base input resolution (default: 576)')
    parser.add_argument('--no-copy-paste', action='store_true', help='Disable targeted rare-class copy-paste augmentation')
    parser.add_argument('--copy-paste-prob', type=float, default=0.4, help='Probability of applying copy-paste (default: 0.4)')
    parser.add_argument('--resume', type=str, default="checkpoints/novadet_best.pt", help='Checkpoint path to resume from')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--test-run', action='store_true', help='Test run: 1 pass with only 5 batches')
    parser.add_argument('--c2-bridge', action='store_true', help='Enable C2 -> P3 Feature Bridge for small-object spatial edge detail')
    parser.add_argument('--scale-aware-tal', action='store_true', help='Enable Scale-Aware TAL (beta=3.5 for small GT boxes)')
    parser.add_argument('--freeze-backbone-stages', type=int, default=1, help='Number of backbone stages to freeze (0-2, default: 1)')
    args = parser.parse_args()

    run_overnight_training(
        num_passes=1 if args.test_run else args.passes,
        lr=args.lr,
        backbone_lr_factor=args.backbone_lr_factor,
        batch_size=args.batch_size,
        image_size=args.image_size,
        use_copy_paste=not args.no_copy_paste,
        copy_paste_prob=args.copy_paste_prob,
        resume_ckpt=args.resume,
        seed=args.seed,
        max_batches_per_pass=5 if args.test_run else None,
        enable_c2_bridge=args.c2_bridge,
        tal_scale_aware=args.scale_aware_tal,
        freeze_backbone_stages=args.freeze_backbone_stages,
    )
