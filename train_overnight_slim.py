#!/usr/bin/env python3
"""
NovaDet Slim-Model Overnight Training Pipeline (Clean Baseline from COCO).

Architecture:
- Backbone: ResNet-50 (ImageNet + COCO detection pretrained)
- Neck: Balanced PAFPN + BiFPN Skips + SPPF
- Attention: CBAM + Coordinate Attention (StructContext PRUNED for +4.1ms speedup)
- Head: 4-layer Conv Towers + Dense Inter-Tower Highways + TAL Gating + Aniso Scale
  (Centerness Modulation PRUNED)

Protocol:
- Training Split: clean_0712 (VOC2007 train [2,501] + VOC2012 trainval [11,540] = 14,041 images)
- Dev Split: VOC2007 val (2,510 images, strictly 0% overlap)
- Evaluator: 576px, score_threshold=0.035, nms=0.5, ctr_power=0.0, 11-point VOC metric
"""

import sys
import time
import json
import math
import random
import argparse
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

def run_slim_overnight_training(
    num_passes: int = 14,
    lr: float = 1.0e-4,
    backbone_lr_factor: float = 0.20,
    batch_size: int = 4,
    image_size: int = 576,
    multiscale: bool = True,
    use_mosaic: bool = True,
    mosaic_prob: float = 0.5,
    close_mosaic_last_epochs: int = 2,
    resume_ckpt: str = None,
    seed: int = 42,
    max_batches_per_pass: int = None,
):
    device = torch.device(get_device())
    print(f"\n{'='*75}")
    print(f"🚀 NOVADET SLIM-MODEL OVERNIGHT TRAINING PIPELINE (CLEAN)")
    print(f"Device: {device} | Total Passes: {num_passes} | Base LR: {lr:.2e} (Backbone: {lr*backbone_lr_factor:.2e})")
    print(f"Batch Size: {batch_size} | Base Image Size: {image_size} | Seed: {seed}")
    print(f"Pruned Modules: StructContext (USC) = False | Centerness Modulation = False")
    print(f"Retained Modules: ResNet-50 + PAFPN + BiFPN + CoordAttn + DenseHead + TAL + AnisoScale")
    print(f"{'='*75}\n")
    
    # Set seed
    torch.manual_seed(seed)
    random.seed(seed)
    
    # 1. Initialize or Resume Model
    if resume_ckpt and Path(resume_ckpt).exists():
        print(f"📦 Resuming from checkpoint: {resume_ckpt}")
        model, ckpt_meta = NovaDet.load_checkpoint(str(resume_ckpt), device=device)
        start_pass = ckpt_meta.get('metrics', {}).get('pass', ckpt_meta.get('epoch', 0))
        best_dev_map = ckpt_meta.get('metrics', {}).get('mAP', 0.0)
    else:
        print("🌟 Initializing fresh NovaDet Slim Model...")
        model = NovaDet(
            num_classes=20,
            backbone_type="resnet50",
            pretrained_backbone=True,
            use_pafpn=True,
            use_task_aligned=True,
            use_sppf=True,
            use_bifpn_skips=True,
            use_coord_attn=True,
            use_struct_context=False,  # PRUNED (+4.06 ms)
            use_dense_head=True,       # KEPT (+1.38% mAP)
            use_ctr_modulation=False,  # PRUNED (redundant under TAL)
            use_aniso_scale=True,      # KEPT
        ).to(device)
        
        print("🌟 Loading official COCO pre-trained detection weights into NovaDet Slim...")
        model.load_coco_pretrained_weights()
        start_pass = 0
        best_dev_map = 0.0
        
    print(f"Starting at Pass {start_pass + 1}/{num_passes} (Current Best Dev mAP: {best_dev_map:.4f})")
    print("Parameter breakdown:", model.count_parameters())
    
    # 2. Setup DataLoaders
    print("\nPreparing clean training dataloader (14,041 images)...")
    train_loader = create_train_dataloader(
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0,
        use_mosaic=use_mosaic,
        mosaic_prob=mosaic_prob,
        dataset_split="clean_0712",
    )
    batches_per_pass = len(train_loader)
    print(f"Clean train loader: {len(train_loader.dataset)} images across {batches_per_pass} batches")
    
    print("Preparing clean dev dataloader (2,510 images, strictly uncontaminated)...")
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
    
    # Total steps and scheduler
    remaining_passes = num_passes - start_pass
    total_steps = remaining_passes * batches_per_pass
    warmup_steps = min(400, int(total_steps * 0.03))
    
    def lr_schedule(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(progress, 1.0)
        # Cosine decay down to 5% of base LR (5.0e-6)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
        
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_schedule)
    
    global_step = 0
    history_file = PROJECT_ROOT / "overnight_slim_history.json"
    history_log = []
    if history_file.exists() and start_pass > 0:
        try:
            with open(history_file, 'r') as f:
                history_log = json.load(f)
        except Exception:
            history_log = []
            
    for current_pass in range(start_pass + 1, num_passes + 1):
        pass_start_time = time.time()
        print(f"\n{'='*75}")
        print(f"▶ STARTING PASS {current_pass}/{num_passes} ({batches_per_pass} batches)")
        print(f"{'='*75}")
        
        # Shut off mosaic for tail fine-tuning
        if current_pass > (num_passes - close_mosaic_last_epochs):
            if hasattr(train_loader.dataset, 'mosaic_prob'):
                train_loader.dataset.mosaic_prob = 0.0
                print(f"🎯 [Tail Fine-Tuning] Pass {current_pass} > {num_passes - close_mosaic_last_epochs}: Mosaic shut off (prob=0.0)")
                
        model.train()
        pass_losses = []
        last_log_time = time.time()
        
        for batch_idx, (images, targets) in enumerate(train_loader):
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
        avg_pass_loss = sum(pass_losses) / max(1, len(pass_losses))
        print(f"\n🏁 Finished Pass {current_pass} in {pass_duration/60:.1f} min (Avg Loss: {avg_pass_loss:.4f})")
        
        # Save per-pass checkpoint
        pass_ckpt_path = CHECKPOINT_DIR / f"novadet_slim_pass_{current_pass}.pt"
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
            best_ckpt = CHECKPOINT_DIR / "novadet_slim_best.pt"
            model.save_checkpoint(str(best_ckpt), metrics={'mAP': dev_map, 'epoch': current_pass, 'pass': current_pass, 'val_loss': avg_pass_loss})
            print(f"🏆 NEW SLIM CHAMPION SAVED: {best_dev_map:.4f} mAP -> {best_ckpt}")
            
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
        with open(history_file, "w") as f:
            json.dump(history_log, f, indent=2)
            
        if device.type == 'mps':
            torch.mps.empty_cache()
            
    print(f"\n🎉 ALL {num_passes} SLIM PASSES COMPLETE! Highest Clean Dev mAP: {best_dev_map:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="NovaDet Slim Overnight Training Pipeline")
    parser.add_argument('--passes', type=int, default=14, help='Number of full passes over clean dataset (default: 14)')
    parser.add_argument('--lr', type=float, default=1.0e-4, help='Base learning rate from COCO weights (default: 1.0e-4)')
    parser.add_argument('--backbone-lr-factor', type=float, default=0.20, help='Backbone LR factor (default: 0.20)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size (default: 4)')
    parser.add_argument('--image-size', type=int, default=576, help='Base input resolution (default: 576)')
    parser.add_argument('--resume', type=str, default=None, help='Checkpoint path to resume from')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--test-run', action='store_true', help='Test run: 1 pass with only 5 batches')
    args = parser.parse_args()

    run_slim_overnight_training(
        num_passes=1 if args.test_run else args.passes,
        lr=args.lr,
        backbone_lr_factor=args.backbone_lr_factor,
        batch_size=args.batch_size,
        image_size=args.image_size,
        resume_ckpt=args.resume,
        seed=args.seed,
        max_batches_per_pass=5 if args.test_run else None,
    )
