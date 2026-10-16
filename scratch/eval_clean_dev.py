"""
Evaluate NovaDet Checkpoint on the Clean Development Set (VOC2007 val, 2,510 images).
This split has zero data leakage (cleanly isolated from VOC2007 train + VOC2012 trainval).
"""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device

def evaluate_dev_set(
    ckpt_path: str = "checkpoints/novadet_best.pt",
    image_size: int = 576,
    batch_size: int = 8,
    centerness_power: float = 0.0,
    score_threshold: float = 0.035,
    nms_threshold: float = 0.5,
):
    device = torch.device(get_device())
    print(f"Device: {device}")
    print(f"Loading checkpoint: {ckpt_path}")
    model, ckpt_meta = NovaDet.load_checkpoint(ckpt_path, device=device)
    model.eval()
    
    print(f"Loading clean VOC2007 val set (2,510 images)...")
    loader = create_val_dataloader(
        image_size=image_size,
        batch_size=batch_size,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )
    
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        centerness_power=centerness_power,
        device=device,
        use_07_metric=True,
    )
    
    t0 = time.time()
    results = evaluator.evaluate(model, loader, max_batches=None) # Full 2,510 images
    elapsed = time.time() - t0
    
    print(f"\n--- Clean Dev Evaluation Results ({ckpt_path}) ---")
    print(f"Images: {results['total_images']} in {elapsed:.1f}s ({results['fps']:.2f} FPS)")
    print(f"11-point mAP: {results['mAP_11point']:.4f}")
    print(f"Continuous mAP: {results['mAP_continuous']:.4f}")
    return results

if __name__ == '__main__':
    evaluate_dev_set()
