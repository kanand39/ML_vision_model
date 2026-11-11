"""
Post-processing recall-cliff parameter sweep on clean dev set (VOC2007 val, 2,510 images).
Tests score_threshold floor and NMS mode impact on 11-point and Continuous Area mAP.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.data.dataloader import create_val_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device

def main():
    device = torch.device(get_device())
    ckpt_path = PROJECT_ROOT / "checkpoints" / "novadet_v2_best.pt"
    print(f"Loading checkpoint: {ckpt_path}")
    model, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()

    print("Loading clean VOC2007 val dataloader (2,510 images, 576px)...")
    val_loader = create_val_dataloader(
        image_size=576,
        batch_size=8,
        num_workers=0,
        year="2007",
        image_set="val",
        keep_difficult=True,
    )

    configs = [
        {"name": "Baseline (score=0.035, hard NMS 0.5)", "score": 0.035, "mode": "hard", "sigma": 0.5},
        {"name": "Floor 0.015 (hard NMS 0.5)", "score": 0.015, "mode": "hard", "sigma": 0.5},
        {"name": "Floor 0.005 (hard NMS 0.5)", "score": 0.005, "mode": "hard", "sigma": 0.5},
        {"name": "Floor 0.015 + Soft-NMS (sigma=0.5)", "score": 0.015, "mode": "soft_gaussian", "sigma": 0.5},
    ]

    print("\n" + "="*75)
    print(f"{'Config Name':<35} | {'11p mAP':<10} | {'Cont mAP':<10} | {'FPS':<8} | {'Time'}")
    print("="*75)

    for cfg in configs:
        evaluator = Evaluator(
            num_classes=20,
            iou_threshold=0.5,
            score_threshold=cfg["score"],
            nms_threshold=0.5,
            centerness_power=0.0,
            device=device,
            use_07_metric=True,
            nms_mode=cfg["mode"],
            soft_nms_sigma=cfg["sigma"],
            soft_nms_min_score=0.001,
        )
        t0 = time.time()
        res = evaluator.evaluate(model, val_loader)
        dt = time.time() - t0
        print(f"{cfg['name']:<35} | {res['mAP_11point']*100:6.2f}%   | {res['mAP_continuous']*100:6.2f}%   | {res['fps']:6.1f}   | {dt:5.1f}s")

    print("="*75 + "\n")

if __name__ == "__main__":
    main()

