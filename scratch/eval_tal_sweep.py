"""
Evaluate score threshold and NMS threshold sweep on Task-Aligned checkpoint (novadet_latest.pt).
"""

import sys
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
    print(f"Device: {device}")
    
    # Load TAL trained model from novadet_latest.pt
    model, ckpt = NovaDet.load_checkpoint('checkpoints/novadet_latest.pt', device=device)
    model.eval()
    
    loader = create_val_dataloader(image_size=576, batch_size=8, num_workers=2, keep_difficult=True)
    
    for score_th in [0.03, 0.04, 0.05, 0.06]:
        for nms_th in [0.50, 0.55]:
            evaluator = Evaluator(
                num_classes=20,
                iou_threshold=0.5,
                score_threshold=score_th,
                nms_threshold=nms_th,
                centerness_power=0.0, # Pure TAL
                device=device,
                use_07_metric=True,
            )
            metrics = evaluator.evaluate(model, loader, max_batches=30)
            print(f"Score Th: {score_th:.3f} | NMS Th: {nms_th:.2f} -> 11p mAP: {metrics['mAP_11point']:.4f} | Cont mAP: {metrics['mAP_continuous']:.4f} | FPS: {metrics['fps']:.1f}")

if __name__ == '__main__':
    main()
