"""
Phase 1: Scale Training Data to Combined VOC07+12 (16,551 images).
Finetunes the champion checkpoint on the 6.6x larger standard benchmark dataset.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from autoresearch import run_experiment

def main():
    print("=" * 70)
    print("🚀 LAUNCHING PHASE 1: DATA SCALING TO VOC07+12 (16,551 IMAGES)")
    print("=" * 70)
    
    # Run standard 600s deep training on 0712_trainval pool
    run_experiment(
        description="Phase 1: Scale Training to VOC07+12 (16,551 imgs) on Champion Base",
        time_limit=600,
        eval_batches=100,           # Evaluate on 800 images for high statistical confidence
        resume_from_best=True,
        train_split="0712_trainval",
        eval_set="val",
        voc0712=True,
        use_mosaic=True,
        mosaic_prob=0.3,
        lr=8.0e-5,
        batch_size=4,
        score_threshold=0.035,
        nms_threshold=0.5,
        centerness_power=0.28,
        train_config_kwargs={
            'backbone_lr_factor': 0.25,
            'weight_decay': 1e-4,
        }
    )

if __name__ == '__main__':
    main()
