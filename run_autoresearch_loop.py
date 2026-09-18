"""
Continuous Autoresearch Experiment Loop for NovaDet.
Sequentially runs hypotheses, evaluates, keeps/discards, and updates progress.
"""

import time
import subprocess
from pathlib import Path
from autoresearch import run_experiment, get_best_map

EXPERIMENT_QUEUE = [
    {
        "desc": "CIoU loss + lr 2e-4 with warmup",
        "time_limit": 300,
        "eval_batches": 60,
        "lr": 2e-4,
        "use_deformable": False,
        "use_mosaic": False,
    },
    {
        "desc": "Deformable Convolutions in Head (DCNv2)",
        "time_limit": 300,
        "eval_batches": 60,
        "lr": 1.5e-4,
        "use_deformable": True,
        "use_mosaic": False,
    },
    {
        "desc": "Mosaic 4-Image Augmentation (p=0.5)",
        "time_limit": 300,
        "eval_batches": 60,
        "lr": 1.5e-4,
        "use_deformable": True,
        "use_mosaic": True,
    },
    {
        "desc": "Focal Loss tuning (alpha=0.30, gamma=1.8)",
        "time_limit": 300,
        "eval_batches": 60,
        "lr": 1e-4,
        "use_deformable": True,
        "use_mosaic": True,
        "train_kwargs": {"focal_alpha": 0.30, "focal_gamma": 1.8},
    },
    {
        "desc": "Unfreeze ResNet Stage 3 & 4 fine-tuning",
        "time_limit": 300,
        "eval_batches": 60,
        "lr": 8e-5,
        "use_deformable": True,
        "use_mosaic": True,
        "model_kwargs": {"freeze_backbone_stages": 0},
    },
]


def run_continuous_loop(max_experiments: int = 10):
    """Run through queued autoresearch experiments autonomously."""
    print("=" * 70)
    print("STARTING CONTINUOUS AUTORESEARCH LOOP")
    print(f"Queue size: {len(EXPERIMENT_QUEUE)} experiments")
    print("=" * 70)
    
    for i, exp in enumerate(EXPERIMENT_QUEUE):
        if i >= max_experiments:
            break
            
        desc = exp["desc"]
        time_limit = exp.get("time_limit", 300)
        eval_batches = exp.get("eval_batches", 60)
        lr = exp.get("lr")
        use_deformable = exp.get("use_deformable", False)
        use_mosaic = exp.get("use_mosaic", False)
        model_kwargs = exp.get("model_kwargs", {})
        train_kwargs = exp.get("train_kwargs", {})
        
        print(f"\n>>> Running Experiment #{i+1}: {desc}")
        result = run_experiment(
            description=desc,
            time_limit=time_limit,
            eval_batches=eval_batches,
            resume_from_best=True,
            use_deformable=use_deformable,
            use_mosaic=use_mosaic,
            lr=lr,
            model_config_kwargs=model_kwargs,
            train_config_kwargs=train_kwargs,
        )
        
        # Git commit if kept
        if result["status"] == "KEEP":
            commit_msg = f"autoresearch #{result['experiment']}: {desc} (mAP={result['mAP']:.4f})"
            subprocess.run(["git", "add", "."], check=False)
            subprocess.run(["git", "commit", "-m", commit_msg], check=False)
            subprocess.run(["git", "push", "origin", "develop"], check=False)
            print(f" Pushed improvement to develop: {commit_msg}")
        else:
            # Revert any uncommitted scratch changes
            subprocess.run(["git", "checkout", "--", "."], check=False)
            print(" Reverted discarded experiment changes.")
            
        print(f"Experiment #{i+1} completed. Current best mAP: {get_best_map():.4f}\n")


if __name__ == '__main__':
    run_continuous_loop()
