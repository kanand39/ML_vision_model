#!/usr/bin/env python3
"""
NovaDet Continuous Training.

Runs back-to-back training sessions with evaluation and plotting after each.
Can be interrupted and resumed.

Usage:
    python run_continuous.py                    # Default: 5 min per run
    python run_continuous.py --runs 10          # Run 10 sessions
    python run_continuous.py --time-limit 1800  # 30 min per run
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from train import main as train_run


def continuous_training():
    parser = argparse.ArgumentParser(description='NovaDet Continuous Training')
    parser.add_argument('--runs', type=int, default=5, help='Number of training runs')
    parser.add_argument('--time-limit', type=int, default=300, help='Time per run (seconds)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--image-size', type=int, default=512, help='Input image size')
    args = parser.parse_args()
    
    print(f"\n🔄 NovaDet Continuous Training")
    print(f"   Planned Runs: {args.runs}")
    print(f"   Time per Run: {args.time_limit}s")
    
    # Override sys.argv for each run
    for run_num in range(1, args.runs + 1):
        print(f"\n{'='*60}")
        print(f"  CONTINUOUS RUN {run_num}/{args.runs}")
        print(f"{'='*60}")
        
        sys.argv = [
            'train.py',
            '--time-limit', str(args.time_limit),
            '--batch-size', str(args.batch_size),
            '--image-size', str(args.image_size),
            '--eval-batches', '20',
        ]
        
        # Resume from previous for all runs after the first
        if run_num > 1:
            sys.argv.append('--resume')
        
        try:
            result = train_run()
            print(f"\n✅ Run {run_num} complete — mAP: {result.mAP:.4f}")
        except KeyboardInterrupt:
            print(f"\n⚠️ Interrupted at run {run_num}. Progress has been saved.")
            break
        except Exception as e:
            print(f"\n❌ Run {run_num} failed: {e}")
            import traceback
            traceback.print_exc()
            break
    
    print(f"\n🏁 Continuous training complete!")


if __name__ == '__main__':
    continuous_training()
