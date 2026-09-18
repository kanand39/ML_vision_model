"""
Autoresearch Progress Plotter - Karpathy-style experiment visualization.

Generates the iconic autoresearch progress chart:
- Discarded experiments: light grey dots
- Kept experiments: green circles
- Running best frontier: green step line
- Angled text annotations describing each kept improvement
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path


def plot_autoresearch_progress(
    tsv_path: str = "results.tsv",
    output_path: str = "progress.png",
    metric_name: str = "mAP",
    higher_is_better: bool = True,
):
    """
    Generate Karpathy-style autoresearch progress plot.
    
    Args:
        tsv_path: Path to results.tsv
        output_path: Path to save progress.png
        metric_name: Name of target metric ('mAP')
        higher_is_better: True for mAP, False for loss/BPB
    """
    tsv_file = Path(tsv_path)
    if not tsv_file.exists():
        print(f"File not found: {tsv_path}")
        return
    
    # Read TSV
    df = pd.read_csv(tsv_path, sep='\t')
    if len(df) == 0:
        return
    
    df[metric_name] = pd.to_numeric(df[metric_name], errors='coerce')
    df['status'] = df['status'].astype(str).str.strip().str.upper()
    valid = df[df['status'] != 'CRASH'].copy()
    
    if len(valid) == 0:
        return
    
    # Compute running best
    if higher_is_better:
        valid['running_best'] = valid[metric_name].cummax()
    else:
        valid['running_best'] = valid[metric_name].cummin()
    
    n_total = len(df)
    n_kept = (df['status'] == 'KEEP').sum()
    
    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#fafafa')
    
    # Grid
    ax.grid(True, linestyle='-', alpha=0.3, color='#cccccc')
    
    # Discarded points
    discarded = valid[valid['status'] == 'DISCARD']
    if len(discarded) > 0:
        ax.scatter(
            discarded.index,
            discarded[metric_name],
            color='#b0b0b0',
            alpha=0.35,
            s=25,
            label='Discarded',
            zorder=2,
        )
    
    # Running best line
    ax.step(
        valid.index,
        valid['running_best'],
        where='post',
        color='#2ba663',
        linewidth=2.0,
        label='Running best',
        zorder=3,
    )
    
    # Kept points
    kept = valid[valid['status'] == 'KEEP']
    if len(kept) > 0:
        ax.scatter(
            kept.index,
            kept[metric_name],
            color='#2ecc71',
            edgecolors='#1b7a43',
            linewidths=1.5,
            s=70,
            label='Kept',
            zorder=4,
        )
        
        # Annotate kept improvements with angled labels
        for idx, row in kept.iterrows():
            val = row[metric_name]
            desc = str(row['description'])
            if len(desc) > 35:
                desc = desc[:32] + '...'
            
            ax.annotate(
                desc,
                xy=(idx, val),
                xytext=(6, 10),
                textcoords="offset points",
                fontsize=8,
                color='#1b7a43',
                rotation=30,
                rotation_mode='anchor',
                va='bottom',
                ha='left',
                zorder=5,
            )
    
    # Styling
    direction_str = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(
        f"Autoresearch Progress: {n_total} Experiments, {n_kept} Kept Improvements",
        fontsize=14,
        fontweight='bold',
        pad=15,
        color='#222222',
    )
    ax.set_xlabel("Experiment #", fontsize=11, fontweight='medium', color='#333333')
    ax.set_ylabel(f"Validation {metric_name} ({direction_str})", fontsize=11, fontweight='medium', color='#333333')
    
    ax.tick_params(colors='#444444', labelsize=10)
    for spine in ax.spines.values():
        spine.set_color('#cccccc')
    
    ax.legend(loc='upper right', framealpha=0.9, facecolor='#ffffff', edgecolor='#e0e0e0', fontsize=9)
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved autoresearch plot to {output_path}")


if __name__ == '__main__':
    plot_autoresearch_progress()
