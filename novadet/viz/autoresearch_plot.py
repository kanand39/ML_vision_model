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
    
    # Separate 30-minute deep convergence runs from 5-minute development runs
    is_30min = valid['description'].astype(str).str.contains('30 min|30-min|1800s', case=False, regex=True)
    standard_runs = valid[~is_30min].copy()
    deep_runs = valid[is_30min].copy()
    
    # Compute running best only across standard 5-minute runs (unconnected from 30-min runs)
    if len(standard_runs) > 0:
        if higher_is_better:
            standard_runs['running_best'] = standard_runs[metric_name].cummax()
        else:
            standard_runs['running_best'] = standard_runs[metric_name].cummin()
    
    n_total = len(df)
    n_kept = (df['status'] == 'KEEP').sum()
    
    fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#fafafa')
    
    # Grid
    ax.grid(True, linestyle='-', alpha=0.3, color='#cccccc')
    
    # Discarded points (5-min runs)
    discarded = standard_runs[standard_runs['status'] == 'DISCARD']
    if len(discarded) > 0:
        ax.scatter(
            discarded.index,
            discarded[metric_name],
            color='#b0b0b0',
            alpha=0.35,
            s=25,
            label='Discarded (5-min)',
            zorder=2,
        )
    
    # Running best frontier for standard 5-minute development runs
    if len(standard_runs) > 0:
        ax.step(
            standard_runs.index,
            standard_runs['running_best'],
            where='post',
            color='#2ba663',
            linewidth=2.0,
            label='Running best (5-min budget)',
            zorder=3,
        )
    
    # Kept points (5-min runs)
    kept = standard_runs[standard_runs['status'] == 'KEEP']
    if len(kept) > 0:
        ax.scatter(
            kept.index,
            kept[metric_name],
            color='#2ecc71',
            edgecolors='#1b7a43',
            linewidths=1.5,
            s=70,
            label='Kept (5-min)',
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
    
    # Plot 30-minute deep convergence runs in purple (independent target benchmark)
    if len(deep_runs) > 0:
        ax.scatter(
            deep_runs.index,
            deep_runs[metric_name],
            color='#8E24AA',
            edgecolors='#4A148C',
            linewidths=3.0,
            s=260,
            marker='D',
            label='30-min Deep Target (0.6509 mAP)',
            zorder=8,
        )
        for idx, row in deep_runs.iterrows():
            val = row[metric_name]
            # Bold dashed purple horizontal guideline showing benchmark target level
            ax.axhline(
                y=val,
                color='#8E24AA',
                linestyle='--',
                linewidth=2.0,
                alpha=0.85,
                zorder=3,
                label='30-min Target Frontier',
            )
            # Prominent purple callout badge positioned cleanly inside the plot
            ax.annotate(
                f"TARGET: {val:.4f} mAP (30-min Deep Run)",
                xy=(idx, val),
                xytext=(-20, 24),
                textcoords="offset points",
                fontsize=10,
                fontweight='bold',
                color='#ffffff',
                ha='right',
                va='bottom',
                bbox=dict(
                    boxstyle='round,pad=0.5',
                    facecolor='#7B1FA2',
                    edgecolor='#4A148C',
                    linewidth=2.0,
                    alpha=0.98,
                ),
                arrowprops=dict(
                    arrowstyle='->',
                    color='#7B1FA2',
                    lw=2.0,
                ),
                zorder=9,
            )
    
    # Axis limits with generous margins so markers and labels are never clipped
    ax.set_xlim(-1, max(n_total + 2, 31))
    if higher_is_better:
        current_max = valid[metric_name].max()
        ax.set_ylim(0.0, max(current_max + 0.08, 0.72))
    
    # Styling
    direction_str = "higher is better" if higher_is_better else "lower is better"
    ax.set_title(
        f"Autoresearch Progress: {n_total} Experiments, {n_kept} Kept Improvements",
        fontsize=15,
        fontweight='bold',
        pad=18,
        color='#111111',
    )
    ax.set_xlabel("Experiment #", fontsize=11, fontweight='medium', color='#333333')
    ax.set_ylabel(f"Validation {metric_name} ({direction_str})", fontsize=11, fontweight='medium', color='#333333')
    
    ax.tick_params(colors='#444444', labelsize=10)
    for spine in ax.spines.values():
        spine.set_color('#cccccc')
    
    # De-duplicate legend labels while preserving order
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(
        by_label.values(),
        by_label.keys(),
        loc='upper left',
        framealpha=0.95,
        facecolor='#ffffff',
        edgecolor='#cccccc',
        fontsize=10,
    )
    
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved autoresearch plot to {output_path}")


if __name__ == '__main__':
    plot_autoresearch_progress()
