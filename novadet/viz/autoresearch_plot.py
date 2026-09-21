"""
Autoresearch Progress Plotter - Modern Dark Theme Benchmark Visualization.

Generates the iconic high-aesthetic autoresearch benchmark progression chart:
- Dark theme styling (#0c1222 figure, #0f172a axes)
- Discarded 5-minute runs: subtle translucent slate dots
- 30-minute compute exploration: purple diamonds
- Progression frontier: multi-phase stepped cyan lines
- Kept milestones: emerald/teal stars
- All-time project record: glowing amber/gold star
- Rounded pill callout badges with arrows for breakthrough milestones
- Vertical phase divider dashed lines with annotation tags
"""

import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def plot_autoresearch_progress(
    tsv_path: str = "results.tsv",
    output_path: str = "plots/progress.png",
    metric_name: str = "mAP",
    higher_is_better: bool = True,
):
    """
    Generate modern aesthetic benchmark progression plot.
    
    Args:
        tsv_path: Path to results.tsv
        output_path: Path to save progress plot (e.g. plots/progress.png)
        metric_name: Name of target metric ('mAP')
        higher_is_better: True for mAP, False for loss/BPB
    """
    tsv_file = Path(tsv_path)
    if not tsv_file.exists():
        print(f"File not found: {tsv_path}")
        return
    
    df = pd.read_csv(tsv_path, sep='\t')
    if len(df) == 0:
        return
    
    df[metric_name] = pd.to_numeric(df[metric_name], errors='coerce')
    df['status'] = df['status'].astype(str).str.strip().str.upper()
    valid = df[df['status'] != 'CRASH'].copy()
    
    if len(valid) == 0:
        return
    
    is_30min = valid['description'].astype(str).str.contains('30 min|30-min|1800s', case=False, regex=True)
    standard_runs = valid[~is_30min].copy()
    deep_runs = valid[is_30min].copy()
    
    # Compute running best across standard runs
    if higher_is_better:
        standard_runs['running_best'] = standard_runs[metric_name].cummax()
    else:
        standard_runs['running_best'] = standard_runs[metric_name].cummin()
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
    
    fig, ax = plt.subplots(figsize=(19, 8.2), dpi=220)
    
    # Dark modern palette
    bg_fig = '#0c1222'
    bg_ax = '#0f172a'
    fig.patch.set_facecolor(bg_fig)
    ax.set_facecolor(bg_ax)
    
    # Grid lines
    ax.grid(True, linestyle=':', alpha=0.18, color='#94a3b8', zorder=1)
    
    # Axis limits
    ax.set_xlim(-2, len(df) + 3)
    ax.set_ylim(-0.02, 0.96)
    
    # Phase dividers
    ax.axvline(36.5, color='#475569', linestyle='--', linewidth=1.2, alpha=0.75, zorder=2)
    ax.text(
        36.5, 0.73,
        "Exp 37 Overhaul:\nBalanced PAFPN",
        color='#94a3b8',
        fontsize=8.5,
        ha='center',
        va='center',
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.2', facecolor='#1e293b', edgecolor='#475569', alpha=0.92, lw=0.9),
        zorder=6
    )
    
    ax.axvline(74.5, color='#f59e0b', linestyle='--', linewidth=1.3, alpha=0.85, zorder=2)
    ax.text(
        74.5, 0.52,
        "Exp 75 Marathon:\n20-Run Adaptive Loop",
        color='#fbbf24',
        fontsize=8.5,
        ha='center',
        va='center',
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.2', facecolor='#1e293b', edgecolor='#f59e0b', alpha=0.95, lw=1.1),
        zorder=6
    )
    
    # 1. Discarded runs (standard 5m)
    discarded = standard_runs[standard_runs['status'] == 'DISCARD']
    if len(discarded) > 0:
        ax.scatter(
            discarded.index,
            discarded[metric_name],
            color='#64748b',
            alpha=0.32,
            s=26,
            marker='o',
            label='Discarded 5m Runs',
            zorder=3,
        )
    
    # 2. 30m compute runs
    if len(deep_runs) > 0:
        ax.scatter(
            deep_runs.index,
            deep_runs[metric_name],
            color='#c084fc',
            edgecolors='#581c87',
            linewidths=0.9,
            s=75,
            marker='D',
            label='30m Compute Exploration',
            zorder=4,
        )
    
    # 3. Stepped progression lines
    p12_mask = standard_runs.index <= 74
    p3_mask = standard_runs.index >= 74
    
    if p12_mask.any():
        ax.step(
            standard_runs[p12_mask].index,
            standard_runs[p12_mask]['running_best'],
            where='post',
            color='#0284c7',
            linewidth=2.2,
            label='Phase 1 & 2 (Exploration & PAFPN)',
            zorder=5,
        )
    if p3_mask.any():
        ax.step(
            standard_runs[p3_mask].index,
            standard_runs[p3_mask]['running_best'],
            where='post',
            color='#00e5ff',
            linewidth=2.4,
            label='Phase 3 (20-Run Adaptive Marathon)',
            zorder=5,
        )
    
    # 4. Kept milestone points
    kept = standard_runs[standard_runs['status'] == 'KEEP']
    if len(kept) > 0:
        ax.scatter(
            kept.index,
            kept[metric_name],
            color='#2dd4bf',
            edgecolors='#0f766e',
            linewidths=1.0,
            s=125,
            marker='*',
            label='Kept Milestones',
            zorder=6,
        )
    
    # 5. 30m Compute Record (Exp 64, row 63)
    if 63 in df.index:
        exp_64_val = df.loc[63, metric_name]
        ax.scatter(
            [63],
            [exp_64_val],
            color='#e9d5ff',
            edgecolors='#7c3aed',
            linewidths=1.6,
            s=165,
            marker='D',
            label=f'30m Compute Record: {exp_64_val:.4f} (Exp 64)',
            zorder=7,
        )
    
    # 6. All-Time 5m Record
    if len(standard_runs) > 0:
        record_idx = standard_runs[metric_name].idxmax() if higher_is_better else standard_runs[metric_name].idxmin()
        record_val = standard_runs.loc[record_idx, metric_name]
        ax.scatter(
            [record_idx],
            [record_val],
            color='#fef08a',
            edgecolors='#eab308',
            linewidths=1.6,
            s=240,
            marker='*',
            label=f'NovaDet 5m Record: {record_val:.4f} (Exp {record_idx+1})',
            zorder=8,
        )
    
    # Milestone callouts
    callouts = [
        (0, "Baseline (0.057)", (0, 24), 'blue'),
        (1, "COCO Init (0.201)", (-12, 26), 'blue'),
        (3, "Mosaic + DCNv2 (0.392)", (-20, 26), 'blue'),
        (7, "ModelEMA (0.576)", (-25, 26), 'blue'),
        (11, "Center Sampling (0.606)", (-35, 26), 'blue'),
        (13, "576px Resolution (0.622)", (-15, -28), 'blue'),
        (28, "30m Convergence (0.651)", (-35, -26), 'purple'),
        (45, "PAFPN Bottom-Up (0.684)", (-25, 26), 'blue'),
        (57, "Calibrated Scoring (0.701)", (-35, 26), 'blue'),
        (59, "Balanced Radius r=2.2 (0.710)", (-55, -28), 'blue'),
        (63, "30m Record: 0.7112 (Exp 64)", (-15, -42), 'purple'),
        (69, "Active Anneal (0.717)", (-18, 25), 'blue'),
        (89, "Polyak EMA (0.7179)", (-50, 26), 'blue'),
        (90, f"NovaDet Record: {record_val:.4f} (Exp 91)", (-65, -38), 'gold'),
    ]
    
    for idx, text, (ox, oy), style in callouts:
        if idx not in df.index:
            continue
        val = df.loc[idx, metric_name]
        
        if style == 'blue':
            fc = '#0284c7'
            ec = '#38bdf8'
            arr_c = '#38bdf8'
            txt_c = '#ffffff'
        elif style == 'purple':
            fc = '#7c3aed'
            ec = '#c084fc'
            arr_c = '#c084fc'
            txt_c = '#ffffff'
        elif style == 'gold':
            fc = '#b45309'
            ec = '#fbbf24'
            arr_c = '#fbbf24'
            txt_c = '#ffffff'
            
        ax.annotate(
            text,
            xy=(idx, val),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight='bold',
            color=txt_c,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.25", facecolor=fc, edgecolor=ec, linewidth=1.1, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=arr_c, lw=1.1, shrinkA=2, shrinkB=4),
            zorder=9,
        )
        
    # Title & Labels
    ax.set_title(
        f"1. NovaDet VOC 2007 Benchmark: Full Project Progression (Exp 1 - {len(df)})",
        fontsize=15,
        fontweight='bold',
        color='#f8fafc',
        pad=18,
        ha='center',
    )
    
    ax.set_xlabel("Experiment Number", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    ax.set_ylabel(f"Validation {metric_name} (VOC 2007 mAP@0.5)", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    
    # Ticks & Spines
    ax.tick_params(colors='#94a3b8', labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color('#334155')
        spine.set_linewidth(1.0)
    
    # Legend
    legend = ax.legend(
        loc='upper right',
        bbox_to_anchor=(0.99, 0.98),
        framealpha=0.94,
        facecolor='#0d1527',
        edgecolor='#1e293b',
        fontsize=9,
        labelcolor='#e2e8f0',
        ncol=2,
        borderpad=0.7,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    legend.get_frame().set_linewidth(1.0)
    
    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    
    # Also sync to root progress.png if outputting to plots/progress.png (or vice-versa)
    root_progress = out_file.parent.parent / "progress.png" if out_file.parent.name == "plots" else out_file.parent / "plots" / "progress.png"
    try:
        root_progress.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_file, root_progress)
    except Exception:
        pass
    
    print(f"Saved modern autoresearch plot to {out_file} (and synced {root_progress})")


if __name__ == '__main__':
    plot_autoresearch_progress()
