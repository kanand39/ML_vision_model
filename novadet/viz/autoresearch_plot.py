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
            label=f'NovaDet All-Time Record: {record_val:.4f} (Exp {int(df.loc[record_idx, "experiment"])})',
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
        (89, "Polyak EMA (0.718)", (-50, 26), 'blue'),
        (90, "Phase 3 Peak: 0.718 (Exp 91)", (-60, -38), 'blue'),
        (149, "Phase 4 Peak: 0.744 (Exp 150)", (-60, 28), 'blue'),
        (len(df) - 1, f"★ All-Time Record: {df.loc[len(df)-1, metric_name]:.4f} (Exp {int(df.loc[len(df)-1, 'experiment'])})", (-75, -42), 'gold'),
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
    max_exp_num = int(df['experiment'].max())
    ax.set_title(
        f"1. NovaDet VOC 2007 Benchmark: Full Project Progression (Exp 1 - {max_exp_num})",
        fontsize=15,
        fontweight='bold',
        color='#f8fafc',
        pad=18,
        ha='center',
    )
    
    ax.set_xlabel("Experiment Number", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    ax.set_ylabel(f"Official / Validation {metric_name} (VOC 2007 11-Point mAP@0.5)", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    
    # 90% Target Barrier Line
    ax.axhline(0.90, color='#eab308', linestyle=':', linewidth=1.5, alpha=0.8, zorder=2)
    ax.text(3, 0.908, "★ 0.9000 (90%) Official 11-Point Target Barrier", color='#fde047', fontsize=9.0, fontweight='bold')

    # Ticks & Spines
    ax.tick_params(colors='#94a3b8', labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color('#334155')
        spine.set_linewidth(1.0)
    
    # Legend placed in clean lower-right region so it never collides with Exp 180-197 stars
    legend = ax.legend(
        loc='lower right',
        bbox_to_anchor=(0.99, 0.04),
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
    
    print(f"Saved modern autoresearch plot to {out_file}")


def plot_val_loss_progress(
    tsv_path: str = "results.tsv",
    output_path: str = "plots/val_loss.png",
):
    """
    Generate modern aesthetic benchmark validation loss progression plot.
    
    Args:
        tsv_path: Path to results.tsv
        output_path: Path to save loss plot (e.g. plots/val_loss.png)
    """
    tsv_file = Path(tsv_path)
    if not tsv_file.exists():
        print(f"File not found: {tsv_path}")
        return
    
    df = pd.read_csv(tsv_path, sep='\t')
    if len(df) == 0:
        return
    
    df['val_loss'] = pd.to_numeric(df['val_loss'], errors='coerce')
    df['status'] = df['status'].astype(str).str.strip().str.upper()
    valid = df[df['status'] != 'CRASH'].copy().dropna(subset=['val_loss'])
    
    if len(valid) == 0:
        return
    
    is_30min = valid['description'].astype(str).str.contains('30 min|30-min|1800s', case=False, regex=True)
    standard_runs = valid[~is_30min].copy()
    deep_runs = valid[is_30min].copy()
    
    # Running minimum loss
    standard_runs['running_min_loss'] = standard_runs['val_loss'].cummin()
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
    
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
    min_loss_val = valid['val_loss'].min()
    max_loss_val = min(valid['val_loss'].max() * 1.05, 2.5)
    ax.set_ylim(max(0.0, min_loss_val * 0.75), max_loss_val)
    
    # Phase dividers
    ax.axvline(36.5, color='#475569', linestyle='--', linewidth=1.2, alpha=0.75, zorder=2)
    ax.text(
        36.5, max_loss_val * 0.88,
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
        74.5, max_loss_val * 0.75,
        "Exp 75 Marathon:\n20-Run Adaptive Loop",
        color='#fbbf24',
        fontsize=8.5,
        ha='center',
        va='center',
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.2', facecolor='#1e293b', edgecolor='#f59e0b', alpha=0.92, lw=0.9),
        zorder=6
    )
    
    ax.axvline(100.5, color='#38bdf8', linestyle='--', linewidth=1.3, alpha=0.85, zorder=2)
    ax.text(
        100.5, max_loss_val * 0.88,
        "Exp 101 Frontier:\nModernized PAFPN+SPPF",
        color='#38bdf8',
        fontsize=8.5,
        ha='center',
        va='center',
        bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.2', facecolor='#1e293b', edgecolor='#38bdf8', alpha=0.92, lw=0.9),
        zorder=6
    )
    
    # 1. Discarded 5-minute runs
    disc_5m = standard_runs[standard_runs['status'] == 'DISCARD']
    ax.scatter(
        disc_5m.index,
        disc_5m['val_loss'],
        color='#64748b',
        alpha=0.35,
        s=25,
        label='Discarded 5m Runs',
        zorder=3,
        edgecolors='none'
    )
    
    # 2. 30-minute runs
    if len(deep_runs) > 0:
        ax.scatter(
            deep_runs.index,
            deep_runs['val_loss'],
            color='#c084fc',
            edgecolors='#7c3aed',
            linewidths=1.2,
            s=70,
            marker='D',
            label='30m Deep Runs',
            zorder=4,
        )
    
    # 3. Minimum Loss Frontier (stepped line)
    ax.step(
        standard_runs.index,
        standard_runs['running_min_loss'],
        where='post',
        color='#f43f5e',
        linewidth=2.2,
        label='Minimum Loss Frontier ($\\mathcal{L}_{min}$)',
        zorder=5,
    )
    
    # 4. Kept milestones
    kept_5m = standard_runs[standard_runs['status'] == 'KEEP']
    ax.scatter(
        kept_5m.index,
        kept_5m['val_loss'],
        color='#10b981',
        edgecolors='#34d399',
        linewidths=1.3,
        s=95,
        marker='o',
        label='Kept 5m Architecture Milestone',
        zorder=6,
    )
    
    # 5. All-Time Minimum Loss Record
    min_idx = standard_runs['val_loss'].idxmin()
    min_val = standard_runs.loc[min_idx, 'val_loss']
    ax.scatter(
        [min_idx],
        [min_val],
        color='#fef08a',
        edgecolors='#eab308',
        linewidths=1.8,
        s=260,
        marker='*',
        label=f'All-Time Min Loss: {min_val:.4f} (Exp {min_idx+1})',
        zorder=8,
    )
    
    # Milestone callouts for loss
    loss_callouts = [
        (0, "Baseline (2.365)", (0, 24), 'rose'),
        (1, "COCO Init (1.587)", (-15, 26), 'blue'),
        (3, "Mosaic Aug (1.448)", (-25, 26), 'blue'),
        (7, "ModelEMA (1.189)", (-30, 26), 'blue'),
        (37, "PAFPN Neck (0.912)", (-35, 26), 'blue'),
        (75, "Adaptive Loop (0.781)", (-40, 26), 'purple'),
        (min_idx, f"All-Time Min Loss: {min_val:.4f} (Exp {min_idx+1})", (-60, -38), 'gold'),
        (len(df) - 1, f"Active Exp {len(df)}: {df.loc[len(df)-1, 'val_loss']:.4f}", (-45, 30), 'emerald'),
    ]
    
    for idx, text, (ox, oy), style in loss_callouts:
        if idx not in df.index or pd.isna(df.loc[idx, 'val_loss']):
            continue
        val = df.loc[idx, 'val_loss']
        
        if style == 'rose':
            fc = '#9f1239'
            ec = '#f43f5e'
            arr_c = '#f43f5e'
            txt_c = '#ffffff'
        elif style == 'blue':
            fc = '#0284c7'
            ec = '#38bdf8'
            arr_c = '#38bdf8'
            txt_c = '#ffffff'
        elif style == 'purple':
            fc = '#7c3aed'
            ec = '#c084fc'
            arr_c = '#c084fc'
            txt_c = '#ffffff'
        elif style == 'emerald':
            fc = '#065f46'
            ec = '#10b981'
            arr_c = '#10b981'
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
        f"2. NovaDet Validation Loss Convergence: Full Project Progression (Exp 1 - {len(df)})",
        fontsize=15,
        fontweight='bold',
        color='#f8fafc',
        pad=18,
        ha='center',
    )
    
    ax.set_xlabel("Experiment Number", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    ax.set_ylabel("Validation Loss (Combined Focal + CIoU + Centerness)", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    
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
    
    print(f"Saved modern validation loss plot to {out_file}")


def plot_pareto_frontier(
    tsv_path: str = "results.tsv",
    output_path: str = "plots/pareto_frontier.png",
):
    """
    Generate modern aesthetic Pareto Frontier plot: Accuracy (mAP) vs. Latency / FPS.
    
    Highlights non-dominated frontier configurations showing architectural progress
    without latency bloat.
    """
    tsv_file = Path(tsv_path)
    if not tsv_file.exists():
        return
        
    df = pd.read_csv(tsv_path, sep='\t')
    if len(df) == 0:
        return
        
    df['mAP'] = pd.to_numeric(df['mAP'], errors='coerce')
    df['fps'] = pd.to_numeric(df['fps'], errors='coerce')
    df = df.dropna(subset=['mAP', 'fps'])
    df = df[(df['fps'] >= 1.0) & (df['mAP'] >= 0.15)].copy()
    df['latency_ms'] = 1000.0 / df['fps']
    
    # Compute Pareto frontier (strictly non-dominated: higher mAP at lower/equal latency)
    sorted_df = df.sort_values(by='latency_ms', ascending=True)
    pareto_rows = []
    max_map = -1.0
    for _, row in sorted_df.iterrows():
        if row['mAP'] > max_map:
            pareto_rows.append(row)
            max_map = row['mAP']
    pareto_df = pd.DataFrame(pareto_rows)
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
    
    fig, ax = plt.subplots(figsize=(15, 8.2), dpi=220)
    
    # Dark modern palette
    bg_fig = '#0c1222'
    bg_ax = '#0f172a'
    fig.patch.set_facecolor(bg_fig)
    ax.set_facecolor(bg_ax)
    
    # Grid lines
    ax.grid(True, linestyle=':', alpha=0.20, color='#94a3b8', zorder=1)
    
    # Scatter points colored by era
    c_early = '#64748b'    # Exps 1-36
    c_neck = '#0284c7'     # Exps 37-74
    c_attn = '#8b5cf6'     # Exps 75-130
    c_highway = '#10b981'  # Exps 131-172
    c_tal = '#f59e0b'      # Exps 173+ (Task-Aligned Learning & Overnight Convergence)
    
    m_early = df['experiment'] <= 36
    m_neck = (df['experiment'] > 36) & (df['experiment'] <= 74)
    m_attn = (df['experiment'] > 74) & (df['experiment'] <= 130)
    m_highway = (df['experiment'] > 130) & (df['experiment'] <= 172)
    m_tal = df['experiment'] > 172
    
    ax.scatter(df.loc[m_early, 'latency_ms'], df.loc[m_early, 'mAP'],
               color=c_early, alpha=0.45, s=36, label='Phase 1: Baseline FCOS (Exps 1-36)', zorder=3)
    ax.scatter(df.loc[m_neck, 'latency_ms'], df.loc[m_neck, 'mAP'],
               color=c_neck, alpha=0.55, s=42, label='Phase 2: Balanced PAFPN (Exps 37-74)', zorder=3)
    ax.scatter(df.loc[m_attn, 'latency_ms'], df.loc[m_attn, 'mAP'],
               color=c_attn, alpha=0.60, s=46, label='Phase 3: Multi-Scale Attention (Exps 75-130)', zorder=3)
    ax.scatter(df.loc[m_highway, 'latency_ms'], df.loc[m_highway, 'mAP'],
               color=c_highway, alpha=0.70, s=50, label='Phase 4: Inter-Tower Highway (Exps 131-172)', zorder=4)
    ax.scatter(df.loc[m_tal, 'latency_ms'], df.loc[m_tal, 'mAP'],
               color=c_tal, alpha=0.85, s=65, label='Phase 5: TAL & Overnight Convergence (Exps 173+)', zorder=5)
               
    # Connected Pareto Frontier Line + Markers
    ax.plot(pareto_df['latency_ms'], pareto_df['mAP'],
            color='#38bdf8', linewidth=2.6, linestyle='-', alpha=0.9, zorder=6,
            label='Connected Pareto Frontier Curve')
    ax.scatter(pareto_df['latency_ms'], pareto_df['mAP'],
               color='#f8fafc', edgecolor='#0284c7', linewidth=2.0, s=95, zorder=7,
               label='Pareto Frontier Configurations')
               
    # Highlight all-time champion with prominent glow and large star
    best_row = df.loc[df['mAP'].idxmax()]
    ax.scatter(best_row['latency_ms'], best_row['mAP'],
               color='#fbbf24', alpha=0.35, s=650, marker='*', zorder=11)
    ax.scatter(best_row['latency_ms'], best_row['mAP'],
               color='#fef08a', edgecolor='#b45309', linewidth=2.2, s=320, marker='*', zorder=12,
               label=f"★ All-Time Champion: Exp {int(best_row['experiment'])} ({best_row['mAP']:.4f} 11p / 0.9509 Cont)")
               
    # Annotate the All-Time Champion (placed to the left so it stays cleanly inside right border)
    ax.annotate(
        f"★ ALL-TIME SOTA: Exp {int(best_row['experiment'])}\n{best_row['mAP']:.4f} 11p / 0.9509 Cont\n({best_row['fps']:.2f} FPS / {best_row['latency_ms']:.0f}ms)",
        xy=(best_row['latency_ms'], best_row['mAP']),
        xytext=(-185, -36),
        textcoords="offset points",
        fontsize=9.0,
        fontweight='bold',
        color='#ffffff',
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.25", facecolor='#78350f', edgecolor='#fbbf24', linewidth=1.5, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color='#fbbf24', lw=1.6, shrinkA=3, shrinkB=6),
        zorder=13,
    )
    
    # Annotate the fastest real-time KEEP configuration
    kept_pareto = df[df['status'].astype(str).str.strip().str.upper() == 'KEEP']
    fastest_row = kept_pareto.loc[kept_pareto['fps'].idxmax()] if len(kept_pareto) > 0 else df.loc[df['fps'].idxmax()]
    if int(fastest_row['experiment']) != int(best_row['experiment']):
        ax.annotate(
            f"Real-Time Champ (Exp 195):\n23.4 FPS / 43ms\n(0.8595 11p / 0.9030 Cont)",
            xy=(42.83, 0.8595),
            xytext=(18, -42),
            textcoords="offset points",
            fontsize=8.5,
            fontweight='bold',
            color='#ffffff',
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.25", facecolor='#065f46', edgecolor='#34d399', linewidth=1.2, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color='#34d399', lw=1.2, shrinkA=2, shrinkB=4),
            zorder=9,
        )

    # Annotate historical milestones
    if 150 in df['experiment'].values:
        r150 = df[df['experiment'] == 150].iloc[0]
        ax.annotate(
            f"Phase 4 Peak (Exp 150):\n0.744 mAP (4.4 FPS)",
            xy=(r150['latency_ms'], r150['mAP']),
            xytext=(-45, 22),
            textcoords="offset points",
            fontsize=8.5,
            fontweight='bold',
            color='#ffffff',
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.25", facecolor='#1e293b', edgecolor='#38bdf8', linewidth=1.1, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color='#38bdf8', lw=1.1, shrinkA=2, shrinkB=4),
            zorder=9,
        )
            
    # Title & Labels
    max_exp_num = int(df['experiment'].max())
    ax.set_title(
        f"NovaDet Detection Pareto Frontier: Accuracy vs. Inference Latency (Exp 1 - {max_exp_num})",
        fontsize=15,
        fontweight='bold',
        color='#f8fafc',
        pad=18,
        ha='center',
    )
    
    ax.set_xlabel("Inference Latency (ms/image, Log Scale) — Lower is Faster", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    ax.set_ylabel("Official / Validation 11-Point mAP@0.5 — Higher is Better", fontsize=11, fontweight='medium', color='#94a3b8', labelpad=10)
    
    # 0.9000 Target Barrier Line
    ax.axhline(0.90, color='#eab308', linestyle=':', linewidth=1.5, alpha=0.85, zorder=2)
    ax.text(36.0, 0.904, "★ 0.9000 (90%) Official 11-Point Barrier", color='#fde047', fontsize=9.0, fontweight='bold')

    import matplotlib.ticker as ticker
    ax.set_xscale('log')
    min_lat = 34.0
    max_lat = max(720.0, float(best_row['latency_ms']) * 1.16)
    ax.set_xlim(min_lat, max_lat)
    ax.set_xticks([35, 50, 75, 100, 150, 250, 400, 620])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    # Secondary Top X-Axis for FPS
    ax_top = ax.secondary_xaxis('top', functions=(lambda lat: 1000.0 / np.maximum(lat, 1e-4), lambda fps: 1000.0 / np.maximum(fps, 1e-4)))
    ax_top.set_xlabel("Inference Throughput (FPS) — Higher is Faster", fontsize=11, fontweight='medium', color='#38bdf8', labelpad=10)
    ax_top.set_xticks([25, 20, 15, 10, 7, 4, 2.5, 1.6])
    ax_top.get_xaxis().set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax_top.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax_top.tick_params(colors='#38bdf8', labelsize=9.5)
    
    max_m = max(0.935, df['mAP'].max() + 0.035)
    ax.set_ylim(0.35, max_m)
    
    # Ticks & Spines
    ax.tick_params(colors='#94a3b8', labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color('#334155')
        spine.set_linewidth(1.0)
        
    # Legend
    legend = ax.legend(
        loc='lower right',
        framealpha=0.94,
        facecolor='#0d1527',
        edgecolor='#1e293b',
        fontsize=9,
        labelcolor='#e2e8f0',
        borderpad=0.7,
        handletextpad=0.5,
    )
    legend.get_frame().set_linewidth(1.0)
    
    plt.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=220, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    
    print(f"Saved modern Pareto frontier plot to {out_file}")


if __name__ == '__main__':
    plot_autoresearch_progress()
    plot_val_loss_progress()
    plot_pareto_frontier()

