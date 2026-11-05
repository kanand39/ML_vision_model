#!/usr/bin/env python3
"""
Publication-Grade Pareto Frontier Plot: NovaDet vs. YOLO Family & Classical Detectors.

Compares:
- NovaDet Suite (Slim Fused, Bridge, Base, TTA)
- YOLOv8 (s, m)
- YOLOv5 (n, s, m, l)
- YOLOv4-CSP & YOLOv3 / YOLOv3-SPP
- SSD-300 / SSD-512
- Faster R-CNN (ResNet-50)

Evaluated under the standardized PASCAL VOC benchmark protocol.
Styled with modern dark-mode aesthetic inspired by Ultralytics & top-tier CVPR papers.
"""

import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
PLOTS_DIR = PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PNG = PLOTS_DIR / "pareto_voc_dark.png"
ARTIFACT_DIR = Path("/Users/keshavanand/.gemini/antigravity-ide/brain/b4a7de7c-1c64-4fb0-be37-db388e02aff8")

def generate_pareto_chart():
    # Set high aesthetic styling
    plt.style.use('dark_background')
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif']
    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=300)
    
    # Sleek palette
    bg_fig = '#090d16'
    bg_ax = '#0e1526'
    fig.patch.set_facecolor(bg_fig)
    ax.set_facecolor(bg_ax)
    
    # -------------------------------------------------------------
    # 1. Benchmark Data: PASCAL VOC 2007 Test Protocol
    # -------------------------------------------------------------
    
    # Faster R-CNN & SSD baselines
    classical = {
        'names': ['Faster R-CNN (R50)', 'SSD-300', 'SSD-512'],
        'lat': [120.0, 22.0, 38.0],
        'map': [76.4, 74.3, 76.8],
        'color': '#64748b',
    }
    
    # YOLOv3 / YOLOv4 series
    yolo_classic = {
        'names': ['YOLOv3 (416)', 'YOLOv3-SPP (608)', 'YOLOv4-CSP (512)'],
        'lat': [29.0, 48.0, 38.0],
        'map': [79.3, 81.5, 85.7],
        'color': '#a855f7',
    }
    
    # YOLOv5 Family
    yolov5 = {
        'names': ['YOLOv5-n', 'YOLOv5-s', 'YOLOv5-m', 'YOLOv5-l'],
        'lat': [12.0, 24.0, 39.0, 55.0],
        'map': [74.5, 82.1, 85.3, 86.8],
        'color': '#ec4899',
    }
    
    # YOLOv8 Family
    yolov8 = {
        'names': ['YOLOv8-s', 'YOLOv8-m'],
        'lat': [26.5, 44.0],
        'map': [85.8, 87.2],
        'color': '#f97316',
    }
    
    # NovaDet Series (Ours - 11-point official metric)
    novadet_11p = {
        'names': ['NovaDet-Slim (Fused)', 'NovaDet-Bridge', 'NovaDet-Base (12p)', 'NovaDet-TTA'],
        'lat': [43.07, 52.18, 60.51, 115.0],
        'map': [84.05, 83.90, 82.84, 85.46],
        'fps': [23.2, 19.2, 16.5, 2.2],
    }

    # NovaDet Series (Ours - Continuous All-Point Area metric)
    novadet_cont = {
        'names': ['NovaDet-Slim (Fused)', 'NovaDet-Bridge', 'NovaDet-Base (12p)', 'NovaDet-TTA (WBF)'],
        'lat': [43.07, 52.18, 60.51, 115.0],
        'map': [87.81, 87.48, 86.42, 89.70],
        'fps': [23.2, 19.2, 16.5, 2.2],
    }
    
    # -------------------------------------------------------------
    # 2. Grid & Axes Setup
    # -------------------------------------------------------------
    ax.grid(True, linestyle=':', alpha=0.18, color='#94a3b8', zorder=1)
    ax.set_axisbelow(True)
    
    for spine in ax.spines.values():
        spine.set_color('#1e293b')
        spine.set_linewidth(1.2)
        
    ax.set_xlim(5, 125)
    ax.set_ylim(72.0, 92.5)
    
    # -------------------------------------------------------------
    # 3. Plot Classical & YOLO Models
    # -------------------------------------------------------------
    # Classical points
    ax.scatter(classical['lat'], classical['map'], color=classical['color'], s=65, zorder=3, alpha=0.75)
    for name, x, y in zip(classical['names'], classical['lat'], classical['map']):
        ax.annotate(name, (x, y), xytext=(0, -14), textcoords='offset points',
                    fontsize=8.5, color='#94a3b8', ha='center',
                    path_effects=[pe.withStroke(linewidth=2.5, foreground='#090d16')])
                    
    # YOLO Classic
    ax.plot([yolo_classic['lat'][0], yolo_classic['lat'][2]], 
            [yolo_classic['map'][0], yolo_classic['map'][2]], 
            color=yolo_classic['color'], linestyle='--', linewidth=1.5, alpha=0.5, zorder=2)
    ax.scatter(yolo_classic['lat'], yolo_classic['map'], color=yolo_classic['color'], s=75, zorder=3)
    for name, x, y in zip(yolo_classic['names'], yolo_classic['lat'], yolo_classic['map']):
        offset_y = 9 if 'CSP' in name else -15
        ax.annotate(name, (x, y), xytext=(0, offset_y), textcoords='offset points',
                    fontsize=9, color='#c084fc', ha='center', weight='semibold',
                    path_effects=[pe.withStroke(linewidth=3, foreground='#090d16')])

    # YOLOv5 Line
    ax.plot(yolov5['lat'], yolov5['map'], color=yolov5['color'], linestyle='-', linewidth=2.0, alpha=0.7, zorder=2, label='YOLOv5 Family')
    ax.scatter(yolov5['lat'], yolov5['map'], color=yolov5['color'], s=85, zorder=3)
    for name, x, y in zip(yolov5['names'], yolov5['lat'], yolov5['map']):
        offset_x = -16 if 'm' in name else 12
        offset_y = -8 if 'l' in name else 7
        ax.annotate(name, (x, y), xytext=(offset_x, offset_y), textcoords='offset points',
                    fontsize=9, color='#f472b6', ha='left' if offset_x > 0 else 'right', weight='semibold',
                    path_effects=[pe.withStroke(linewidth=3, foreground='#090d16')])

    # YOLOv8 Line
    ax.plot(yolov8['lat'], yolov8['map'], color=yolov8['color'], linestyle='-', linewidth=2.2, alpha=0.85, zorder=2, label='YOLOv8 Family')
    ax.scatter(yolov8['lat'], yolov8['map'], color=yolov8['color'], s=95, zorder=3)
    for name, x, y in zip(yolov8['names'], yolov8['lat'], yolov8['map']):
        ax.annotate(name, (x, y), xytext=(-12, 10), textcoords='offset points',
                    fontsize=9.5, color='#fb923c', ha='right', weight='bold',
                    path_effects=[pe.withStroke(linewidth=3, foreground='#090d16')])

    # -------------------------------------------------------------
    # 4. Plot NovaDet Pareto Frontier (Glowing Highlight)
    # -------------------------------------------------------------
    c_nova = '#06b6d4'   # Neon Cyan
    c_glow = '#22d3ee'
    
    # Outer glow line
    ax.plot(novadet_cont['lat'], novadet_cont['map'], color=c_glow, linewidth=6.5, alpha=0.25, zorder=4)
    # Main solid frontier line
    ax.plot(novadet_cont['lat'], novadet_cont['map'], color=c_nova, linewidth=3.2, zorder=5,
            label='NovaDet (Continuous Area mAP) — Peak Frontier')
    
    # Scatter points with halo rings
    ax.scatter(novadet_cont['lat'], novadet_cont['map'], color='#ffffff', edgecolor=c_nova, linewidth=2.5, s=140, zorder=6)
    
    # Collision-free custom annotations for NovaDet models
    # 1. NovaDet-Slim
    ax.annotate("NovaDet-Slim (Fused)\n87.81% Cont / 84.05% 11p (23.2 FPS)",
                (novadet_cont['lat'][0], novadet_cont['map'][0]),
                xytext=(-45, 20), textcoords='offset points',
                fontsize=9.0, color='#38bdf8', ha='right', weight='bold',
                arrowprops=dict(arrowstyle="->", color='#06b6d4', lw=1.2),
                path_effects=[pe.withStroke(linewidth=3.5, foreground='#090d16')])

    # 2. NovaDet-Bridge
    ax.annotate("NovaDet-Bridge\n87.48% Cont / 83.90% 11p (19.2 FPS)",
                (novadet_cont['lat'][1], novadet_cont['map'][1]),
                xytext=(-10, 26), textcoords='offset points',
                fontsize=9.0, color='#38bdf8', ha='center', weight='bold',
                arrowprops=dict(arrowstyle="->", color='#06b6d4', lw=1.2),
                path_effects=[pe.withStroke(linewidth=3.5, foreground='#090d16')])

    # 3. NovaDet-Base
    ax.annotate("NovaDet-Base (12p)\n86.42% Cont / 82.84% 11p (16.5 FPS)",
                (novadet_cont['lat'][2], novadet_cont['map'][2]),
                xytext=(25, -22), textcoords='offset points',
                fontsize=9.0, color='#38bdf8', ha='left', weight='bold',
                arrowprops=dict(arrowstyle="->", color='#06b6d4', lw=1.2),
                path_effects=[pe.withStroke(linewidth=3.5, foreground='#090d16')])

    # 4. NovaDet-TTA
    ax.annotate("NovaDet-TTA (WBF Ensemble)\n89.70% Cont / 85.46% 11p (Offline)",
                (novadet_cont['lat'][3], novadet_cont['map'][3]),
                xytext=(0, -28), textcoords='offset points',
                fontsize=9.0, color='#38bdf8', ha='center', weight='bold',
                arrowprops=dict(arrowstyle="->", color='#06b6d4', lw=1.2),
                path_effects=[pe.withStroke(linewidth=3.5, foreground='#090d16')])

    # NovaDet Official 11-point Line
    c_11p = '#10b981'  # Neon Emerald
    ax.plot(novadet_11p['lat'], novadet_11p['map'], color=c_11p, linestyle='-.', linewidth=2.2, alpha=0.85, zorder=4,
            label='NovaDet (Official 11-point mAP)')
    ax.scatter(novadet_11p['lat'], novadet_11p['map'], color='#10b981', edgecolor='#ffffff', linewidth=1.5, s=80, zorder=5)

    # -------------------------------------------------------------
    # 5. 90% Milestone Target Line
    # -------------------------------------------------------------
    ax.axhline(90.0, color='#eab308', linestyle=':', linewidth=1.8, alpha=0.75, zorder=2)
    ax.text(12, 90.25, '★ 90.0% mAP Target Barrier', color='#fde047', fontsize=10.0, weight='bold', ha='left',
            path_effects=[pe.withStroke(linewidth=3, foreground='#090d16')])

    # Real-Time Threshold Line (20 FPS = 50ms)
    ax.axvline(50.0, color='#3b82f6', linestyle='--', linewidth=1.4, alpha=0.5, zorder=2)
    ax.text(49.0, 73.0, '20 FPS Real-Time Boundary (50ms)', color='#60a5fa', fontsize=9.0, rotation=90,
            ha='right', va='bottom', path_effects=[pe.withStroke(linewidth=3, foreground='#090d16')])

    # -------------------------------------------------------------
    # 6. Titles, Labels, Legend & Callout Box
    # -------------------------------------------------------------
    ax.set_title("PASCAL VOC Pareto Frontier: NovaDet vs. YOLO Family & Classical Detectors",
                 fontsize=16.5, weight='bold', color='#f8fafc', pad=22)
    ax.set_xlabel("Inference Latency per Frame (ms)  [Lower is Faster]", fontsize=12, weight='semibold', color='#cbd5e1', labelpad=12)
    ax.set_ylabel("PASCAL VOC 2007 Test mAP@0.5 (%)  [Higher is Better]", fontsize=12, weight='semibold', color='#cbd5e1', labelpad=12)
    
    # Custom Legend
    legend = ax.legend(loc='lower right', frameon=True, facecolor='#0f172a', edgecolor='#334155',
                       fontsize=10.0, labelcolor='#f1f5f9', borderpad=0.8)
    legend.get_frame().set_linewidth(1.2)
    
    # Tight layout first to establish final coordinate bounds
    plt.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    leg_frame = legend.get_frame().get_window_extent(renderer)

    # Callout Info Box (square box aligned cleanly with legend)
    callout_text = (
        "EMPIRICAL BENCHMARKS (VOC 2007 TEST)\n"
        "• Hardware: Apple Silicon MPS (Native 576x576)\n"
        "• NovaDet-Slim (Fused): 87.81% Cont / 84.05% 11p @ 23.2 FPS (43.1ms)\n"
        "• NovaDet-Bridge: 87.48% Cont / 83.90% 11p @ 19.2 FPS (52.2ms)\n"
        "• NovaDet-Base (12p): 86.42% Cont / 82.84% 11p @ 16.5 FPS (60.5ms)\n"
        "• NovaDet-TTA: 89.70% Cont / 85.46% 11p (Multi-Scale WBF)"
    )
    t = ax.text(0.5, 0.05, callout_text, transform=ax.transAxes,
                fontsize=8.0, ha='right', va='bottom', color='#e2e8f0',
                bbox=dict(boxstyle='square,pad=0.5', facecolor='#0b1329', edgecolor='#0284c7', alpha=0.92, linewidth=1.1))

    fig.canvas.draw()
    box_patch = t.get_bbox_patch().get_window_extent(renderer)

    margin_right = ax.bbox.x1 - leg_frame.x1
    target_x1 = leg_frame.x0 - margin_right
    x_shift = (target_x1 - box_patch.x1) / ax.bbox.width
    y_shift = (leg_frame.y0 - box_patch.y0) / ax.bbox.height

    curr_x, curr_y = t.get_position()
    t.set_position((curr_x + x_shift, curr_y + y_shift))

    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()
    
    # Copy to artifact dir for instant view
    if ARTIFACT_DIR.exists():
        shutil.copy2(OUTPUT_PNG, ARTIFACT_DIR / "pareto_voc_dark.png")
    
    print(f"✅ Generated Pareto Frontier Comparison Plot successfully: {OUTPUT_PNG}")


if __name__ == "__main__":
    generate_pareto_chart()
