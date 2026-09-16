"""
NovaDet Plotting - Auto-updating benchmark visualization.

Generates publication-quality plots from training run history:
- mAP over runs
- Loss curves
- Per-class AP heatmap
- FPS over runs
- Combined dashboard
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import PLOTS_DIR, BENCHMARK_FILE, VOC_CLASSES


# Style configuration
plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor': '#16213e',
    'axes.edgecolor': '#e94560',
    'axes.labelcolor': '#eee',
    'text.color': '#eee',
    'xtick.color': '#aaa',
    'ytick.color': '#aaa',
    'grid.color': '#333',
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 11,
})

ACCENT_COLOR = '#e94560'
SECONDARY_COLOR = '#0f3460'
TERTIARY_COLOR = '#533483'
HIGHLIGHT_COLOR = '#00d2ff'


def load_benchmark_data(path: str = None) -> list[dict]:
    """Load benchmark data from JSON."""
    path = path or str(BENCHMARK_FILE)
    if not Path(path).exists():
        return []
    with open(path) as f:
        return json.load(f)


def plot_map_over_runs(data: list[dict] = None, save_path: str = None):
    """Plot mAP progression over training runs."""
    data = data or load_benchmark_data()
    if not data:
        return
    
    save_path = save_path or str(PLOTS_DIR / "map_over_runs.png")
    
    runs = [d.get('run_id', i+1) for i, d in enumerate(data)]
    maps = [d.get('mAP', 0) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(runs, maps, color=ACCENT_COLOR, linewidth=2, marker='o', markersize=8,
            markerfacecolor=HIGHLIGHT_COLOR, markeredgecolor=ACCENT_COLOR, label='mAP@0.5')
    
    # Fill area under curve
    ax.fill_between(runs, maps, alpha=0.15, color=ACCENT_COLOR)
    
    # Best mAP marker
    if maps:
        best_idx = np.argmax(maps)
        ax.annotate(f'Best: {maps[best_idx]:.4f}',
                    xy=(runs[best_idx], maps[best_idx]),
                    xytext=(10, 15), textcoords='offset points',
                    fontsize=12, fontweight='bold', color=HIGHLIGHT_COLOR,
                    arrowprops=dict(arrowstyle='->', color=HIGHLIGHT_COLOR))
    
    ax.set_xlabel('Run #', fontsize=13)
    ax.set_ylabel('mAP@0.5', fontsize=13)
    ax.set_title('NovaDet — Model Accuracy Over Training Runs', fontsize=15, fontweight='bold')
    ax.grid(True)
    ax.legend(loc='lower right', fontsize=11)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved: {save_path}")


def plot_loss_over_runs(data: list[dict] = None, save_path: str = None):
    """Plot training loss over runs."""
    data = data or load_benchmark_data()
    if not data:
        return
    
    save_path = save_path or str(PLOTS_DIR / "loss_over_runs.png")
    
    runs = [d.get('run_id', i+1) for i, d in enumerate(data)]
    losses = [d.get('avg_loss', 0) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(runs, losses, color='#e94560', linewidth=2, marker='s', markersize=7,
            markerfacecolor='#ff6b6b', label='Avg Loss')
    ax.fill_between(runs, losses, alpha=0.15, color='#e94560')
    
    ax.set_xlabel('Run #', fontsize=13)
    ax.set_ylabel('Average Loss', fontsize=13)
    ax.set_title('NovaDet — Training Loss Over Runs', fontsize=15, fontweight='bold')
    ax.grid(True)
    ax.legend(loc='upper right', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved: {save_path}")


def plot_fps_over_runs(data: list[dict] = None, save_path: str = None):
    """Plot inference speed (FPS) over runs."""
    data = data or load_benchmark_data()
    if not data:
        return
    
    save_path = save_path or str(PLOTS_DIR / "fps_over_runs.png")
    
    runs = [d.get('run_id', i+1) for i, d in enumerate(data)]
    fps = [d.get('fps', 0) for d in data]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.bar(runs, fps, color=TERTIARY_COLOR, edgecolor=ACCENT_COLOR, alpha=0.8, label='FPS')
    
    ax.set_xlabel('Run #', fontsize=13)
    ax.set_ylabel('FPS', fontsize=13)
    ax.set_title('NovaDet — Inference Speed Over Runs', fontsize=15, fontweight='bold')
    ax.grid(True, axis='y')
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved: {save_path}")


def plot_per_class_ap(data: list[dict] = None, save_path: str = None):
    """Plot per-class AP for the latest run."""
    data = data or load_benchmark_data()
    if not data:
        return
    
    save_path = save_path or str(PLOTS_DIR / "per_class_ap.png")
    
    # Get latest run with per-class data
    latest = data[-1]
    per_class = latest.get('per_class_ap', {})
    
    if not per_class:
        return
    
    classes = list(per_class.keys())
    aps = [per_class[c].get('AP', 0) if isinstance(per_class[c], dict) else per_class[c] for c in classes]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = [ACCENT_COLOR if ap > np.mean(aps) else SECONDARY_COLOR for ap in aps]
    bars = ax.barh(classes, aps, color=colors, edgecolor='#444', height=0.7)
    
    ax.set_xlabel('Average Precision', fontsize=13)
    ax.set_title(f'NovaDet — Per-Class AP (Run {latest.get("run_id", "?")})',
                fontsize=15, fontweight='bold')
    ax.set_xlim(0, 1.0)
    ax.grid(True, axis='x')
    
    # Value labels
    for bar, ap in zip(bars, aps):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{ap:.3f}', va='center', fontsize=9, color='#ccc')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved: {save_path}")


def plot_dashboard(data: list[dict] = None, save_path: str = None):
    """Combined 2×2 dashboard with all metrics."""
    data = data or load_benchmark_data()
    if not data:
        return
    
    save_path = save_path or str(PLOTS_DIR / "dashboard.png")
    
    runs = [d.get('run_id', i+1) for i, d in enumerate(data)]
    maps = [d.get('mAP', 0) for d in data]
    losses = [d.get('avg_loss', 0) for d in data]
    fps = [d.get('fps', 0) for d in data]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('NovaDet — Training Dashboard', fontsize=18, fontweight='bold', y=0.98)
    
    # mAP
    ax = axes[0, 0]
    ax.plot(runs, maps, color=ACCENT_COLOR, linewidth=2, marker='o', markersize=6)
    ax.fill_between(runs, maps, alpha=0.15, color=ACCENT_COLOR)
    ax.set_title('mAP@0.5', fontsize=14, fontweight='bold')
    ax.set_xlabel('Run #')
    ax.set_ylabel('mAP')
    ax.grid(True)
    
    # Loss
    ax = axes[0, 1]
    ax.plot(runs, losses, color='#ff6b6b', linewidth=2, marker='s', markersize=6)
    ax.fill_between(runs, losses, alpha=0.15, color='#ff6b6b')
    ax.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax.set_xlabel('Run #')
    ax.set_ylabel('Loss')
    ax.grid(True)
    
    # FPS
    ax = axes[1, 0]
    ax.bar(runs, fps, color=TERTIARY_COLOR, edgecolor=ACCENT_COLOR, alpha=0.8)
    ax.set_title('Inference Speed', fontsize=14, fontweight='bold')
    ax.set_xlabel('Run #')
    ax.set_ylabel('FPS')
    ax.grid(True, axis='y')
    
    # Summary stats
    ax = axes[1, 1]
    ax.axis('off')
    
    best_map = max(maps) if maps else 0
    latest_loss = losses[-1] if losses else 0
    avg_fps = np.mean(fps) if fps else 0
    
    summary_text = (
        f"📊 Training Summary\n"
        f"{'─'*30}\n"
        f"Total Runs:     {len(data)}\n"
        f"Best mAP@0.5:   {best_map:.4f}\n"
        f"Latest Loss:    {latest_loss:.4f}\n"
        f"Avg FPS:        {avg_fps:.1f}\n"
        f"{'─'*30}\n"
        f"{'🟢 Model is learning!' if len(maps) > 1 and maps[-1] > maps[0] else '🔄 Training...'}"
    )
    
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
            fontsize=14, fontfamily='monospace', verticalalignment='center',
            bbox=dict(boxstyle='round,pad=1', facecolor='#16213e', edgecolor=ACCENT_COLOR, alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📊 Saved: {save_path}")


def generate_all_plots(data: list[dict] = None):
    """Generate all plots from benchmark data."""
    data = data or load_benchmark_data()
    if not data:
        print("⚠️ No benchmark data found. Run training first.")
        return
    
    print("\n📊 Generating plots...")
    plot_map_over_runs(data)
    plot_loss_over_runs(data)
    plot_fps_over_runs(data)
    plot_per_class_ap(data)
    plot_dashboard(data)
    print("✅ All plots generated!\n")


if __name__ == '__main__':
    generate_all_plots()
