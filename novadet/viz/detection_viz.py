"""
NovaDet Detection Visualization.

Draws bounding boxes on images with labels and scores.
Supports side-by-side GT vs prediction comparison.
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import VOC_CLASSES, PLOTS_DIR
from novadet.data.transforms import IMAGENET_MEAN, IMAGENET_STD


# Color palette for classes
CLASS_COLORS = plt.cm.tab20(np.linspace(0, 1, 20))


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized tensor back to displayable image."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    
    img = tensor.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img


def draw_detections(
    image: np.ndarray,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor = None,
    ax=None,
    title: str = "",
    label_offset: int = 0,
):
    """
    Draw bounding boxes with labels on image.
    
    Args:
        image: (H, W, 3) numpy array
        boxes: (N, 4) boxes [x1, y1, x2, y2]
        labels: (N,) labels (0-indexed for predictions, 1-indexed for GT)
        scores: Optional (N,) confidence scores
        ax: matplotlib axes (creates if None)
        title: Plot title
        label_offset: Add to label index for class name lookup
    """
    if ax is None:
        fig, ax = plt.subplots(1, figsize=(10, 10))
    
    ax.imshow(image)
    ax.set_title(title, fontsize=14, fontweight='bold', color='#eee')
    ax.axis('off')
    
    boxes = boxes.cpu()
    labels = labels.cpu()
    if scores is not None:
        scores = scores.cpu()
    
    for i in range(boxes.shape[0]):
        x1, y1, x2, y2 = boxes[i]
        label_idx = labels[i].item() + label_offset
        
        color = CLASS_COLORS[label_idx % 20]
        
        # Draw box
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)
        
        # Label text
        cls_name = VOC_CLASSES[label_idx % len(VOC_CLASSES)]
        if scores is not None:
            text = f"{cls_name}: {scores[i]:.2f}"
        else:
            text = cls_name
        
        ax.text(x1, y1 - 5, text, fontsize=9, fontweight='bold',
                color='white', bbox=dict(boxstyle='round,pad=0.2',
                facecolor=color, alpha=0.8))
    
    return ax


def visualize_predictions(
    images: torch.Tensor,
    targets: list[dict],
    predictions: list[dict],
    save_dir: str = None,
    max_images: int = 4,
):
    """
    Create side-by-side GT vs prediction visualizations.
    
    Args:
        images: (B, 3, H, W) batch tensor
        targets: List of GT dicts with 'boxes', 'labels'
        predictions: List of prediction dicts from model.predict()
        save_dir: Directory to save images
        max_images: Maximum number of images to visualize
    """
    save_dir = save_dir or str(PLOTS_DIR / "sample_detections")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    num_images = min(images.shape[0], max_images)
    
    fig, axes = plt.subplots(num_images, 2, figsize=(16, 8 * num_images))
    fig.patch.set_facecolor('#1a1a2e')
    
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_images):
        img = denormalize_image(images[i])
        
        # Ground Truth
        gt_boxes = targets[i]['boxes']
        gt_labels = targets[i]['labels']
        draw_detections(img, gt_boxes, gt_labels, ax=axes[i, 0],
                       title=f"Ground Truth ({gt_boxes.shape[0]} objects)", label_offset=-1)
        
        # Predictions
        pred_boxes = predictions[i]['boxes']
        pred_labels = predictions[i]['labels']
        pred_scores = predictions[i]['scores']
        draw_detections(img, pred_boxes, pred_labels, pred_scores,
                       ax=axes[i, 1],
                       title=f"Predictions ({pred_boxes.shape[0]} detections)")
    
    plt.tight_layout()
    save_path = str(Path(save_dir) / "comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"📸 Saved detection visualization: {save_path}")
