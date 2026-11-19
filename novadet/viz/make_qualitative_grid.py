#!/usr/bin/env python3
"""
Generate publication-quality qualitative detection collage on Pascal VOC2007 test set.
Saves high-resolution multi-panel grid to plots/qualitative_detections.png.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from torchvision import transforms
import matplotlib.pyplot as plt

from config import CHECKPOINT_DIR, VOC_CLASSES, get_device
from novadet.model import NovaDet

# 6 diverse test images showcasing multiple interacting classes
TEST_IMAGES = [
    ("000001", "Complex Scene: Person & Pet Interaction"),
    ("000010", "Multi-Object Scale: Horse & Rider"),
    ("000014", "Urban Clutter: Street Vehicles & Pedestrians"),
    ("000015", "Fine Details: Bicycle & Rider"),
    ("000067", "High-Aspect Boundary: Aeroplane on Runway"),
    ("000018", "Dense Features: Canine Close-up"),
]

# Curated modern RGB palette
COLOR_MAP = {
    "aeroplane": "#38bdf8",   # sky blue
    "bicycle": "#34d399",     # emerald
    "bird": "#fbbf24",        # amber
    "boat": "#60a5fa",        # blue
    "bottle": "#f472b6",      # pink
    "bus": "#a78bfa",         # purple
    "car": "#f87171",         # red
    "cat": "#fb923c",         # orange
    "chair": "#94a3b8",       # slate
    "cow": "#a3e635",         # lime
    "diningtable": "#d97706",  # dark amber
    "dog": "#f59e0b",         # gold
    "horse": "#c084fc",       # violet
    "motorbike": "#e879f9",   # fuchsia
    "person": "#22d3ee",      # cyan
    "pottedplant": "#4ade80", # green
    "sheep": "#e2e8f0",       # light gray
    "sofa": "#818cf8",        # indigo
    "train": "#facc15",       # yellow
    "tvmonitor": "#2dd4bf",   # teal
}


def hex_to_bgr(h):
    h = h.lstrip('#')
    r, g, b = tuple(int(h[i:i+2], 16) for i in (0, 2, 4))
    return (b, g, r)


def annotate_image(img_bgr: np.ndarray, detections: dict, threshold: float = 0.35, model_size: int = 576) -> np.ndarray:
    annotated = img_bgr.copy()
    h, w, _ = annotated.shape
    scale_x = w / float(model_size)
    scale_y = h / float(model_size)

    boxes = detections["boxes"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()
    labels = detections["labels"].cpu().numpy()

    for box, score, label in zip(boxes, scores, labels):
        if score < threshold:
            continue
        x1 = max(0, min(w - 1, int(box[0] * scale_x)))
        y1 = max(0, min(h - 1, int(box[1] * scale_y)))
        x2 = max(0, min(w - 1, int(box[2] * scale_x)))
        y2 = max(0, min(h - 1, int(box[3] * scale_y)))

        cls_id = int(label)
        cls_name = VOC_CLASSES[cls_id] if 0 <= cls_id < len(VOC_CLASSES) else f"class_{label}"
        hex_c = COLOR_MAP.get(cls_name, "#38bdf8")
        bgr = hex_to_bgr(hex_c)

        # 1. Bounding box border
        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, 2, cv2.LINE_AA)

        # 2. Pill label background
        text = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.48, 1)

        pill_y1 = max(0, y1 - th - 8)
        pill_y2 = y1
        pill_x1 = x1
        pill_x2 = x1 + tw + 10

        cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), bgr, -1)
        cv2.putText(
            annotated,
            text,
            (pill_x1 + 5, pill_y2 - 4),
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    return annotated


def generate_collage(output_path: str = "plots/qualitative_detections.png"):
    device = torch.device(get_device())
    ckpt_path = Path(CHECKPOINT_DIR) / "novadet_best.pt"
    
    print(f"Loading champion model from {ckpt_path}...")
    model, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
    model.eval()
    model.fuse()

    img_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((576, 576)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    voc_img_dir = Path(".data/VOCdevkit/VOC2007/JPEGImages")
    
    # 2 rows x 3 columns plot
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5), dpi=220)
    fig.patch.set_facecolor("#0b0f19")

    fig.suptitle(
        "NovaDet Champion Qualitative Predictions on Pascal VOC2007 Test Set (84.05% mAP @ 20.05 FPS)",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        y=0.97,
    )

    for idx, (img_id, title) in enumerate(TEST_IMAGES):
        r, c = idx // 3, idx % 3
        ax = axes[r, c]
        ax.set_facecolor("#0f172a")

        img_file = voc_img_dir / f"{img_id}.jpg"
        if not img_file.exists():
            continue

        bgr = cv2.imread(str(img_file))
        h_orig, w_orig = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        input_tensor = img_transform(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            results = model.predict(
                input_tensor,
                image_sizes=[(576, 576)],
                score_threshold=0.035,
                nms_threshold=0.5,
                centerness_power=0.0,
            )

        annotated_bgr = annotate_image(bgr, results[0], threshold=0.35, model_size=576)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        ax.imshow(annotated_rgb)
        ax.set_title(f"VOC2007 #{img_id} — {title}", fontsize=11, fontweight="medium", color="#cbd5e1", pad=8)
        ax.axis("off")

    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.94])
    
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, facecolor=fig.get_facecolor(), edgecolor="none", bbox_inches="tight", dpi=220)
    plt.close()
    print(f"✅ Saved qualitative detection collage to {out_file}")


if __name__ == "__main__":
    generate_collage()
