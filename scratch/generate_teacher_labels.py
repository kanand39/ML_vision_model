#!/usr/bin/env python3
"""
Generate Offline Pseudo-Labels on clean_0712 using 4-View 2-Basin WBF Ensemble.

Combines NovaDet-Slim v2 (FasterRCNN_v2) and NovaDet-Pro (MaskRCNN_v2) with
horizontal flip TTA at 640x640.

Saves compressed JSON cache to data/teacher_pseudo_labels_0712.json with schema:
{
  "<year>_<image_id>": {
    "boxes": [[x1, y1, x2, y2], ...],       # unpadded original image coordinates
    "scores": [float, ...],
    "labels": [int, ...]                     # 1-indexed (matching VOCDataset target['labels'])
  }
}
"""

import sys
import json
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
import torchvision.transforms.functional as TF

from novadet.model import NovaDet
from novadet.tta import weighted_box_fusion, hflip_boxes
from novadet.data.voc_dataset import VOCDataset
from novadet.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from config import get_device


class Clean0712RawDataset(Dataset):
    """Loads raw original PIL images and metadata for clean_0712 (14,041 images)."""

    def __init__(self, root: str = None, image_size: int = 640):
        self.image_size = image_size
        ds07 = VOCDataset(year="2007", image_set="train", download=False, root=root)
        ds12 = VOCDataset(year="2012", image_set="trainval", download=False, root=root)
        self.datasets = [ds07, ds12]
        self.samples = []
        for d_idx, ds in enumerate(self.datasets):
            for i in range(len(ds)):
                self.samples.append((d_idx, i))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        d_idx, sample_idx = self.samples[idx]
        ds = self.datasets[d_idx]
        year = ds.year
        img_stem = Path(ds.voc.images[sample_idx]).stem
        key = f"{year}_{img_stem}"

        image, _ = ds.voc[sample_idx]  # PIL Image
        orig_w, orig_h = image.size

        # Preprocess for model input: scale preserving aspect ratio, pad to square
        scale = self.image_size / max(orig_w, orig_h)
        new_w = int(orig_w * scale)
        new_h = int(orig_h * scale)
        img_resized = TF.resize(image, [new_h, new_w])
        pad_w = self.image_size - new_w
        pad_h = self.image_size - new_h
        img_padded = TF.pad(img_resized, [0, 0, pad_w, pad_h], fill=128)

        img_tensor = TF.to_tensor(img_padded)
        img_norm = TF.normalize(img_tensor, IMAGENET_MEAN, IMAGENET_STD)

        return {
            "key": key,
            "image": img_norm,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "scale": scale,
        }


def raw_collate(batch: list) -> dict:
    images = torch.stack([b["image"] for b in batch], dim=0)
    keys = [b["key"] for b in batch]
    orig_w = [b["orig_w"] for b in batch]
    orig_h = [b["orig_h"] for b in batch]
    scales = [b["scale"] for b in batch]
    return {
        "images": images,
        "keys": keys,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scales": scales,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Generate Teacher Pseudo-Labels")
    parser.add_argument("--ckpt-a", type=str, default="checkpoints/novadet_v2_best.pt")
    parser.add_argument("--ckpt-b", type=str, default="checkpoints/novadet_pro_best.pt")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.035)
    parser.add_argument("--nms-threshold", type=float, default=0.55)
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--output", type=str, default="data/teacher_pseudo_labels_0712.json")
    parser.add_argument("--max-samples", type=int, default=None, help="Debug smoke test limit")
    args = parser.parse_args()

    device = torch.device(get_device())
    print(f"\n{'='*70}")
    print("🔥 OFFLINE TEACHER PSEUDO-LABEL GENERATION: 4-VIEW 2-BASIN WBF")
    print(f"Device: {device} | Size: {args.image_size}x{args.image_size} | Batch Size: {args.batch_size}")
    print(f"Ckpt A (FasterRCNN_v2): {args.ckpt_a}")
    print(f"Ckpt B (MaskRCNN_v2):   {args.ckpt_b}")
    print(f"Score Thresh: {args.score_threshold} | NMS Thresh: {args.nms_threshold} | WBF IoU: {args.wbf_iou}")
    print(f"{'='*70}\n")

    model_a, _ = NovaDet.load_checkpoint(str(PROJECT_ROOT / args.ckpt_a), device=device)
    model_b, _ = NovaDet.load_checkpoint(str(PROJECT_ROOT / args.ckpt_b), device=device)
    model_a.eval()
    model_b.eval()

    dataset = Clean0712RawDataset(image_size=args.image_size)
    if args.max_samples:
        dataset.samples = dataset.samples[: args.max_samples]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=raw_collate,
    )

    teacher_cache = {}
    t0 = time.time()
    total_dets = 0

    for batch in tqdm(loader, desc="Generating Teacher Labels"):
        images = batch["images"].to(device)
        B, _, H, W = images.shape
        img_sizes = [(H, W)] * B

        # Forward Model A & B on standard view
        dets_a = model_a.predict(
            images,
            image_sizes=img_sizes,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )
        dets_b = model_b.predict(
            images,
            image_sizes=img_sizes,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )

        # Forward Model A & B on horizontally flipped view
        flipped = torch.flip(images, dims=[3])
        dets_a_flip = model_a.predict(
            flipped,
            image_sizes=img_sizes,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )
        dets_b_flip = model_b.predict(
            flipped,
            image_sizes=img_sizes,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )

        for i in range(B):
            key = batch["keys"][i]
            ow = batch["orig_w"][i]
            oh = batch["orig_h"][i]
            scale = batch["scales"][i]

            cand_boxes = [
                dets_a[i]["boxes"].cpu(),
                dets_b[i]["boxes"].cpu(),
                hflip_boxes(dets_a_flip[i]["boxes"].cpu(), width=W),
                hflip_boxes(dets_b_flip[i]["boxes"].cpu(), width=W),
            ]
            cand_scores = [
                dets_a[i]["scores"].cpu(),
                dets_b[i]["scores"].cpu(),
                dets_a_flip[i]["scores"].cpu(),
                dets_b_flip[i]["scores"].cpu(),
            ]
            cand_labels = [
                dets_a[i]["labels"].cpu(),
                dets_b[i]["labels"].cpu(),
                dets_a_flip[i]["labels"].cpu(),
                dets_b_flip[i]["labels"].cpu(),
            ]

            wbf_boxes, wbf_scores, wbf_labels = weighted_box_fusion(
                cand_boxes,
                cand_scores,
                cand_labels,
                iou_threshold=args.wbf_iou,
                score_threshold=args.score_threshold,
                max_detections=100,
            )

            # Unscale back to original image coordinates: box / scale
            if wbf_boxes.numel() > 0:
                wbf_boxes = wbf_boxes / scale
                wbf_boxes[:, [0, 2]].clamp_(min=0, max=ow)
                wbf_boxes[:, [1, 3]].clamp_(min=0, max=oh)
                boxes_list = wbf_boxes.round().tolist()
                scores_list = [round(float(s), 4) for s in wbf_scores]
                labels_list = [int(lbl) for lbl in wbf_labels]
            else:
                boxes_list = []
                scores_list = []
                labels_list = []

            total_dets += len(boxes_list)
            teacher_cache[key] = {
                "boxes": boxes_list,
                "scores": scores_list,
                "labels": labels_list,
            }

    elapsed = time.time() - t0
    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(teacher_cache, f)

    file_size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n{'='*70}")
    print(f"✅ Generated teacher cache for {len(teacher_cache)} images in {elapsed:.1f}s ({len(teacher_cache)/elapsed:.2f} img/s)")
    print(f"Total detections: {total_dets} (avg {total_dets/len(teacher_cache):.2f}/img)")
    print(f"Saved to: {out_path} ({file_size_mb:.2f} MB)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
