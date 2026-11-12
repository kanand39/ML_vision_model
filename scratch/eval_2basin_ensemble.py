"""
Official VOC2007 Test Benchmark: Dual-Basin WBF Ensemble (NovaDet-Slim v2 + NovaDet-Pro).

Combines two independently COCO-pretrained ResNet-50 detection basins:
  1. NovaDet-Slim v2 (FasterRCNN_v2 COCO detection pretraining)
  2. NovaDet-Pro     (MaskRCNN_v2 COCO instance-mask pretraining, trained @ 640px)

Merges predictions via Weighted Box Fusion (WBF) over all 4,952 official VOC2007 test images.
"""

import sys
import json
import time
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from novadet.model import NovaDet
from novadet.tta import weighted_box_fusion, hflip_boxes
from novadet.data.dataloader import create_test_dataloader
from novadet.engine.evaluator import Evaluator
from config import get_device


class DualBasinEnsembleModel(torch.nn.Module):
    """Wraps two NovaDet models with Weighted Box Fusion (WBF) and optional horizontal flips."""

    def __init__(
        self,
        model_a: torch.nn.Module,
        model_b: torch.nn.Module,
        score_threshold: float = 0.035,
        nms_threshold: float = 0.55,
        wbf_iou: float = 0.55,
        use_flips: bool = False,
    ):
        super().__init__()
        self.model_a = model_a
        self.model_b = model_b
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.wbf_iou = wbf_iou
        self.use_flips = use_flips

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        image_sizes: list[tuple[int, int]] = None,
        score_threshold: float = None,
        nms_threshold: float = None,
        centerness_power: float = None,
        nms_mode: str = "hard",
        soft_nms_sigma: float = 0.5,
        soft_nms_min_score: float = 0.001,
        max_detections: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        self.model_a.eval()
        self.model_b.eval()
        B, _, H, W = images.shape
        device = images.device
        sc_thr = score_threshold if score_threshold is not None else self.score_threshold
        nms_thr = nms_threshold if nms_threshold is not None else self.nms_threshold

        if image_sizes is None:
            image_sizes = [(H, W)] * B

        # Batch inference for both basins on original images
        dets_a = self.model_a.predict(
            images,
            image_sizes=image_sizes,
            score_threshold=sc_thr,
            nms_threshold=nms_thr,
            centerness_power=centerness_power,
            nms_mode=nms_mode,
            max_detections=max_detections,
        )
        dets_b = self.model_b.predict(
            images,
            image_sizes=image_sizes,
            score_threshold=sc_thr,
            nms_threshold=nms_thr,
            centerness_power=centerness_power,
            nms_mode=nms_mode,
            max_detections=max_detections,
        )

        if self.use_flips:
            flipped = torch.flip(images, dims=[3])
            dets_a_flip = self.model_a.predict(
                flipped,
                image_sizes=image_sizes,
                score_threshold=sc_thr,
                nms_threshold=nms_thr,
                centerness_power=centerness_power,
                nms_mode=nms_mode,
                max_detections=max_detections,
            )
            dets_b_flip = self.model_b.predict(
                flipped,
                image_sizes=image_sizes,
                score_threshold=sc_thr,
                nms_threshold=nms_thr,
                centerness_power=centerness_power,
                nms_mode=nms_mode,
                max_detections=max_detections,
            )

        batch_fused = []
        for idx in range(B):
            orig_h, orig_w = image_sizes[idx]
            cand_boxes = [dets_a[idx]["boxes"].cpu(), dets_b[idx]["boxes"].cpu()]
            cand_scores = [dets_a[idx]["scores"].cpu(), dets_b[idx]["scores"].cpu()]
            cand_labels = [dets_a[idx]["labels"].cpu(), dets_b[idx]["labels"].cpu()]

            if self.use_flips:
                cand_boxes.append(hflip_boxes(dets_a_flip[idx]["boxes"].cpu(), width=orig_w))
                cand_scores.append(dets_a_flip[idx]["scores"].cpu())
                cand_labels.append(dets_a_flip[idx]["labels"].cpu())

                cand_boxes.append(hflip_boxes(dets_b_flip[idx]["boxes"].cpu(), width=orig_w))
                cand_scores.append(dets_b_flip[idx]["scores"].cpu())
                cand_labels.append(dets_b_flip[idx]["labels"].cpu())

            wbf_boxes, wbf_scores, wbf_labels = weighted_box_fusion(
                cand_boxes,
                cand_scores,
                cand_labels,
                iou_threshold=self.wbf_iou,
                score_threshold=sc_thr,
                max_detections=max_detections,
            )
            if wbf_boxes.numel() > 0:
                wbf_boxes[:, [0, 2]].clamp_(min=0, max=orig_w)
                wbf_boxes[:, [1, 3]].clamp_(min=0, max=orig_h)

            batch_fused.append({
                "boxes": wbf_boxes.to(device),
                "scores": wbf_scores.to(device),
                "labels": wbf_labels.to(device),
            })

        return batch_fused


def main():
    parser = argparse.ArgumentParser(description="Official VOC2007 Dual-Basin WBF Ensemble Eval")
    parser.add_argument("--ckpt-a", type=str, default="checkpoints/novadet_v2_best.pt")
    parser.add_argument("--ckpt-b", type=str, default="checkpoints/novadet_pro_best.pt")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--score-threshold", type=float, default=0.025)
    parser.add_argument("--nms-threshold", type=float, default=0.55)
    parser.add_argument("--wbf-iou", type=float, default=0.55)
    parser.add_argument("--flips", action="store_true", help="Include horizontal flip views (4-view WBF)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=str, default="official_test_2basin_wbf_640.json")
    args = parser.parse_args()

    device = torch.device(get_device())
    print(f"\n{'='*70}")
    print("🔬 OFFICIAL VOC2007 TEST: 2-BASIN WBF ENSEMBLE (FasterRCNN_v2 + MaskRCNN_v2)")
    print(f"Device: {device} | Size: {args.image_size}x{args.image_size} | Views: {'4 (2 models x 2 flips)' if args.flips else '2 (2 models)'}")
    print(f"score_threshold: {args.score_threshold} | nms_threshold: {args.nms_threshold} | wbf_iou: {args.wbf_iou}")
    print(f"{'='*70}\n")

    model_a, _ = NovaDet.load_checkpoint(str(PROJECT_ROOT / args.ckpt_a), device=device)
    model_b, _ = NovaDet.load_checkpoint(str(PROJECT_ROOT / args.ckpt_b), device=device)
    ensemble = DualBasinEnsembleModel(
        model_a=model_a,
        model_b=model_b,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        wbf_iou=args.wbf_iou,
        use_flips=args.flips,
    ).to(device)
    ensemble.eval()

    loader = create_test_dataloader(
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=2,
        keep_difficult=True,
    )
    evaluator = Evaluator(
        num_classes=20,
        iou_threshold=0.5,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
        centerness_power=0.0,
        device=device,
        use_07_metric=True,
    )

    t0 = time.time()
    results = evaluator.evaluate(ensemble, loader, max_batches=None)
    elapsed = time.time() - t0

    out_path = PROJECT_ROOT / args.output
    clean_results = {
        "ensemble": ["novadet_v2_best.pt (FasterRCNN_v2)", "novadet_pro_best.pt (MaskRCNN_v2)"],
        "image_size": args.image_size,
        "use_flips": args.flips,
        "score_threshold": args.score_threshold,
        "nms_threshold": args.nms_threshold,
        "wbf_iou": args.wbf_iou,
        "total_images": results["total_images"],
        "eval_time_sec": elapsed,
        "fps": results["fps"],
        "mAP_11point": results["mAP_11point"],
        "mAP_continuous": results["mAP_continuous"],
        "per_class": results["per_class"],
    }
    with open(out_path, "w") as f:
        json.dump(clean_results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"🏁 2-BASIN WBF ENSEMBLE RESULTS ({args.image_size}x{args.image_size})")
    print(f"{'='*70}")
    print(f"Total Test Images:          {results['total_images']}")
    print(f"Total Evaluation Time:     {elapsed:.1f}s ({results['fps']:.2f} FPS)")
    print(f"Official 11-point mAP:     {results['mAP_11point']:.4f} ({results['mAP_11point']*100:.2f}%)")
    print(f"Continuous Area mAP:       {results['mAP_continuous']:.4f} ({results['mAP_continuous']*100:.2f}%)")
    print(f"Saved report to: {out_path}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()

