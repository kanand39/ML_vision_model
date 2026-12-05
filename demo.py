#!/usr/bin/env python3
"""
NovaDet Real-Time Visual Demo (Webcam, Video & Image Stream).

Interactive anchor-free object detection powered by the champion NovaDet-Slim model.

Usage:
    python demo.py                            # Default: MacBook FaceTime camera (device 0)
    python demo.py --source 1                 # External camera (e.g. Logitech Brio)
    python demo.py --source path/to/video.mp4 # Video file playback
    python demo.py --source path/to/image.jpg # Single image prediction
    python demo.py --image-size 512           # Ultra-fast mode (>30 FPS)
    python demo.py --no-fuse                  # Run without Conv+BN fusion

Interactive Controls in Webcam Window:
    [ / ]   : Decrease / Increase confidence threshold by 0.05
    t       : Toggle ByteTrack persistent IDs & motion trails live
    s       : Save high-resolution snapshot with detections to 'detections/'
    f       : Toggle Conv+BN fusion live
    q / ESC : Exit demo
"""

import argparse
import select
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from torchvision import transforms

from config import CHECKPOINT_DIR, VOC_CLASSES, get_device
from novadet.model import NovaDet
from novadet.runtime import CoreMLDetector, ONNXDetector
from novadet.tracker import ByteTracker

# ─── Curated Modern Palette for Pascal VOC (20 Classes) ──────────────────────
# Hex colors mapped to BGR for OpenCV
CLASS_HEX_COLORS = [
    "#38bdf8",  # aeroplane: sky blue
    "#34d399",  # bicycle: emerald
    "#fbbf24",  # bird: amber
    "#60a5fa",  # boat: blue
    "#f472b6",  # bottle: pink
    "#a78bfa",  # bus: purple
    "#f87171",  # car: red
    "#fb923c",  # cat: orange
    "#94a3b8",  # chair: slate
    "#a3e635",  # cow: lime
    "#d97706",  # diningtable: dark amber
    "#f59e0b",  # dog: gold
    "#c084fc",  # horse: violet
    "#e879f9",  # motorbike: fuchsia
    "#22d3ee",  # person: cyan
    "#4ade80",  # pottedplant: green
    "#e2e8f0",  # sheep: light gray
    "#818cf8",  # sofa: indigo
    "#facc15",  # train: yellow
    "#2dd4bf",  # tvmonitor: teal
]


def hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    hex_str = hex_str.lstrip("#")
    r, g, b = tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


CLASS_BGR_COLORS = [hex_to_bgr(h) for h in CLASS_HEX_COLORS]


def draw_hud(
    frame: np.ndarray,
    fps: float,
    latency_ms: float,
    threshold: float,
    num_detections: int,
    device_name: str,
    fused: bool,
    tracking: bool = False,
) -> np.ndarray:
    """Draw a modern translucent HUD banner at the top of the frame."""
    h, w, _ = frame.shape
    banner_height = 42

    # Translucent overlay banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (15, 23, 42), -1)  # dark slate #0f172a
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    # Accent top border
    cv2.line(frame, (0, banner_height), (w, banner_height), (56, 189, 248), 1)

    # Info chips
    title = f"NovaDet-Slim | {device_name}"
    obj_label = "Tracks" if tracking else "Detections"
    metrics = f"FPS: {fps:.1f} ({latency_ms:.1f} ms) | Thresh: {threshold:.2f} | {obj_label}: {num_detections}"
    mode = ("FUSED+TRACK" if tracking else "FUSED") if fused else ("TRACK" if tracking else "STANDARD")

    cv2.putText(frame, title, (14, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, (248, 250, 252), 1, cv2.LINE_AA)
    cv2.putText(frame, metrics, (260, 26), cv2.FONT_HERSHEY_DUPLEX, 0.55, (226, 232, 240), 1, cv2.LINE_AA)

    # Mode badge
    badge_color = (16, 185, 129) if fused else (148, 163, 184)  # green if fused
    badge_w = 134 if tracking else 96
    cv2.rectangle(frame, (w - badge_w - 14, 8), (w - 14, 34), badge_color, 1)
    cv2.putText(frame, mode, (w - badge_w - 6, 25), cv2.FONT_HERSHEY_DUPLEX, 0.43, badge_color, 1, cv2.LINE_AA)

    return frame


def draw_tracks(
    frame: np.ndarray,
    tracks: list[dict],
    model_size: int = 576,
) -> tuple[np.ndarray, int]:
    """Render tracked bounding boxes, #ID pills, and decaying motion trajectory polylines."""
    h, w, _ = frame.shape
    scale_x = w / float(model_size)
    scale_y = h / float(model_size)

    for trk in tracks:
        box = trk["box"]
        score = trk["score"]
        cls_id = int(trk["label"])
        tid = int(trk["track_id"])
        trail = trk.get("trail", [])

        x1 = max(0, min(w - 1, int(box[0] * scale_x)))
        y1 = max(0, min(h - 1, int(box[1] * scale_y)))
        x2 = max(0, min(w - 1, int(box[2] * scale_x)))
        y2 = max(0, min(h - 1, int(box[3] * scale_y)))

        cls_name = VOC_CLASSES[cls_id] if 0 <= cls_id < len(VOC_CLASSES) else f"class_{cls_id}"
        color = CLASS_BGR_COLORS[cls_id % len(CLASS_BGR_COLORS)]

        # 1. Decaying motion trail polyline
        if len(trail) >= 2:
            pts = [(int(cx * scale_x), int(cy * scale_y)) for cx, cy in trail]
            n_pts = len(pts)
            for idx in range(1, n_pts):
                thickness = max(1, int(1 + 3.0 * (idx / float(n_pts))))
                cv2.line(frame, pts[idx - 1], pts[idx], color, thickness, cv2.LINE_AA)

        # 2. Bounding box + center dot
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # 3. Persistent #ID pill label
        label_text = f"#{tid} {cls_name} {int(score * 100)}%"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 0.50, 1)
        pill_y1 = max(0, y1 - th - 8)
        pill_y2 = y1
        pill_x1 = x1
        pill_x2 = min(w - 1, x1 + tw + 10)

        cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            frame,
            label_text,
            (pill_x1 + 5, pill_y2 - 4),
            cv2.FONT_HERSHEY_DUPLEX,
            0.50,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    return frame, len(tracks)


def draw_detections(
    frame: np.ndarray,
    detections: dict[str, torch.Tensor],
    score_threshold: float,
    model_size: int = 576,
) -> tuple[np.ndarray, int]:
    """Render bounding boxes and label pills on the frame."""
    boxes = detections["boxes"].cpu().numpy()
    scores = detections["scores"].cpu().numpy()
    labels = detections["labels"].cpu().numpy()

    count = 0
    h, w, _ = frame.shape
    scale_x = w / float(model_size)
    scale_y = h / float(model_size)

    for box, score, label in zip(boxes, scores, labels):
        if score < score_threshold:
            continue

        count += 1
        # Rescale from model input size (e.g. 576x576) to original frame dimensions
        x1 = max(0, min(w - 1, int(box[0] * scale_x)))
        y1 = max(0, min(h - 1, int(box[1] * scale_y)))
        x2 = max(0, min(w - 1, int(box[2] * scale_x)))
        y2 = max(0, min(h - 1, int(box[3] * scale_y)))

        # Detection labels from postprocess are 0-indexed (0=aeroplane ... 14=person ... 19=tvmonitor)
        cls_id = int(label)
        cls_name = VOC_CLASSES[cls_id] if 0 <= cls_id < len(VOC_CLASSES) else f"class_{label}"
        color = CLASS_BGR_COLORS[cls_id % len(CLASS_BGR_COLORS)]

        # 1. Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # 2. Pill label background
        label_text = f"{cls_name} {int(score * 100)}%"
        (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 0.50, 1)

        pill_y1 = max(0, y1 - th - 8)
        pill_y2 = y1
        pill_x1 = x1
        pill_x2 = x1 + tw + 10

        # Draw filled pill with border
        cv2.rectangle(frame, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            frame,
            label_text,
            (pill_x1 + 5, pill_y2 - 4),
            cv2.FONT_HERSHEY_DUPLEX,
            0.50,
            (15, 23, 42),  # dark text on vibrant pill
            1,
            cv2.LINE_AA,
        )

    return frame, count


def main():
    parser = argparse.ArgumentParser(description="NovaDet Real-Time Visual Object Detection Demo")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: '0' for built-in camera, '1' for external webcam (e.g. Logitech Brio), or path to video/image file",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--image-size", type=int, default=576, help="Inference resolution (default: 576)")
    parser.add_argument("--threshold", type=float, default=0.35, help="Initial confidence threshold (default: 0.35)")
    parser.add_argument("--nms-threshold", type=float, default=0.5, help="NMS IoU threshold (default: 0.5)")
    parser.add_argument("--no-fuse", action="store_true", help="Disable Conv+BN fusion")
    parser.add_argument("--no-track", action="store_true", help="Disable ByteTrack multi-object ID tracking in video/webcam streams")
    parser.add_argument(
        "--backend",
        type=str,
        default="pytorch",
        choices=["pytorch", "coreml", "ort"],
        help="Inference backend: 'pytorch' (MPS/CUDA), 'coreml' (Apple Neural Engine FP16), or 'ort' (ONNX Runtime CPU/RPi 5)",
    )
    parser.add_argument("--model-path", type=str, default=None, help="Optional pre-exported .mlpackage or .onnx path for coreml/ort backends")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count for ONNX Runtime backend (default: 4)")
    parser.add_argument("--save-only", action="store_true", help="Save predictions without opening GUI window")
    args = parser.parse_args()

    device_str = get_device()
    device = torch.device(device_str)
    if args.backend == "coreml":
        device_label = "Apple Neural Engine (CoreML FP16)"
    elif args.backend == "ort":
        device_label = f"ONNX Runtime ({args.threads}T CPU)"
    else:
        device_label = "Apple Silicon (MPS)" if device_str == "mps" else ("NVIDIA GPU (CUDA)" if device_str == "cuda" else "CPU")

    # Locate checkpoint (prioritize v2 WiSE-FT / v2 champion, fallback to legacy best or latest)
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = Path(CHECKPOINT_DIR) / "novadet_latest.pt"
        for name in ("novadet_v2_wise_ft.pt", "novadet_v2_best.pt", "novadet_best.pt", "novadet_latest.pt"):
            candidate = Path(CHECKPOINT_DIR) / name
            if candidate.exists():
                ckpt_path = candidate
                break

    if args.model_path is None and not ckpt_path.exists():
        print(f"❌ Checkpoint not found at: {ckpt_path}")
        return

    print(f"\n{'='*70}")
    print(f"🚀 NOVADET REAL-TIME DETECTION DEMO")
    print(f"Backend: {args.backend.upper()} ({device_label}) | Model: {Path(args.model_path).name if args.model_path else ckpt_path.name}")
    print(f"Input Source: {args.source} | Resolution: {args.image_size}px | Init Threshold: {args.threshold:.2f}")
    print(f"{'='*70}\n")

    model = None
    runner = None
    is_fused = False

    if args.backend == "pytorch":
        print("📂 Loading NovaDet PyTorch model...")
        model, _ = NovaDet.load_checkpoint(str(ckpt_path), device=device)
        model.eval()
        if not args.no_fuse:
            print("⚡ Fusing Conv2d and BatchNorm2d layers for ultra-low latency...")
            model.fuse()
            is_fused = True
    elif args.backend == "coreml":
        export_dir = Path(CHECKPOINT_DIR) / "exported"
        export_dir.mkdir(parents=True, exist_ok=True)
        mlpkg_path = Path(args.model_path) if args.model_path else export_dir / f"{ckpt_path.stem}_{args.image_size}_ane.mlpackage"
        if not mlpkg_path.exists():
            print(f"⚙️ Auto-exporting fused CoreML ANE FP16 package to {mlpkg_path}...")
            tmp_model, _ = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
            tmp_model.eval()
            tmp_model.export_coreml(str(mlpkg_path), image_size=args.image_size, fp16=True, fuse=True)
            del tmp_model
        print(f"⚡ Loading CoreML ANE model: {mlpkg_path.name}...")
        runner = CoreMLDetector(mlpkg_path, image_size=args.image_size, num_classes=len(VOC_CLASSES))
        is_fused = True
    elif args.backend == "ort":
        export_dir = Path(CHECKPOINT_DIR) / "exported"
        export_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = Path(args.model_path) if args.model_path else export_dir / f"{ckpt_path.stem}_{args.image_size}_fp32.onnx"
        if not onnx_path.exists():
            print(f"⚙️ Auto-exporting fused ONNX model to {onnx_path}...")
            tmp_model, _ = NovaDet.load_checkpoint(str(ckpt_path), device="cpu")
            tmp_model.eval()
            tmp_model.export_onnx(str(onnx_path), image_size=args.image_size, fuse=True)
            del tmp_model
        print(f"⚡ Loading ONNX Runtime model ({args.threads} threads): {onnx_path.name}...")
        runner = ONNXDetector(onnx_path, image_size=args.image_size, num_classes=len(VOC_CLASSES), threads=args.threads)
        is_fused = True

    def run_inference(input_cpu_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        if runner is not None:
            return runner.predict(
                input_cpu_tensor.numpy(),
                score_threshold=0.035,
                nms_threshold=args.nms_threshold,
                centerness_power=0.0,
            )
        with torch.no_grad():
            res = model.predict(
                input_cpu_tensor.to(device),
                image_sizes=[(args.image_size, args.image_size)],
                score_threshold=0.035,
                nms_threshold=args.nms_threshold,
                centerness_power=0.0,
            )[0]
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        return res

    # Image normalization transform
    img_transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # Setup input source
    is_cam = args.source.isdigit()
    if is_cam:
        cam_idx = int(args.source)
        print(f"📹 Connecting to camera stream {cam_idx}...")
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
        ret, test_frame = cap.read() if cap.isOpened() else (False, None)

        if not ret and cam_idx != 0:
            print(f"⚠️ Camera {cam_idx} did not return video frames. Auto-switching to Camera 0...")
            cap.release()
            cam_idx = 0
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
            ret, test_frame = cap.read() if cap.isOpened() else (False, None)

        if not ret or not cap.isOpened():
            print("❌ Error: Unable to read video from webcam.")
            print("💡 Tip: Ensure Terminal/VS Code has Camera access enabled in macOS: System Settings > Privacy & Security > Camera.")
            return

        print(f"✅ Camera {cam_idx} active and streaming at {test_frame.shape[1]}x{test_frame.shape[0]}!")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        source_path = Path(args.source)
        if not source_path.exists():
            print(f"❌ File does not exist: {source_path}")
            return
        if source_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            # Single image mode
            frame = cv2.imread(str(source_path))
            h_orig, w_orig = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = img_transform(rgb).unsqueeze(0)

            t0 = time.time()
            pred = run_inference(input_tensor)
            dur = (time.time() - t0) * 1000

            annotated, count = draw_detections(frame, pred, args.threshold, model_size=args.image_size)
            annotated = draw_hud(annotated, 1000.0 / max(dur, 1e-4), dur, args.threshold, count, device_label, is_fused)

            out_dir = PROJECT_ROOT / "detections"
            out_dir.mkdir(exist_ok=True)
            out_file = out_dir / f"detection_{source_path.stem}.jpg"
            cv2.imwrite(str(out_file), annotated)
            print(f"✅ Detection complete: {count} objects in {dur:.1f}ms. Saved to {out_file}")

            if not getattr(args, 'save_only', False):
                try:
                    cv2.imshow("NovaDet Detection Preview (Press any key to close)", annotated)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            return
        else:
            # Video file mode
            cap = cv2.VideoCapture(str(source_path))

    # Real-Time Video / Webcam Loop
    window_name = "NovaDet Real-Time Vision Demo (Logitech Brio / Webcam)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.startWindowThread()
    except Exception:
        pass

    cur_thresh = args.threshold
    fps_smooth = 20.0
    frame_idx = 0
    tracking_enabled = not args.no_track
    tracker = ByteTracker(high_thresh=cur_thresh, low_thresh=0.10, match_iou=0.25, max_age=25, min_hits=2)

    print("\n🎮 Live Controls:")
    print("  • '[' / ']' : Lower / Raise confidence threshold")
    print("  • 't'       : Toggle ByteTrack persistent IDs & motion trails live")
    print("  • 's'       : Capture snapshot to 'detections/'")
    print("  • 'f'       : Toggle Conv+BN fusion live")
    print("  • 'q' / ESC : Quit (in OpenCV window)")
    print("  • Terminal  : Type 'q' + Enter or press Ctrl+C anytime to quit\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of stream or disconnected camera.")
                break

            h_orig, w_orig = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            input_tensor = img_transform(rgb).unsqueeze(0)

            t0 = time.time()
            pred = run_inference(input_tensor)

            if tracking_enabled:
                active_tracks = tracker.update(
                    pred["boxes"],
                    pred["scores"],
                    pred["labels"],
                    high_thresh=cur_thresh,
                )

            dur_sec = time.time() - t0
            cur_fps = 1.0 / max(dur_sec, 1e-4)
            fps_smooth = 0.90 * fps_smooth + 0.10 * cur_fps

            # Render annotations and HUD
            if tracking_enabled:
                annotated_frame, det_count = draw_tracks(frame, active_tracks, model_size=args.image_size)
            else:
                annotated_frame, det_count = draw_detections(frame, pred, cur_thresh, model_size=args.image_size)
            annotated_frame = draw_hud(
                annotated_frame,
                fps=fps_smooth,
                latency_ms=dur_sec * 1000.0,
                threshold=cur_thresh,
                num_detections=det_count,
                device_name=device_label,
                fused=is_fused,
                tracking=tracking_enabled,
            )

            cv2.imshow(window_name, annotated_frame)

            # 1. Check if user clicked window's red (x) close button
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("\nWindow closed by user.")
                    break
            except Exception:
                break

            # 2. Key handling in OpenCV window (10ms wait allows Cocoa to pump events properly)
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q"), ord("Q")):  # ESC, 'q', or 'Q'
                print("\nQuit key received from demo window.")
                break
            elif key == ord("]"):
                cur_thresh = min(0.95, cur_thresh + 0.05)
                print(f"🎯 Confidence Threshold: {cur_thresh:.2f}")
            elif key == ord("["):
                cur_thresh = max(0.05, cur_thresh - 0.05)
                print(f"🎯 Confidence Threshold: {cur_thresh:.2f}")
            elif key in (ord("t"), ord("T")):
                tracking_enabled = not tracking_enabled
                if not tracking_enabled:
                    tracker.reset()
                print(f"🛰️ ByteTrack Tracking: {'ENABLED' if tracking_enabled else 'DISABLED'}")
            elif key in (ord("s"), ord("S")):
                out_dir = PROJECT_ROOT / "detections"
                out_dir.mkdir(exist_ok=True)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = out_dir / f"webcam_snapshot_{timestamp}.jpg"
                cv2.imwrite(str(snap_path), annotated_frame)
                print(f"📸 Saved snapshot to: {snap_path}")
            elif key in (ord("f"), ord("F")):
                if is_fused or model is None:
                    print("⚠️ Model is already fused (or running exported ANE/ORT backend).")
                else:
                    model.fuse()
                    is_fused = True
                    print("⚡ Conv+BN fused! Faster inference enabled.")

            # 3. Fallback terminal input: in case terminal currently has keyboard focus
            if sys.stdin.isatty():
                try:
                    rlist, _, _ = select.select([sys.stdin], [], [], 0)
                    if rlist:
                        line = sys.stdin.readline().strip().lower()
                        if line in ("q", "quit", "exit"):
                            print("\nQuit command received from terminal.")
                            break
                except Exception:
                    pass

            frame_idx += 1

    except KeyboardInterrupt:
        print("\nInterrupt signal (Ctrl+C) received.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
        print("👋 Demo exited cleanly.")


if __name__ == "__main__":
    main()
