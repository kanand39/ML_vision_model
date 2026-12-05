"""
NovaDet Real-Time Multi-Object Tracker (ByteTrack + Linear Kalman Filter).

Implements zero-network-overhead multi-object tracking (<0.4 ms/frame on CPU)
using an 8-state constant-velocity Kalman filter and two-stage IoU association:
  - Stage 1: Match active/lost tracks against high-confidence detections (score >= high_thresh).
  - Stage 2: Match remaining active tracks against low-confidence detections (low_thresh <= score < high_thresh)
             to preserve track continuity across severe partial occlusions.
"""

from collections import deque
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] -> [cx, cy, w, h]."""
    w = max(float(box[2] - box[0]), 1e-3)
    h = max(float(box[3] - box[1]), 1e-3)
    return np.array([float(box[0]) + 0.5 * w, float(box[1]) + 0.5 * h, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, w, h, ...] -> [x1, y1, x2, y2]."""
    cx, cy, w, h = float(state[0]), float(state[1]), max(float(state[2]), 1e-3), max(float(state[3]), 1e-3)
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


def _iou_matrix_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix (M, N) between two [x1, y1, x2, y2] arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    union = area_a[:, None] + area_b[None, :] - inter + 1e-7
    return (inter / union).astype(np.float32)


class KalmanBoxTrack:
    """Single object track backed by a constant-velocity 8-state Kalman filter."""

    def __init__(self, track_id: int, box_xyxy: np.ndarray, score: float, label: int, max_trail: int = 28):
        self.track_id = track_id
        self.label = int(label)
        self.score = float(score)
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        # State x = [cx, cy, w, h, vx, vy, vw, vh]^T
        self.x = np.zeros((8,), dtype=np.float64)
        self.x[:4] = _xyxy_to_cxcywh(box_xyxy)

        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)

        # Covariance matrices scaled conservatively for stable video boxes
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0])
        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.05, 0.05, 0.02, 0.02])
        self.R = np.diag([2.0, 2.0, 4.0, 4.0])

        self.trail: deque[tuple[float, float]] = deque(maxlen=max_trail)
        self.trail.append((float(self.x[0]), float(self.x[1])))

    def predict(self) -> np.ndarray:
        """Advance Kalman state by one frame prior to measurement association."""
        if self.x[2] + self.x[6] <= 1.0:
            self.x[6] = 0.0
        if self.x[3] + self.x[7] <= 1.0:
            self.x[7] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return _cxcywh_to_xyxy(self.x)

    def update(self, box_xyxy: np.ndarray, score: float) -> None:
        """Correct Kalman state with an associated bounding box observation."""
        z = _xyxy_to_cxcywh(box_xyxy)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8, dtype=np.float64) - K @ self.H) @ self.P

        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.trail.append((float(self.x[0]), float(self.x[1])))

    @property
    def box_xyxy(self) -> np.ndarray:
        return _cxcywh_to_xyxy(self.x)

    @property
    def velocity(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))


class ByteTracker:
    """
    Two-stage ByteTrack multi-object association engine.

    Args:
        high_thresh: Primary confidence cutoff for Stage-1 matching & new track birth.
        low_thresh: Secondary confidence floor for Stage-2 occlusion recovery.
        match_iou: Minimum IoU required to associate a track with a detection.
        max_age: Maximum consecutive missed frames before deleting a lost track.
        min_hits: Minimum matched frames before displaying a newborn track (after warmup).
        max_trail: Number of historical center points stored per track for trajectory rendering.
    """

    def __init__(
        self,
        high_thresh: float = 0.35,
        low_thresh: float = 0.10,
        match_iou: float = 0.25,
        max_age: int = 25,
        min_hits: int = 2,
        max_trail: int = 28,
    ):
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_trail = max_trail

        self._next_id = 1
        self._frame_count = 0
        self.tracks: list[KalmanBoxTrack] = []

    def reset(self) -> None:
        """Clear all active tracks and reset frame counter."""
        self.tracks.clear()
        self._frame_count = 0

    def _associate(
        self,
        track_indices: list[int],
        pred_boxes: np.ndarray,
        det_boxes: np.ndarray,
        det_labels: np.ndarray,
        iou_thresh: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Class-isolated Hungarian matching maximizing IoU."""
        if len(track_indices) == 0 or len(det_boxes) == 0:
            return [], list(track_indices), list(range(len(det_boxes)))

        t_boxes = np.stack([pred_boxes[idx] for idx in track_indices], axis=0)
        iou_mat = _iou_matrix_np(t_boxes, det_boxes)

        # Enforce strict class isolation: set IoU = 0 when class labels differ
        for row_i, t_idx in enumerate(track_indices):
            t_lbl = self.tracks[t_idx].label
            iou_mat[row_i, det_labels != t_lbl] = 0.0

        cost_mat = 1.0 - iou_mat
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        matches: list[tuple[int, int]] = []
        matched_rows = set()
        matched_cols = set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                matches.append((track_indices[r], int(c)))
                matched_rows.add(r)
                matched_cols.add(int(c))

        unmatched_tracks = [track_indices[r] for r in range(len(track_indices)) if r not in matched_rows]
        unmatched_dets = [c for c in range(len(det_boxes)) if c not in matched_cols]
        return matches, unmatched_tracks, unmatched_dets

    def update(
        self,
        boxes: torch.Tensor | np.ndarray,
        scores: torch.Tensor | np.ndarray,
        labels: torch.Tensor | np.ndarray,
        high_thresh: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Ingest single-frame detections and return active confirmed track dicts.

        Returns:
            List of dicts with keys: 'track_id', 'box' (xyxy np.ndarray), 'score', 'label',
            'trail' (list[(cx, cy)]), 'velocity' ((vx, vy)).
        """
        self._frame_count += 1
        h_thr = float(high_thresh) if high_thresh is not None else self.high_thresh

        if isinstance(boxes, torch.Tensor):
            boxes_np = boxes.detach().cpu().numpy().reshape(-1, 4)
            scores_np = scores.detach().cpu().numpy().reshape(-1)
            labels_np = labels.detach().cpu().numpy().astype(np.int64).reshape(-1)
        else:
            boxes_np = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            scores_np = np.asarray(scores, dtype=np.float32).reshape(-1)
            labels_np = np.asarray(labels, dtype=np.int64).reshape(-1)

        # 1. Predict next state for all existing tracks
        pred_boxes = [trk.predict() for trk in self.tracks]

        # 2. Split detections into D_high and D_low
        high_mask = scores_np >= h_thr
        low_mask = (scores_np >= self.low_thresh) & (~high_mask)

        d_high_b, d_high_s, d_high_l = boxes_np[high_mask], scores_np[high_mask], labels_np[high_mask]
        d_low_b, d_low_s, d_low_l = boxes_np[low_mask], scores_np[low_mask], labels_np[low_mask]

        # 3. Stage 1: Associate all existing tracks with D_high
        all_trk_idx = list(range(len(self.tracks)))
        matches_1, unmatched_trks_1, unmatched_high = self._associate(
            all_trk_idx, pred_boxes, d_high_b, d_high_l, self.match_iou
        )
        for t_idx, d_idx in matches_1:
            self.tracks[t_idx].update(d_high_b[d_idx], float(d_high_s[d_idx]))

        # 4. Stage 2: Associate recently-active unmatched tracks with D_low (occlusion recovery)
        recent_unmatched = [t_idx for t_idx in unmatched_trks_1 if self.tracks[t_idx].time_since_update == 1]
        matches_2, _, _ = self._associate(
            recent_unmatched, pred_boxes, d_low_b, d_low_l, max(0.15, self.match_iou * 0.8)
        )
        for t_idx, d_idx in matches_2:
            self.tracks[t_idx].update(d_low_b[d_idx], float(d_low_s[d_idx]))

        # 5. Spawn new tracks from unmatched high-confidence detections
        for d_idx in unmatched_high:
            new_trk = KalmanBoxTrack(
                track_id=self._next_id,
                box_xyxy=d_high_b[d_idx],
                score=float(d_high_s[d_idx]),
                label=int(d_high_l[d_idx]),
                max_trail=self.max_trail,
            )
            self._next_id += 1
            self.tracks.append(new_trk)

        # 6. Prune expired tracks and emit confirmed active tracks
        self.tracks = [trk for trk in self.tracks if trk.time_since_update <= self.max_age]

        active_outputs: list[dict[str, Any]] = []
        for trk in self.tracks:
            if trk.time_since_update == 0 and (trk.hits >= self.min_hits or self._frame_count <= self.min_hits):
                active_outputs.append({
                    "track_id": trk.track_id,
                    "box": trk.box_xyxy,
                    "score": trk.score,
                    "label": trk.label,
                    "trail": list(trk.trail),
                    "velocity": trk.velocity,
                })
        return active_outputs
