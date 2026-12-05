"""
Unit tests for NovaDet ByteTrack Multi-Object Tracker (novadet/tracker.py).

Verifies:
1. Persistent track ID continuity across multi-frame linear motion.
2. Stage-2 occlusion recovery when detection confidence temporarily dips (0.85 -> 0.15 -> 0.85).
3. Class isolation (overlapping boxes of different classes never steal track IDs).
4. Track expiration after exceeding max_age missed frames, and bounded trail history.
"""

from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from novadet.tracker import ByteTracker


def test_persistent_track_id_across_linear_motion():
    """Two objects moving steadily must retain distinct, constant track IDs and build trails."""
    # Arrange
    tracker = ByteTracker(high_thresh=0.35, low_thresh=0.10, match_iou=0.25, max_age=10, min_hits=1)

    # Act: simulate 5 frames of linear motion for a person (label=14) and car (label=6)
    seen_ids_person = []
    seen_ids_car = []
    last_tracks = []
    for step in range(5):
        dx = step * 8.0
        boxes = torch.tensor([
            [50.0 + dx, 60.0, 120.0 + dx, 200.0],
            [300.0 - dx, 180.0, 420.0 - dx, 260.0],
        ], dtype=torch.float32)
        scores = torch.tensor([0.91, 0.88], dtype=torch.float32)
        labels = torch.tensor([14, 6], dtype=torch.long)

        last_tracks = tracker.update(boxes, scores, labels)
        by_cls = {t["label"]: t["track_id"] for t in last_tracks}
        seen_ids_person.append(by_cls[14])
        seen_ids_car.append(by_cls[6])

    # Assert
    assert len(set(seen_ids_person)) == 1
    assert len(set(seen_ids_car)) == 1
    assert seen_ids_person[0] != seen_ids_car[0]
    assert all(len(t["trail"]) == 5 for t in last_tracks)


def test_stage2_low_score_occlusion_recovery():
    """ByteTrack Stage-2 must preserve track_id when score temporarily drops into [low_thresh, high_thresh)."""
    # Arrange
    tracker = ByteTracker(high_thresh=0.35, low_thresh=0.10, match_iou=0.25, max_age=10, min_hits=1)
    box_seq = [
        ([100.0, 100.0, 180.0, 240.0], 0.85),  # Frame 0: clear detection
        ([104.0, 101.0, 184.0, 241.0], 0.82),  # Frame 1: clear detection
        ([108.0, 102.0, 188.0, 242.0], 0.16),  # Frame 2: heavy occlusion (score=0.16 < 0.35!)
        ([112.0, 103.0, 192.0, 243.0], 0.14),  # Frame 3: still occluded (score=0.14 < 0.35!)
        ([116.0, 104.0, 196.0, 244.0], 0.86),  # Frame 4: re-emerges clearly
    ]

    # Act
    ids = []
    for box, sc in box_seq:
        tracks = tracker.update(
            torch.tensor([box], dtype=torch.float32),
            torch.tensor([sc], dtype=torch.float32),
            torch.tensor([14], dtype=torch.long),
        )
        assert len(tracks) == 1
        ids.append(tracks[0]["track_id"])

    # Assert: exact same ID maintained before, during, and after occlusion
    assert len(set(ids)) == 1


def test_class_isolation_and_track_expiration():
    """Different classes at identical coordinates must not share IDs, and stale tracks must expire."""
    # Arrange
    tracker = ByteTracker(high_thresh=0.35, low_thresh=0.10, match_iou=0.25, max_age=2, min_hits=1)

    # Act 1: Frame 0 has a 'dog' (label=11) at [50, 50, 150, 150]
    t0 = tracker.update(
        torch.tensor([[50.0, 50.0, 150.0, 150.0]]),
        torch.tensor([0.90]),
        torch.tensor([11]),
    )
    dog_id = t0[0]["track_id"]

    # Act 2: Frame 1 has a 'cat' (label=7) at the exact same coordinates
    t1 = tracker.update(
        torch.tensor([[50.0, 50.0, 150.0, 150.0]]),
        torch.tensor([0.90]),
        torch.tensor([7]),
    )
    cat_id = t1[0]["track_id"]

    # Act 3: 3 empty frames exceed max_age=2, then 'dog' reappears -> must get a fresh ID
    for _ in range(3):
        tracker.update(torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long))
    t_after = tracker.update(
        torch.tensor([[50.0, 50.0, 150.0, 150.0]]),
        torch.tensor([0.90]),
        torch.tensor([11]),
    )

    # Assert
    assert dog_id != cat_id
    assert t_after[0]["track_id"] != dog_id
