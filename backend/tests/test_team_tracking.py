import pytest
from app.services.team_tracking.types import TrackDetection, _PLAYER_CLS
from app.services.team_tracking.assignment import pick_seed_frame, _bbox_iou

def test_bbox_iou():
    # Identical boxes
    box1 = (0.0, 0.0, 100.0, 100.0)
    assert pytest.approx(_bbox_iou(box1, box1)) == 1.0

    # No overlap
    box2 = (200.0, 200.0, 300.0, 300.0)
    assert _bbox_iou(box1, box2) == 0.0

    # Partial overlap (50% area intersection)
    box3 = (0.0, 0.0, 100.0, 100.0)
    box4 = (50.0, 0.0, 150.0, 100.0)
    # intersection: width 50, height 100 = 5000
    # union: area1 (10000) + area2 (10000) - intersection (5000) = 15000
    # IoU: 5000 / 15000 = 0.3333333333333333
    assert pytest.approx(_bbox_iou(box3, box4)) == 1.0 / 3.0

def test_pick_seed_frame_basic():
    # Simple setup: 3v3 game -> expected players per team is 3 -> target = 6
    expected_players = 3

    # Frame 0: 4 players
    det_f0 = [
        TrackDetection(frame=0, track_id=i, cls_id=_PLAYER_CLS, bbox=(10.0 * i, 10.0, 100.0 + 10.0 * i, 200.0), conf=0.9)
        for i in range(4)
    ]

    # Frame 1: 6 players (perfect count, no overlapping)
    det_f1 = [
        TrackDetection(frame=1, track_id=i, cls_id=_PLAYER_CLS, bbox=(200.0 * i + 20, 20.0, 200.0 * i + 120.0, 220.0), conf=0.95)
        for i in range(6)
    ]

    # Frame 2: 6 players but significant overlapping
    det_f2 = [
        TrackDetection(frame=2, track_id=i, cls_id=_PLAYER_CLS, bbox=(10.0, 20.0, 110.0, 220.0), conf=0.95)
        for i in range(6)
    ]

    detections = {
        0: det_f0,
        1: det_f1,
        2: det_f2,
    }

    # Best frame should be frame 1 because it has all 6 players with zero overlap
    best = pick_seed_frame(detections, expected_players, frame_width=2000, frame_height=1000)
    assert best == 1

def test_pick_seed_frame_edge_clipping():
    expected_players = 1
    # Frame 0: 2 players, one clipped by left edge (x1 = 5)
    det_f0 = [
        TrackDetection(frame=0, track_id=0, cls_id=_PLAYER_CLS, bbox=(5.0, 20.0, 105.0, 220.0), conf=0.95),
        TrackDetection(frame=0, track_id=1, cls_id=_PLAYER_CLS, bbox=(500.0, 20.0, 600.0, 220.0), conf=0.95),
    ]
    # Frame 1: 2 players, none clipped
    det_f1 = [
        TrackDetection(frame=1, track_id=0, cls_id=_PLAYER_CLS, bbox=(100.0, 20.0, 200.0, 220.0), conf=0.95),
        TrackDetection(frame=1, track_id=1, cls_id=_PLAYER_CLS, bbox=(500.0, 20.0, 600.0, 220.0), conf=0.95),
    ]

    detections = {
        0: det_f0,
        1: det_f1,
    }

    best = pick_seed_frame(detections, expected_players, frame_width=1920, frame_height=1080)
    assert best == 1
