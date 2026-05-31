"""Pose detection and shooter selection.

The pose pass runs `yolov8l-pose.pt` on every frame of the clip and selects
one shooter per frame (by IoU with the Pass-1 Player-Shooting bbox, then by
ball proximity). Shot timing detection lives in timing.py.
"""
from __future__ import annotations

import gc
import logging

import cv2
import numpy as np

from .types import (
    AnalysisCancelled,
    _BallPos,
    _PoseResult,
    _SHOOT_CLS,
    _POSE_CONF_THR,
    _POSE_WINDOW_AFTER,
    _L_SHOULDER, _R_SHOULDER,
    _L_ELBOW, _R_ELBOW,
    _L_WRIST, _R_WRIST,
    _L_HIP, _R_HIP,
    _L_ANKLE, _R_ANKLE,
)

logger = logging.getLogger(__name__)


# ── Geometry helpers ────────────────────────────────────────────────────────────

def _iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _shoulder_width(kps: np.ndarray) -> float | None:
    ls, rs = kps[_L_SHOULDER], kps[_R_SHOULDER]
    if ls[2] > _POSE_CONF_THR and rs[2] > _POSE_CONF_THR:
        return float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
    return None


def _hip_centre(kps: np.ndarray) -> tuple[float, float] | None:
    # All return paths coerce to Python float — numpy scalars leak into
    # downstream metric dicts otherwise and break json.dump (float32 is not
    # JSON-serializable).
    lh, rh = kps[_L_HIP], kps[_R_HIP]
    if lh[2] > _POSE_CONF_THR and rh[2] > _POSE_CONF_THR:
        return (float((lh[0] + rh[0]) / 2), float((lh[1] + rh[1]) / 2))
    if lh[2] > _POSE_CONF_THR:
        return (float(lh[0]), float(lh[1]))
    if rh[2] > _POSE_CONF_THR:
        return (float(rh[0]), float(rh[1]))
    return None


def _ankle_midpoint(kps: np.ndarray) -> tuple[float, float] | None:
    la, ra = kps[_L_ANKLE], kps[_R_ANKLE]
    if la[2] > _POSE_CONF_THR and ra[2] > _POSE_CONF_THR:
        return (float((la[0] + ra[0]) / 2), float((la[1] + ra[1]) / 2))
    if la[2] > _POSE_CONF_THR:
        return (float(la[0]), float(la[1]))
    if ra[2] > _POSE_CONF_THR:
        return (float(ra[0]), float(ra[1]))
    return None


def _angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float | None:
    """Angle ABC at vertex B, in degrees. None if any keypoint confidence is too low."""
    if a[2] < _POSE_CONF_THR or b[2] < _POSE_CONF_THR or c[2] < _POSE_CONF_THR:
        return None
    v1 = np.array([a[0] - b[0], a[1] - b[1]])
    v2 = np.array([c[0] - b[0], c[1] - b[1]])
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_a = float(np.dot(v1, v2) / (n1 * n2))
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def _safe_kps(global_kps: dict[int, np.ndarray], frame: int | None,
              window: int = 3) -> np.ndarray | None:
    if frame is None:
        return None
    if frame in global_kps:
        return global_kps[frame]
    near = sorted(global_kps.keys(), key=lambda f: abs(f - frame))
    return global_kps[near[0]] if near and abs(near[0] - frame) <= window else None


# ── Shooter selection ───────────────────────────────────────────────────────────

def _select_shooter_idx(
    bboxes: np.ndarray,
    shooter_bbox: list[float] | None,
    ball_at_release: _BallPos | None,
) -> int:
    """Index of the person most likely to be the shooter.

    Priority: (1) IoU with the Pass-1 Player-Shooting bbox; (2) bbox-centre
    distance to the ball; (3) index 0 as last resort.
    """
    if len(bboxes) == 0:
        return 0
    if shooter_bbox is not None:
        best, best_iou = 0, -1.0
        for pi, bbox in enumerate(bboxes):
            iou = _iou(shooter_bbox, bbox.tolist())
            if iou > best_iou:
                best_iou, best = iou, pi
        if best_iou > 0.05:
            return best
    if ball_at_release is not None:
        bx, by = ball_at_release.cx, ball_at_release.cy
        best, best_dist = 0, float("inf")
        for pi, bbox in enumerate(bboxes):
            d = np.hypot((bbox[0] + bbox[2]) / 2 - bx, (bbox[1] + bbox[3]) / 2 - by)
            if d < best_dist:
                best_dist, best = d, pi
        return best
    return 0


# ── Full-clip pose pass ─────────────────────────────────────────────────────────

def _run_full_pose_pass(
    input_path: str,
    total_frames: int,
    ball_pos: list[_BallPos],
    frame_detections: dict[int, list],
    on_progress=None,
    on_cancel_check=None,
) -> dict[int, np.ndarray]:
    from ultralytics import YOLO

    logger.info("Pose pass: loading yolov8l-pose.pt for %d frames …", total_frames)
    pose_model = YOLO("yolov8l-pose.pt")

    ball_by_frame: dict[int, _BallPos] = {p.frame: p for p in ball_pos}

    # Build shoot_by_frame from PS detections in frame_detections
    shoot_by_frame: dict[int, list[float]] = {}
    for fi_det, dets in frame_detections.items():
        for det in dets:
            if det[0] == _SHOOT_CLS:
                shoot_by_frame[fi_det] = list(det[1:5])
                break

    # Expand: for frames without a PS detection, propagate the nearest PS bbox
    # within a ±90-frame window.  This keeps the correct shooter selected across
    # the whole clip rather than falling back to index 0.
    if shoot_by_frame:
        ps_frames = sorted(shoot_by_frame)
        _PERSIST_WINDOW = 90  # ~3 s at 30 fps
        expanded_shoot: dict[int, list[float]] = {}
        for f in range(max(0, ps_frames[0] - _PERSIST_WINDOW),
                       ps_frames[-1] + _PERSIST_WINDOW + 1):
            nearest_ps = min(ps_frames, key=lambda pf: abs(pf - f))
            if abs(nearest_ps - f) <= _PERSIST_WINDOW:
                expanded_shoot[f] = shoot_by_frame[nearest_ps]
        shoot_by_frame = expanded_shoot

    cap = cv2.VideoCapture(input_path)
    global_kps: dict[int, np.ndarray] = {}
    fi = 0
    while True:
        if on_cancel_check and on_cancel_check():
            cap.release()
            gc.collect()
            raise AnalysisCancelled()
        ok, frame = cap.read()
        if not ok:
            break
        res = pose_model(frame, verbose=False)
        if res and res[0].keypoints is not None:
            kps_data = res[0].keypoints.data
            if kps_data is not None and len(kps_data) > 0:
                kps_np = kps_data.cpu().numpy()
                bboxes = (res[0].boxes.xyxy.cpu().numpy()
                          if res[0].boxes is not None else np.zeros((0, 4)))
                shoot_bbox = shoot_by_frame.get(fi)
                ball = ball_by_frame.get(fi)
                if ball is None:
                    near = [p for p in ball_pos if abs(p.frame - fi) <= 3]
                    if near:
                        ball = min(near, key=lambda p: abs(p.frame - fi))
                s_idx = _select_shooter_idx(bboxes, shoot_bbox, ball)
                if s_idx < len(kps_np):
                    global_kps[fi] = kps_np[s_idx]
        fi += 1
        if on_progress:
            on_progress(fi, total_frames)

    cap.release()
    gc.collect()
    logger.info("Pose pass: %d / %d frames with keypoints", len(global_kps), total_frames)
    return global_kps


def _compute_pose_result(
    global_kps: dict[int, np.ndarray],
    shot_frame: int,
    ball_at_release: _BallPos | None,
    video_height: int,
    total_frames: int,
) -> _PoseResult:
    win_end   = min(total_frames - 1, shot_frame + _POSE_WINDOW_AFTER)
    win_start = max(0, shot_frame - _POSE_WINDOW_AFTER * 2)
    f_after   = min(total_frames - 1, shot_frame + 1)

    frame_kps = {f: kps for f, kps in global_kps.items() if win_start <= f <= win_end}
    _empty = _PoseResult(
        elbow_angle_deg=None, release_height_pct=None,
        shooting_side="right", release_frame_idx=shot_frame,
        after_release_frame_idx=f_after, frame_keypoints=frame_kps,
    )
    if not frame_kps:
        return _empty

    kps_rel = frame_kps.get(shot_frame)
    if kps_rel is None:
        pre = [k for k in frame_kps if k <= shot_frame]
        kps_rel = frame_kps[max(pre)] if pre else next(iter(frame_kps.values()))

    shooting_side = "right"
    if ball_at_release is not None:
        lw, rw = kps_rel[_L_WRIST], kps_rel[_R_WRIST]
        if lw[2] > _POSE_CONF_THR and rw[2] > _POSE_CONF_THR:
            ld = np.hypot(lw[0] - ball_at_release.cx, lw[1] - ball_at_release.cy)
            rd = np.hypot(rw[0] - ball_at_release.cx, rw[1] - ball_at_release.cy)
            shooting_side = "left" if ld < rd else "right"
        elif kps_rel[_L_WRIST][2] > _POSE_CONF_THR:
            shooting_side = "left"

    wrist_idx, elbow_idx, shoulder_idx = (
        (_L_WRIST, _L_ELBOW, _L_SHOULDER) if shooting_side == "left"
        else (_R_WRIST, _R_ELBOW, _R_SHOULDER)
    )
    s, e, w = kps_rel[shoulder_idx], kps_rel[elbow_idx], kps_rel[wrist_idx]

    elbow_angle_deg: float | None = None
    if s[2] > _POSE_CONF_THR and e[2] > _POSE_CONF_THR and w[2] > _POSE_CONF_THR:
        v1 = np.array([s[0] - e[0], s[1] - e[1]])
        v2 = np.array([w[0] - e[0], w[1] - e[1]])
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        elbow_angle_deg = round(float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))), 1)

    release_height_pct: float | None = None
    if w[2] > _POSE_CONF_THR and video_height > 0:
        release_height_pct = round(float(w[1]) / video_height, 3)

    return _PoseResult(
        elbow_angle_deg=elbow_angle_deg,
        release_height_pct=release_height_pct,
        shooting_side=shooting_side,
        release_frame_idx=shot_frame,
        after_release_frame_idx=f_after,
        frame_keypoints=frame_kps,
    )


