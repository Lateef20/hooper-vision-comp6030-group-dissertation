"""Shot analysis service — SwishAI-style cooldown pipeline.

Pass 1  — model.track() every frame (ByteTrack for smooth bboxes).
           Cooldown logic counts shots (Player Shooting) and makes (Ball in
           Basket). Makes are paired with the most recent unresolved shot.
           Auto-adds a shot if a make fires with no recent shot detected.
Post-pass — pose analysis at each shot's release frame.
Pass 2  — annotated video: per-class bboxes every frame, pulsing make
           animation, running SHOTS / BASKETS / ACCURACY HUD.
"""
from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from typing import TypedDict

import cv2
import numpy as np

from app.services.inference import get_model

logger = logging.getLogger(__name__)

# ── Model class IDs ─────────────────────────────────────────────────────────────
_BALL_CLS   = 0
_BIB_CLS    = 1
_PLAYER_CLS = 2
_BASKET_CLS = 3
_SHOOT_CLS  = 4

# ── Per-class confidence thresholds ─────────────────────────────────────────────
# Current model (5class_model.pt, 80 epochs): ball median conf = 0.16, so keep
# thresholds below that. Raise these once the v3 model is trained.
_CONF: dict[int, float] = {
    0: 0.10,   # Ball — median conf 0.16 on current model, was 0.20 (too high)
    1: 0.10,   # Ball in Basket — rare class, maximise recall
    2: 0.15,   # Player
    3: 0.15,   # Basket
    4: 0.10,   # Player Shooting — sparse detections on current model
}
_MIN_DRAW_CONF = 0.10

# ── Cooldowns ───────────────────────────────────────────────────────────────────
_SHOT_COOLDOWN_SECS   = 1.5   # same as SwishAI
_BASKET_COOLDOWN_SECS = 2.0   # same as SwishAI
_ANIM_SECS            = 2.0   # make animation duration
_MAKE_PAIR_WINDOW     = 150   # max frames between shot and its make

# ── Annotation colours (BGR) ────────────────────────────────────────────────────
_BBOX_COLS: dict[int, tuple] = {
    0: (0, 165, 255),    # Ball           — orange
    1: (0, 215, 255),    # Ball in Basket — gold
    2: (0, 255, 0),      # Player         — green
    3: (0, 0, 255),      # Basket         — red
    4: (255, 100, 0),    # Player Shooting — blue
}
_BBOX_LABELS: dict[int, str] = {
    0: "Ball", 1: "IN BASKET", 2: "Player", 3: "Basket", 4: "Shooting",
}

# ── Pose ─────────────────────────────────────────────────────────────────────────
_POSE_CONF_THR = 0.3
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_ELBOW,    _R_ELBOW    = 7, 8
_L_WRIST,    _R_WRIST    = 9, 10
_L_HIP,      _R_HIP      = 11, 12
_L_KNEE,     _R_KNEE     = 13, 14
_L_ANKLE,    _R_ANKLE    = 15, 16
_POSE_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
_COL_SKELETON = (255, 80, 0)    # blue (BGR)
_COL_KEYPOINT = (200, 160, 0)  # muted blue for non-highlighted joints
_COL_ELBOW    = (0, 165, 255)  # orange
_COL_WRIST    = (128, 255, 128)  # green

# Frames after shot detection to keep showing the timing HUD overlay.
_POSE_WINDOW_AFTER = 60


# ── Dataclasses ──────────────────────────────────────────────────────────────────

@dataclass
class _BallPos:
    frame: int
    cx: float
    cy: float
    conf: float
    w: float = 0.0   # bbox width (x2 - x1) — needed for ball-to-wrist separation


@dataclass
class _BasketCandidate:
    bbox: list[float]
    conf: float
    frame: int


@dataclass
class _PoseResult:
    elbow_angle_deg: float | None
    release_height_pct: float | None
    follow_through_detected: bool | None
    pose_feedback: list[str]
    shooting_side: str
    release_frame_idx: int
    after_release_frame_idx: int
    frame_keypoints: dict = field(default_factory=dict)


@dataclass
class _ShotTiming:
    setup_frame:   int | None
    jump_frame:    int | None
    release_frame: int
    land_frame:    int | None
    fps:           float

    def setup_duration_ms(self) -> int | None:
        """How long the setup phase lasted — setup start to jump."""
        if self.setup_frame is None or self.jump_frame is None:
            return None
        return round((self.jump_frame - self.setup_frame) / self.fps * 1000)

    def jump_to_release_ms(self) -> int | None:
        """Time from jump to ball release — when in the jump they let go."""
        if self.jump_frame is None:
            return None
        return round((self.release_frame - self.jump_frame) / self.fps * 1000)

    def time_airborne_ms(self) -> int | None:
        """How long the player was in the air — jump to landing."""
        if self.jump_frame is None or self.land_frame is None:
            return None
        return round((self.land_frame - self.jump_frame) / self.fps * 1000)


@dataclass
class _ShotEvent:
    shot_index: int
    frame: int                        # frame shot was registered
    outcome: str = "miss"
    make_frame: int | None = None     # frame BIB was detected
    basket_pos: tuple | None = None   # (cx, cy) for animation
    ball_at_release: _BallPos | None = None
    pose_result: _PoseResult | None = None
    timing: _ShotTiming | None = None
    arc_points: list[tuple[int, int]] = field(default_factory=list)


# ── Public TypedDicts ─────────────────────────────────────────────────────────────

class ShotStats(TypedDict):
    shot_index: int
    frame_start: int
    frame_end: int
    shot_outcome: str
    outcome_signal: str
    detection_method: str
    frames_analysed: int
    ball_detections: int
    hoop_detected: bool
    feedback: list[str]
    elbow_angle_deg: float | None
    release_height_pct: float | None
    follow_through_detected: bool | None
    pose_feedback: list[str]
    # Kept for frontend compatibility
    release_angle_deg: float | None
    arc_rating: str
    apex_frame: int | None
    # Timing
    setup_duration_ms: int | None   # setup phase duration (setup → jump)
    jump_to_release_ms: int | None  # when in the jump the ball was released
    time_airborne_ms:   int | None  # player hang time (jump → landing)


class ShootingSummary(TypedDict):
    total_shots: int
    makes: int
    misses: int
    make_pct: float | None
    avg_release_angle: float | None


class AnalysisResult(TypedDict):
    shots: list[ShotStats]
    summary: ShootingSummary


# ── Basket selection ──────────────────────────────────────────────────────────────

def _select_best_basket(
    candidates: list[_BasketCandidate],
    video_height: int,
) -> list[float] | None:
    """Stable basket bbox: median of top-20 high-confidence candidates."""
    if not candidates:
        return None
    filtered = [
        c for c in candidates
        if c.conf >= _CONF[3] and (c.bbox[1] + c.bbox[3]) / 2 < video_height * 0.70
    ]
    pool = filtered if filtered else candidates
    top  = sorted(pool, key=lambda c: c.conf, reverse=True)[:20]
    return [
        float(np.median([c.bbox[0] for c in top])),
        float(np.median([c.bbox[1] for c in top])),
        float(np.median([c.bbox[2] for c in top])),
        float(np.median([c.bbox[3] for c in top])),
    ]


# ── Arc fitting ──────────────────────────────────────────────────────────────────

def _fit_shot_arc(
    ball_pos: list[_BallPos],
    frame_start: int,
    frame_end: int,
    frame_width: int,
) -> list[tuple[int, int]]:
    """Fit a parabola to ball positions in the shot window. Returns (x,y) points."""
    pts = [p for p in ball_pos if frame_start <= p.frame <= frame_end]
    if len(pts) < 3:
        return []
    xs = np.array([p.cx for p in pts], dtype=float)
    ys = np.array([p.cy for p in pts], dtype=float)
    if xs.max() - xs.min() < frame_width * 0.02:   # 2% — relaxed for non-frontal angles
        return []
    try:
        coeffs = np.polyfit(xs, ys, 2)
    except Exception:
        return []
    x_min, x_max = float(xs.min()), float(xs.max())
    arc_xs = np.linspace(x_min, x_max, 80)
    arc_ys = np.polyval(coeffs, arc_xs)
    return [(int(x), int(y)) for x, y in zip(arc_xs, arc_ys)]


def _compute_release_angle(
    ball_pos: list[_BallPos],
    shot_frame: int,
    frame_width: int,
) -> float | None:
    """Compute the release angle (degrees from horizontal) from ball trajectory.

    Uses a short window around the shot frame so only the initial upward arc
    is fitted — including the full trajectory to the basket would distort the
    release angle toward the downward portion of the parabola.
    """
    # ~2 seconds of ball data near the release (wider window catches late-detectable
    # balls that are occluded near the hands from non-frontal camera angles)
    pts = [p for p in ball_pos if shot_frame - 5 <= p.frame <= shot_frame + 60]
    if len(pts) < 3:
        return None
    xs = np.array([p.cx for p in pts], dtype=float)
    ys = np.array([p.cy for p in pts], dtype=float)
    if xs.max() - xs.min() < frame_width * 0.02:   # relaxed: 2% vs old 3%
        return None
    try:
        coeffs = np.polyfit(xs, ys, 2)
    except Exception:
        return None
    # Evaluate slope at the release x-position (earliest detected ball point)
    earliest = min(pts, key=lambda p: p.frame)
    x_rel    = float(earliest.cx)
    slope    = 2 * coeffs[0] * x_rel + coeffs[1]
    # Determine direction of travel (left-to-right vs right-to-left)
    latest      = max(pts, key=lambda p: p.frame)
    going_right = latest.cx > earliest.cx
    # Image y increases downward; upward ball motion = negative slope when going right
    angle_deg = float(np.degrees(np.arctan(-slope if going_right else slope)))
    if not (0.0 < angle_deg < 90.0):
        return None
    return round(angle_deg, 1)


def _arc_rating(angle: float | None) -> str:
    """Classify a release angle into coaching categories."""
    if angle is None:
        return "unknown"
    if angle < 38:
        return "too_flat"
    if angle > 60:
        return "too_steep"
    return "good"


# ── Pose helpers ──────────────────────────────────────────────────────────────────

def _iou(a: list[float], b: list[float]) -> float:
    """IoU for two [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _select_shooter_idx(
    bboxes: np.ndarray,
    shooter_bbox: list[float] | None,
    ball_at_release: _BallPos | None,
) -> int:
    """Return the index into bboxes of the person most likely to be the shooter.

    Priority:
      1. IoU with the Player Shooting bbox from Pass 1 — the ground truth anchor.
      2. Bbox-centre → ball distance — fallback when no Pass-1 bbox is available.
      3. Index 0 — last resort.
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


# ── Pose analysis ─────────────────────────────────────────────────────────────────

def _run_full_pose_pass(
    input_path: str,
    total_frames: int,
    ball_pos: list[_BallPos],
    frame_detections: dict[int, list],
    on_progress=None,
) -> dict[int, np.ndarray]:
    """Run yolov8l-pose on every frame of the clip (single pass).
    yolov8l-pose is the large model — significantly more accurate than the
    medium variant, especially for non-frontal (back/side) views.

    Selects the shooter per frame using IoU with the Player Shooting bbox
    (primary) or ball proximity (fallback). Returns {frame_idx: kps_17x3}.
    """
    from ultralytics import YOLO

    logger.info("Pose pass: loading yolov8l-pose.pt for %d frames …", total_frames)
    pose_model = YOLO("yolov8l-pose.pt")

    ball_by_frame: dict[int, _BallPos] = {p.frame: p for p in ball_pos}
    shoot_by_frame: dict[int, list[float]] = {}
    for fi, dets in frame_detections.items():
        for det in dets:
            if det[0] == _SHOOT_CLS:
                shoot_by_frame[fi] = list(det[1:5])
                break

    cap = cv2.VideoCapture(input_path)
    global_kps: dict[int, np.ndarray] = {}
    fi = 0

    while True:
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
    del pose_model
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
    """Extract per-shot biomechanics from pre-selected global keypoints.
    No model loading — uses the output of _run_full_pose_pass."""
    win_end   = min(total_frames - 1, shot_frame + _POSE_WINDOW_AFTER)
    win_start = max(0, shot_frame - _POSE_WINDOW_AFTER * 2)
    f_after   = min(total_frames - 1, shot_frame + 1)

    frame_kps = {f: kps for f, kps in global_kps.items() if win_start <= f <= win_end}
    _empty = _PoseResult(
        elbow_angle_deg=None, release_height_pct=None,
        follow_through_detected=None, pose_feedback=[],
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

    # Follow-through: check 20 frames after shot_frame (wider window gives more
    # post-release frames — true release is typically 5-15 frames after shot_frame).
    follow_through_detected: bool | None = None
    post_frames = sorted(f for f in frame_kps if f > shot_frame)[:20]
    ft_votes = ft_total = 0
    for pf in post_frames:
        kp = frame_kps[pf]
        w_p, e_p = kp[wrist_idx], kp[elbow_idx]
        if w_p[2] > _POSE_CONF_THR and e_p[2] > _POSE_CONF_THR:
            ft_total += 1
            if w_p[1] > e_p[1]:   # wrist y > elbow y → goose-neck finish
                ft_votes += 1
    if ft_total >= 2:
        follow_through_detected = (ft_votes / ft_total) >= 0.6

    pose_feedback: list[str] = []
    if elbow_angle_deg is not None:
        if elbow_angle_deg < 70:
            pose_feedback.append(f"Elbow too bent at release ({elbow_angle_deg:.0f}°) — aim for ~90°.")
        elif elbow_angle_deg > 120:
            pose_feedback.append(f"Elbow too straight ({elbow_angle_deg:.0f}°) — bend it more.")
        else:
            pose_feedback.append(f"Good elbow position at release ({elbow_angle_deg:.0f}°).")
    if release_height_pct is not None and release_height_pct > 0.6:
        pose_feedback.append("Try releasing the ball at a higher point.")
    if follow_through_detected is False:
        pose_feedback.append("Work on your follow-through — snap the wrist after release.")

    return _PoseResult(
        elbow_angle_deg=elbow_angle_deg,
        release_height_pct=release_height_pct,
        follow_through_detected=follow_through_detected,
        pose_feedback=pose_feedback,
        shooting_side=shooting_side,
        release_frame_idx=shot_frame,
        after_release_frame_idx=f_after,
        frame_keypoints=frame_kps,
    )


# ── Signal processing helpers ─────────────────────────────────────────────────────

def _smooth_1d(y: np.ndarray, window: int = 9, poly: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing. Falls back to a simple moving average if
    scipy is unavailable or the window is larger than the data."""
    n = len(y)
    if n < 3:
        return y.copy()
    w = min(window, n) if (min(window, n) % 2 == 1) else min(window, n) - 1
    w = max(w, 3)
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(y, w, min(poly, w - 1)).astype(float)
    except ImportError:
        kernel = np.ones(w) / w
        return np.convolve(y, kernel, mode="same").astype(float)


def _interpolate_ankle_gaps(
    ankle_data: list[tuple[int, float]],
    max_gap: int = 5,
) -> list[tuple[int, float]]:
    """Linearly fill gaps ≤ max_gap frames so np.gradient sees a uniform series."""
    if len(ankle_data) < 2:
        return ankle_data
    result: list[tuple[int, float]] = []
    for i, (f1, y1) in enumerate(ankle_data):
        result.append((f1, y1))
        if i + 1 >= len(ankle_data):
            break
        f2, y2 = ankle_data[i + 1]
        gap = f2 - f1 - 1
        if 0 < gap <= max_gap:
            for g in range(1, gap + 1):
                result.append((f1 + g, y1 + (y2 - y1) * g / (gap + 1)))
    return result


def _find_true_release(
    ball_pos: list[_BallPos],
    frame_keypoints: dict[int, np.ndarray],
    shot_frame: int,
    shooting_side: str,
    fps: float,
) -> int:
    """Return the frame the ball physically separates from the hand.

    Scans up to 700ms after shot_frame for ball-to-wrist distance consistently
    exceeding 1.5× ball width (3 of any 5 consecutive frames). Returns
    shot_frame unchanged when ball data is too sparse to be confident.
    """
    wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST
    elbow_idx = _L_ELBOW if shooting_side == "left" else _R_ELBOW
    search_end = shot_frame + int(fps * 0.7)

    in_window = [p for p in ball_pos if shot_frame <= p.frame <= search_end and p.w > 0]
    if len(in_window) < 3:
        return shot_frame

    kp_frames = sorted(frame_keypoints.keys())
    separated: list[int] = []

    for bp in in_window:
        near = [f for f in kp_frames if abs(f - bp.frame) <= 3]
        if not near:
            continue
        kps = frame_keypoints[min(near, key=lambda f: abs(f - bp.frame))]

        hand = kps[wrist_idx]
        if hand[2] < _POSE_CONF_THR * 0.5:
            hand = kps[elbow_idx]          # elbow fallback when wrist occluded
        if hand[2] < _POSE_CONF_THR * 0.5:
            continue

        if float(np.hypot(bp.cx - hand[0], bp.cy - hand[1])) > 1.5 * bp.w:
            separated.append(bp.frame)

    if len(separated) < 3:
        return shot_frame

    separated.sort()
    for i in range(len(separated) - 2):
        if len([f for f in separated if separated[i] <= f <= separated[i] + 5]) >= 3:
            return separated[i]

    return shot_frame


# ── Shot timing detection (hip-velocity state machine) ───────────────────────────
#
# Approach from the Ammar-Ali234/Basketball-Jump-Shot reference, adapted for
# offline multi-shot analysis with Savitzky-Golay smoothing and a wrist-above-
# nose release signal as fallback when ball detection is sparse.
#
# Phase flow: Stance → Jump → Release → Landing

def _detect_shot_timing_hip(
    global_kps: dict[int, np.ndarray],
    shot_frame: int,
    fps: float,
    frame_height: int,
    ball_pos: list[_BallPos] | None,
    shooting_side: str,
) -> _ShotTiming:
    all_frames = sorted(global_kps.keys())
    if not all_frames:
        return _ShotTiming(None, None, shot_frame, None, fps)

    search_start = max(all_frames[0],  shot_frame - int(fps * 2))
    search_end   = min(all_frames[-1], shot_frame + int(fps * 2))
    frames       = [f for f in all_frames if search_start <= f <= search_end]

    if len(frames) < 5:
        return _ShotTiming(None, None, shot_frame, None, fps)

    # ── Hip-y time series ─────────────────────────────────────────────────────
    hip_data: list[tuple[int, float]] = []
    for f in frames:
        kps = global_kps[f]
        lh, rh = kps[_L_HIP], kps[_R_HIP]
        if lh[2] > _POSE_CONF_THR and rh[2] > _POSE_CONF_THR:
            hip_data.append((f, float((lh[1] + rh[1]) / 2)))
        elif lh[2] > _POSE_CONF_THR:
            hip_data.append((f, float(lh[1])))
        elif rh[2] > _POSE_CONF_THR:
            hip_data.append((f, float(rh[1])))

    if len(hip_data) < 5:
        return _ShotTiming(None, None, shot_frame, None, fps)

    hip_data = _interpolate_ankle_gaps(hip_data, max_gap=3)
    hy   = np.array([y for _, y in hip_data])
    hy_s = _smooth_1d(hy, window=min(7, len(hy) if len(hy) % 2 else len(hy) - 1))
    vel  = np.gradient(hy_s)   # negative = hips rising (jump), positive = falling

    jump_thresh  = frame_height * 0.010   # >1.0% height/frame upward
    still_thresh = frame_height * 0.005   # <0.5% height/frame → standing still
    land_thresh  = frame_height * 0.008   # >0.8% height/frame downward

    # ── Stance: last pre-shot frame where hips are quasi-still ───────────────
    stance_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if f >= shot_frame:
            break
        if abs(vel[i]) < still_thresh:
            stance_frame = f   # keep updating to get the LAST still frame

    # ── Jump: first frame where hips rise faster than jump_thresh ─────────────
    jump_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if stance_frame is not None and f < stance_frame:
            continue
        if vel[i] < -jump_thresh:
            jump_frame = f
            logger.debug("Jump (hip vel): frame %d  vel=%.2f", f, vel[i])
            break

    # ── True release: ball-wrist separation (primary) ─────────────────────────
    true_release = shot_frame
    if ball_pos is not None:
        true_release = _find_true_release(
            ball_pos, global_kps, shot_frame, shooting_side, fps,
        )

    # Wrist-above-nose (secondary) — fires when ball detection is too sparse
    if true_release == shot_frame and jump_frame is not None:
        wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST
        for f, _ in hip_data:
            if f < jump_frame:
                continue
            kps  = global_kps.get(f)
            if kps is None:
                continue
            nose  = kps[0]
            wrist = kps[wrist_idx]
            if (nose[2] > _POSE_CONF_THR and wrist[2] > _POSE_CONF_THR
                    and wrist[1] < nose[1] - frame_height * 0.03):
                true_release = f
                logger.debug("Release (wrist-above-nose): frame %d", f)
                break

    # ── Landing: hips fall back down after release ────────────────────────────
    land_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if f <= true_release:
            continue
        if vel[i] > land_thresh:
            land_frame = f
            break

    if jump_frame is not None and land_frame is None:
        cap_f = jump_frame + int(fps * 0.7)
        if any(f >= cap_f for f in frames):
            land_frame = cap_f

    setup_frame = stance_frame
    if setup_frame is None and jump_frame is not None:
        setup_frame = max(frames[0], jump_frame - int(fps * 0.5))

    logger.info(
        "Hip timing — stance:%s jump:%s release:%d land:%s | setup→jump:%s air:%s",
        setup_frame, jump_frame, true_release, land_frame,
        (round((jump_frame - setup_frame) / fps * 1000) if jump_frame and setup_frame else None),
        (round((land_frame  - jump_frame)  / fps * 1000) if land_frame  and jump_frame  else None),
    )
    return _ShotTiming(
        setup_frame=setup_frame,
        jump_frame=jump_frame,
        release_frame=true_release,
        land_frame=land_frame,
        fps=fps,
    )


# ── Drawing helpers ───────────────────────────────────────────────────────────────

def _draw_pose(
    frame: np.ndarray,
    kps: np.ndarray,
    shooting_side: str,
    elbow_angle: float | None,
    show_followthrough: bool | None,
) -> None:
    shoot_elbow_idx = _L_ELBOW if shooting_side == "left" else _R_ELBOW
    shoot_wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST

    for i, j in _POSE_SKELETON:
        if kps[i][2] > _POSE_CONF_THR and kps[j][2] > _POSE_CONF_THR:
            cv2.line(frame,
                     (int(kps[i][0]), int(kps[i][1])),
                     (int(kps[j][0]), int(kps[j][1])),
                     _COL_SKELETON, 1, cv2.LINE_AA)

    for idx in range(17):
        if kps[idx][2] > _POSE_CONF_THR:
            x, y = int(kps[idx][0]), int(kps[idx][1])
            if idx == shoot_elbow_idx:
                cv2.circle(frame, (x, y), 3, _COL_ELBOW, -1, cv2.LINE_AA)
            elif idx == shoot_wrist_idx:
                cv2.circle(frame, (x, y), 3, _COL_WRIST, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), 2, _COL_KEYPOINT, -1, cv2.LINE_AA)

    if elbow_angle is not None and kps[shoot_elbow_idx][2] > _POSE_CONF_THR:
        ex, ey = int(kps[shoot_elbow_idx][0]), int(kps[shoot_elbow_idx][1])
        cv2.putText(frame, f"{elbow_angle:.0f}deg", (ex + 8, ey),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, _COL_ELBOW, 1, cv2.LINE_AA)

    if show_followthrough is not None and kps[shoot_wrist_idx][2] > _POSE_CONF_THR:
        wx, wy = int(kps[shoot_wrist_idx][0]), int(kps[shoot_wrist_idx][1])
        label = "FT" if show_followthrough else "NO FT"
        color = (128, 255, 128) if show_followthrough else (0, 80, 220)
        cv2.putText(frame, label, (wx + 8, wy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def _draw_make_animation(
    frame: np.ndarray,
    center_pos: tuple,
    progress: float,
) -> None:
    """Pulsing concentric circles on make — SwishAI style."""
    if not center_pos:
        return
    cx, cy = int(center_pos[0]), int(center_pos[1])

    alpha = 1.0
    if progress < 0.15:
        alpha = progress / 0.15
    elif progress > 0.85:
        alpha = (1.0 - progress) / 0.15

    overlay = frame.copy()
    for i in range(4):
        delay      = i * 0.1
        denom      = max(1 - delay, 1e-6)
        local_prog = max(0.0, min(1.0, (progress - delay) / denom))
        if local_prog > 0:
            radius    = int(20 + local_prog * 100)
            thickness = max(2, int(8 * (1 - local_prog)))
            cv2.circle(overlay, (cx, cy), radius, (0, 215, 255), thickness)

    pulse = 1.0 + np.sin(progress * np.pi * 4) * 0.3
    cv2.circle(overlay, (cx, cy), int(15 * pulse), (0, 255, 255), -1)
    cv2.addWeighted(overlay, alpha * 0.7, frame, 1 - alpha * 0.3, 0, frame)


def _draw_hud(
    frame: np.ndarray,
    shots: int,
    makes: int,
    width: int,
    height: int,
) -> None:
    """SwishAI-style semi-transparent stats panel at bottom of frame."""
    panel_h = 100
    panel_w = min(700, width - 30)
    x, y    = 15, height - panel_h - 15

    sub  = frame[y:y + panel_h, x:x + panel_w]
    dark = np.full(sub.shape, 30, dtype=np.uint8)
    cv2.addWeighted(sub, 0.2, dark, 0.8, 0, sub)
    frame[y:y + panel_h, x:x + panel_w] = sub
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (0, 200, 255), 2)

    font  = cv2.FONT_HERSHEY_SIMPLEX
    col_w = panel_w // 3

    def _col(off_x: int, label: str, value: str, color=(255, 255, 255)) -> None:
        cv2.putText(frame, label,     (x + off_x, y + 30), font, 0.5, (180, 180, 180), 1)
        cv2.putText(frame, str(value),(x + off_x, y + 70), font, 1.3, color, 3)

    _col(20,            "SHOTS",   shots)
    _col(20 + col_w,    "BASKETS", makes, (0, 255, 100))

    acc   = (makes / shots * 100) if shots > 0 else 0.0
    acc_x = x + 2 * col_w + 20
    cv2.putText(frame, "ACCURACY",       (acc_x, y + 30), font, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, f"{acc:.1f}%",    (acc_x, y + 70), font, 1.0, (0, 255, 255), 2)

    bar_x, bar_y = acc_x, y + 82
    bar_w = col_w - 40
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (60, 60, 60), -1)
    fill = int((acc / 100) * bar_w)
    if fill > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 8), (0, 200, 255), -1)


# ── Timing HUD ───────────────────────────────────────────────────────────────────

def _draw_timing_hud(
    frame: np.ndarray,
    shot: _ShotEvent,
    fi: int,
) -> None:
    """Top-left timing panel — values fill in progressively as events happen.
    Airborne time counts up live until landing, then locks to final value."""
    if shot.timing is None:
        return

    timing = shot.timing
    # Extend the display window to land_frame + 1 second so LANDED always
    # shows on screen. Fall back to the fixed window if no landing was detected.
    if timing.land_frame is not None:
        win_end = timing.land_frame + int(timing.fps)
    else:
        win_end = shot.frame + _POSE_WINDOW_AFTER

    # Nothing before setup/jump
    first_event = timing.setup_frame or timing.jump_frame or timing.release_frame
    if fi < first_event or fi > win_end:
        return

    # Phase label
    if timing.land_frame is not None and fi >= timing.land_frame:
        phase, phase_col = "LANDED",   (128, 255, 128)
    elif timing.jump_frame is not None and fi >= timing.jump_frame:
        phase, phase_col = "IN AIR",   (0, 200, 255)
    elif timing.setup_frame is not None and fi >= timing.setup_frame:
        phase, phase_col = "SETUP",    (255, 200, 0)
    else:
        return

    lines: list[tuple[str, tuple]] = [
        (f"SHOT {shot.shot_index}", (255, 255, 255)),
        (phase, phase_col),
    ]

    # SETUP: counts up from 0 while in setup phase, locks when player jumps
    if timing.setup_frame is not None and fi >= timing.setup_frame:
        if timing.jump_frame is not None and fi >= timing.jump_frame:
            t_setup = timing.setup_duration_ms()
            if t_setup is not None:
                lines.append((f"Setup          {t_setup}ms", (200, 200, 200)))
        else:
            live_ms = round((fi - timing.setup_frame) / timing.fps * 1000)
            lines.append((f"Setup          {live_ms}ms...", (255, 200, 0)))

    # AIR TIME: counts up live until landing is detected, then locks.
    if timing.jump_frame is not None and fi >= timing.jump_frame:
        if timing.land_frame is not None and fi >= timing.land_frame:
            t_air = timing.time_airborne_ms()
            lines.append((f"Air Time       {t_air}ms", (128, 255, 128)))
        else:
            live_ms = round((fi - timing.jump_frame) / timing.fps * 1000)
            lines.append((f"Air Time       {live_ms}ms...", (0, 200, 255)))

    # JUMP → RELEASE: appears at release frame, shows when in the jump they let go
    if timing.jump_frame is not None and fi >= timing.release_frame:
        t = timing.jump_to_release_ms()
        if t is not None:
            lines.append((f"Jump->Release  {t}ms", (200, 200, 200)))

    font    = cv2.FONT_HERSHEY_SIMPLEX
    scale   = 0.48
    pad     = 8
    lh      = 20
    panel_w = 235
    panel_h = pad * 2 + len(lines) * lh
    x, y    = 15, 15

    roi = frame[y:y + panel_h, x:x + panel_w]
    if roi.shape[:2] == (panel_h, panel_w):
        dark = np.full(roi.shape, 20, dtype=np.uint8)
        cv2.addWeighted(roi, 0.2, dark, 0.8, 0, roi)
        frame[y:y + panel_h, x:x + panel_w] = roi
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (60, 60, 60), 1)

    for i, (text, col) in enumerate(lines):
        ty = y + pad + (i + 1) * lh - 4
        cv2.putText(frame, text, (x + pad, ty), font, scale, col, 1, cv2.LINE_AA)


# ── Summary ───────────────────────────────────────────────────────────────────────

def _compute_summary(shots_stats: list[ShotStats]) -> ShootingSummary:
    total  = len(shots_stats)
    makes  = sum(1 for s in shots_stats if s["shot_outcome"] == "make")
    misses = sum(1 for s in shots_stats if s["shot_outcome"] == "miss")
    valid_angles = [s["release_angle_deg"] for s in shots_stats if s["release_angle_deg"] is not None]
    avg_angle    = round(sum(valid_angles) / len(valid_angles), 1) if valid_angles else None
    return ShootingSummary(
        total_shots=total,
        makes=makes,
        misses=misses,
        make_pct=round(makes / total * 100, 1) if total > 0 else None,
        avg_release_angle=avg_angle,
    )


# ── Main pipeline ─────────────────────────────────────────────────────────────────

def analyse_shot(
    input_path: str,
    output_path: str,
    on_progress=None,
    on_phase=None,
) -> AnalysisResult:
    """Run the full shot analysis pipeline and write an annotated MP4."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info("Shot analysis: %dx%d @ %.1f fps ~%d frames | %s",
                width, height, fps, total, input_path)

    # Convert cooldowns to frames
    shot_cd   = int(fps * _SHOT_COOLDOWN_SECS)
    basket_cd = int(fps * _BASKET_COOLDOWN_SECS)
    anim_dur  = int(fps * _ANIM_SECS)

    if on_phase:    on_phase("scanning")
    if on_progress: on_progress(0, total)

    model = get_model()
    # Reset tracker state so each new clip starts clean
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    # ── Pass 1 ────────────────────────────────────────────────────────────────
    shots:             list[_ShotEvent]       = []
    basket_candidates: list[_BasketCandidate] = []
    ball_pos:          list[_BallPos]         = []
    frame_detections:  dict[int, list]        = {}

    last_shot_frame   = -shot_cd
    last_basket_frame = -basket_cd
    last_basket_pos: tuple | None = None
    frames_read = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi = frames_read

        results = model.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml")

        dets: list = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id          = int(box.cls[0])
                conf            = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy          = int((x1 + x2) / 2), int((y1 + y2) / 2)

                # Track basket position for animation anchor
                if cls_id == _BASKET_CLS and conf >= _CONF[3]:
                    basket_candidates.append(_BasketCandidate([x1, y1, x2, y2], conf, fi))
                    last_basket_pos = (cx, cy)

                # Ball positions for pose release-frame selection
                if cls_id == _BALL_CLS and conf >= _CONF[0]:
                    ball_pos.append(_BallPos(fi, float(cx), float(cy), conf, float(x2 - x1)))

                # Shot detection — Player Shooting with cooldown
                if cls_id == _SHOOT_CLS and conf >= _CONF[4]:
                    if fi - last_shot_frame >= shot_cd:
                        shot = _ShotEvent(shot_index=len(shots) + 1, frame=fi)
                        shots.append(shot)
                        last_shot_frame = fi
                        logger.debug("Shot %d registered: frame %d conf=%.2f",
                                     shot.shot_index, fi, conf)

                # Make detection — Ball in Basket with cooldown
                if cls_id == _BIB_CLS and conf >= _CONF[1]:
                    if fi - last_basket_frame >= basket_cd:
                        last_basket_frame = fi
                        target_pos = last_basket_pos or (cx, cy)

                        # Auto-add shot if basket fires with no recent shot
                        if not shots or fi - shots[-1].frame > shot_cd * 2:
                            auto = _ShotEvent(
                                shot_index=len(shots) + 1,
                                frame=max(0, fi - int(fps * 0.5)),
                            )
                            shots.append(auto)
                            last_shot_frame = auto.frame
                            logger.debug("Auto-shot added at frame %d (make without shot)", fi)

                        # Pair make with most recent unresolved shot
                        for shot in reversed(shots):
                            if shot.outcome == "miss" and fi - shot.frame <= _MAKE_PAIR_WINDOW:
                                shot.outcome    = "make"
                                shot.make_frame = fi
                                shot.basket_pos = target_pos
                                logger.info("Make: shot %d @%d → make @%d",
                                            shot.shot_index, shot.frame, fi)
                                break

                # Collect for bbox drawing
                if cls_id in _BBOX_COLS and conf >= _MIN_DRAW_CONF:
                    dets.append((cls_id, x1, y1, x2, y2, conf))

        if dets:
            frame_detections[fi] = dets

        frames_read += 1
        if on_progress: on_progress(frames_read, total)

    cap.release()
    logger.info(
        "Pass 1: %d frames | %d shots | %d makes",
        frames_read, len(shots), sum(1 for s in shots if s.outcome == "make"),
    )

    # ── Basket selection ──────────────────────────────────────────────────────
    basket_bbox = _select_best_basket(basket_candidates, height)
    if basket_bbox:
        logger.info("Best basket: [%.0f,%.0f,%.0f,%.0f]", *basket_bbox)

    # ── Global pose pass (single model load, every frame) ─────────────────────
    if on_phase: on_phase("pose")
    if on_progress: on_progress(0, frames_read)

    global_kps = _run_full_pose_pass(
        input_path, frames_read, ball_pos, frame_detections,
        on_progress=on_progress,
    )

    if not shots:
        if on_phase: on_phase("no_shots")
        if on_progress: on_progress(1, 1)
        time.sleep(2)
    else:
        for shot in shots:
            ball_near = [p for p in ball_pos if abs(p.frame - shot.frame) <= int(fps)]
            shot.ball_at_release = (
                min(ball_near, key=lambda p: abs(p.frame - shot.frame))
                if ball_near else None
            )
            try:
                shot.pose_result = _compute_pose_result(
                    global_kps, shot.frame, shot.ball_at_release, height, frames_read,
                )
            except Exception:
                logger.exception("Pose result failed for shot %d", shot.shot_index)

    # ── Arc fitting ───────────────────────────────────────────────────────────
    for shot in shots:
        arc_end = shot.make_frame if shot.make_frame else shot.frame + 180
        shot.arc_points = _fit_shot_arc(ball_pos, shot.frame - 5, arc_end, width)
        if shot.arc_points:
            logger.debug("Shot %d arc: %d points", shot.shot_index, len(shot.arc_points))

    # ── Timing: hip-velocity state machine ────────────────────────────────────
    for shot in shots:
        shooting_side = shot.pose_result.shooting_side if shot.pose_result else "right"
        try:
            shot.timing = _detect_shot_timing_hip(
                global_kps, shot.frame, fps, height, ball_pos, shooting_side,
            )
        except Exception:
            logger.exception("Timing failed for shot %d", shot.shot_index)

    # Build ShotStats
    shots_stats: list[ShotStats] = []
    for shot in shots:
        pr  = shot.pose_result
        tm  = shot.timing
        nearby_ball = len([p for p in ball_pos if abs(p.frame - shot.frame) <= 90])

        release_angle = _compute_release_angle(ball_pos, shot.frame, width)
        rating        = _arc_rating(release_angle)

        feedback = [
            "MAKE — basket detected." if shot.outcome == "make"
            else "MISS — no basket detected in window.",
        ]
        if release_angle is not None:
            if rating == "too_flat":
                feedback.append(f"Release angle too flat ({release_angle:.0f}°) — aim for 45–55°.")
            elif rating == "too_steep":
                feedback.append(f"Release angle too steep ({release_angle:.0f}°) — bring it down to 45–55°.")
            else:
                feedback.append(f"Good release angle ({release_angle:.0f}°).")
        if pr:
            feedback.extend(pr.pose_feedback)

        shots_stats.append(ShotStats(
            shot_index=shot.shot_index,
            frame_start=shot.frame,
            frame_end=shot.make_frame if shot.outcome == "make" else shot.frame + 180,
            shot_outcome=shot.outcome,
            outcome_signal="bib" if shot.outcome == "make" else "miss",
            detection_method="player_shooting",
            frames_analysed=frames_read,
            ball_detections=nearby_ball,
            hoop_detected=basket_bbox is not None,
            feedback=feedback,
            elbow_angle_deg=pr.elbow_angle_deg if pr else None,
            release_height_pct=pr.release_height_pct if pr else None,
            follow_through_detected=pr.follow_through_detected if pr else None,
            pose_feedback=pr.pose_feedback if pr else [],
            release_angle_deg=release_angle,
            arc_rating=rating,
            apex_frame=None,
            setup_duration_ms=tm.setup_duration_ms() if tm else None,
            jump_to_release_ms=tm.jump_to_release_ms() if tm else None,
            time_airborne_ms=tm.time_airborne_ms() if tm else None,
        ))

    summary = _compute_summary(shots_stats)
    logger.info(
        "Summary: %d shots | %d makes | %d misses | %.0f%%",
        summary["total_shots"], summary["makes"], summary["misses"],
        summary["make_pct"] or 0,
    )

    # ── Pass 2: write annotated video ─────────────────────────────────────────
    if on_phase:    on_phase("annotating")
    if on_progress: on_progress(0, frames_read)

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_path, cv2.CAP_MSMF, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to initialise video writer.")

    logger.info("Pass 2: writing annotated video → %s", output_path)
    cap2 = cv2.VideoCapture(input_path)
    fi   = 0

    try:
        while True:
            ok, frame = cap2.read()
            if not ok:
                break

            out = frame.copy()

            # Running stats: count only events that have occurred up to this frame
            running_shots = sum(1 for s in shots if s.frame <= fi)
            running_makes = sum(
                1 for s in shots
                if s.outcome == "make"
                and s.make_frame is not None
                and s.make_frame <= fi
            )

            # Shot trajectory — ball trail + fitted parabola
            for shot in shots:
                if fi < shot.frame:
                    continue
                color     = (0, 200, 80) if shot.outcome == "make" else (0, 100, 255)
                arc_end_f = shot.make_frame if shot.make_frame else shot.frame + 180

                # ── 1. Actual ball trail (always shown when detections exist) ──
                # Grows frame-by-frame so the path builds up as the video plays.
                trail = [
                    (int(p.cx), int(p.cy))
                    for p in ball_pos
                    if shot.frame <= p.frame <= min(fi, arc_end_f)
                ]
                if len(trail) >= 2:
                    for j in range(1, len(trail)):
                        cv2.line(out, trail[j - 1], trail[j], color, 2, cv2.LINE_AA)
                for cx, cy in trail:
                    cv2.circle(out, (cx, cy), 4, color, -1, cv2.LINE_AA)

                # ── 2. Smooth parabola overlay (when fit succeeded) ────────────
                if shot.arc_points:
                    pts     = np.array(shot.arc_points, dtype=np.int32).reshape(-1, 1, 2)
                    overlay = out.copy()
                    cv2.polylines(overlay, [pts], False, color, 2, cv2.LINE_AA)
                    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)
                    apex = min(shot.arc_points, key=lambda p: p[1])
                    cv2.circle(out, apex, 6, color, -1, cv2.LINE_AA)

            # Per-class bboxes every frame
            for cls_id, x1, y1, x2, y2, conf in frame_detections.get(fi, []):
                colour = _BBOX_COLS[cls_id]
                label  = _BBOX_LABELS[cls_id]
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), colour, 2)
                cv2.putText(out, f"{label} {conf:.2f}", (int(x1), int(y1) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)

            # Per-shot: pose skeleton on all window frames + timing HUD
            for shot in shots:
                pr = shot.pose_result
                if pr is not None and fi in pr.frame_keypoints:
                    show_elbow = pr.elbow_angle_deg if fi == pr.release_frame_idx else None
                    show_ft    = pr.follow_through_detected if fi == pr.after_release_frame_idx else None
                    _draw_pose(out, pr.frame_keypoints[fi], pr.shooting_side, show_elbow, show_ft)
                _draw_timing_hud(out, shot, fi)

            # Bottom HUD
            _draw_hud(out, running_shots, running_makes, width, height)

            writer.write(out)
            fi += 1
            if on_progress: on_progress(fi, frames_read)

    finally:
        cap2.release()
        writer.release()

    return AnalysisResult(shots=shots_stats, summary=summary)
