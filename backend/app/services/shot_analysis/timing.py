"""Shot timing detection — hip-velocity state machine and release finders.

Extracted from pose.py. The three public functions here form a pipeline:
  _find_true_release      — ball-based release detection
  _find_release_from_wrist — pose-only wrist-apex release detection
  _detect_shot_timing     — combines both + setup/jump/land state machine
"""
from __future__ import annotations

import logging

import numpy as np

from .types import (
    Status,
    _BallPos,
    _L_ELBOW,
    _L_HIP,
    _L_WRIST,
    _NOSE,
    _POSE_CONF_THR,
    _R_ELBOW,
    _R_HIP,
    _R_WRIST,
    _ShotTiming,
)

logger = logging.getLogger(__name__)

# Hip velocity thresholds as a fraction of frame height (resolution-invariant).
# Tuned for amateur side-view footage where players may occupy only 10–25% of
# frame height.  Previous values (0.010 / 0.005 / 0.008) were too high and
# caused jump_frame to never be detected for small/distant players, silently
# nulling out knee_bend, lateral_drift, landing, and pocket.
_JUMP_VEL_THR  = 0.004   # upward hip velocity → shooter has left the ground
_STILL_VEL_THR = 0.003   # max hip velocity → shooter is standing still
_LAND_VEL_THR  = 0.004   # downward hip velocity → shooter has landed


def _smooth_1d(y: np.ndarray, window: int = 9, poly: int = 2) -> np.ndarray:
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


def _interpolate_gaps(
    data: list[tuple[int, float]],
    max_gap: int = 5,
) -> list[tuple[int, float]]:
    if len(data) < 2:
        return data
    result: list[tuple[int, float]] = []
    for i, (f1, y1) in enumerate(data):
        result.append((f1, y1))
        if i + 1 >= len(data):
            break
        f2, y2 = data[i + 1]
        gap = f2 - f1 - 1
        if 0 < gap <= max_gap:
            for g in range(1, gap + 1):
                result.append((f1 + g, y1 + (y2 - y1) * g / (gap + 1)))
    return result


def _find_true_release(
    ball_pos: list[_BallPos],
    frame_keypoints: dict[int, np.ndarray],
    shot_frame: int,
    jump_frame: int | None,
    shooting_side: str,
    fps: float,
) -> tuple[int | None, Status]:
    """Ball-based release detection. Returns (frame, status).

    Looks for the first sustained ball-hand separation inside a window that
    extends past the jump (or past shot_frame when jump isn't known). Returns
    'measured' when a cluster of 2+ separated frames within a 5-frame span is
    found; otherwise (None, 'estimated').
    """
    wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST
    elbow_idx = _L_ELBOW if shooting_side == "left" else _R_ELBOW

    anchor = jump_frame if jump_frame is not None else shot_frame
    search_start = shot_frame
    search_end   = anchor + int(fps * 1.0)
    if search_end <= search_start:
        search_end = search_start + int(fps * 1.0)

    in_window = [p for p in ball_pos if search_start <= p.frame <= search_end and p.w > 0]
    if len(in_window) < 2:
        return None, "estimated"

    kp_frames = sorted(frame_keypoints.keys())
    separated: list[int] = []
    for bp in in_window:
        near = [f for f in kp_frames if abs(f - bp.frame) <= 3]
        if not near:
            continue
        kps = frame_keypoints[min(near, key=lambda f: abs(f - bp.frame))]
        hand = kps[wrist_idx]
        if hand[2] < _POSE_CONF_THR * 0.5:
            hand = kps[elbow_idx]
        if hand[2] < _POSE_CONF_THR * 0.5:
            continue
        if float(np.hypot(bp.cx - hand[0], bp.cy - hand[1])) > 1.5 * bp.w:
            separated.append(bp.frame)

    if len(separated) < 2:
        return None, "estimated"
    separated.sort()
    for i in range(len(separated) - 1):
        if any(separated[i] <= f <= separated[i] + 5 and f != separated[i]
               for f in separated[i + 1:]):
            return separated[i], "measured"
    return None, "estimated"


def _find_release_from_wrist(
    global_kps: dict[int, np.ndarray],
    jump_frame: int | None,
    shot_frame: int,
    shooting_side: str,
    fps: float,
) -> tuple[int | None, Status]:
    """Pose-only release detection — independent of ball detections.

    Tracks shooting-wrist y across the window after jump/shot_frame, smooths,
    and locates the apex of the upward sweep (first frame where wrist
    velocity decelerates close to zero after its most-negative point).
    """
    wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST

    win_start = jump_frame if jump_frame is not None else shot_frame - int(fps * 0.5)
    win_end   = max(win_start + int(fps * 1.5), shot_frame + int(fps * 0.75))

    series: list[tuple[int, float]] = []
    for f in sorted(global_kps):
        if f < win_start or f > win_end:
            continue
        wr = global_kps[f][wrist_idx]
        if wr[2] < _POSE_CONF_THR * 0.6:
            continue
        series.append((f, float(wr[1])))

    if len(series) < 5:
        return None, "estimated"

    frames = [s[0] for s in series]
    ys     = np.array([s[1] for s in series])
    ys_s   = _smooth_1d(ys, window=5)
    vel    = np.gradient(ys_s)

    peak_idx = int(np.argmin(vel))
    peak_v   = float(vel[peak_idx])
    if peak_v >= 0:
        return None, "estimated"

    settle_threshold = abs(peak_v) * 0.15
    for i in range(peak_idx + 1, len(vel)):
        if vel[i] > -settle_threshold:
            return frames[i], "measured"

    return frames[-1], "low_confidence"


def _detect_shot_timing(
    global_kps: dict[int, np.ndarray],
    shot_frame: int,
    fps: float,
    frame_height: int,
    ball_pos: list[_BallPos] | None,
    shooting_side: str,
) -> _ShotTiming:
    all_frames = sorted(global_kps.keys())
    if not all_frames:
        return _ShotTiming(
            setup_frame=None, setup_status="missing",
            jump_frame=None,  jump_status="missing",
            release_frame=shot_frame, release_status="estimated",
            land_frame=None,  land_status="missing",
            fps=fps,
        )

    search_start = max(all_frames[0],  shot_frame - int(fps * 3))
    search_end   = min(all_frames[-1], shot_frame + int(fps * 2))
    frames       = [f for f in all_frames if search_start <= f <= search_end]
    if len(frames) < 5:
        return _ShotTiming(
            setup_frame=None, setup_status="missing",
            jump_frame=None,  jump_status="missing",
            release_frame=shot_frame, release_status="estimated",
            land_frame=None,  land_status="missing",
            fps=fps,
        )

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
        return _ShotTiming(
            setup_frame=None, setup_status="missing",
            jump_frame=None,  jump_status="missing",
            release_frame=shot_frame, release_status="estimated",
            land_frame=None,  land_status="missing",
            fps=fps,
        )

    hip_data = _interpolate_gaps(hip_data, max_gap=3)
    hy   = np.array([y for _, y in hip_data])
    hy_s = _smooth_1d(hy, window=min(7, len(hy) if len(hy) % 2 else len(hy) - 1))
    vel  = np.gradient(hy_s)

    jump_thresh  = frame_height * _JUMP_VEL_THR
    still_thresh = frame_height * _STILL_VEL_THR
    land_thresh  = frame_height * _LAND_VEL_THR

    stance_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if f >= shot_frame:
            break
        if abs(vel[i]) < still_thresh:
            stance_frame = f
    setup_status: Status = "measured" if stance_frame is not None else "estimated"

    jump_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if stance_frame is not None and f < stance_frame:
            continue
        if f > shot_frame:
            break
        if vel[i] < -jump_thresh:
            jump_frame = f
            break
    jump_status: Status = "measured" if jump_frame is not None else "missing"

    # Release detection: combine ball-based and pose-based signals
    ball_release, ball_status = (None, "estimated")
    if ball_pos is not None:
        ball_release, ball_status = _find_true_release(
            ball_pos, global_kps, shot_frame, jump_frame, shooting_side, fps,
        )
    pose_release, pose_status = _find_release_from_wrist(
        global_kps, jump_frame, shot_frame, shooting_side, fps,
    )

    true_release: int = shot_frame
    release_status: Status = "estimated"
    if ball_status == "measured" and pose_status == "measured":
        if abs(ball_release - pose_release) <= 3:
            true_release = int(round((ball_release + pose_release) / 2))
            release_status = "measured"
        else:
            true_release, release_status = pose_release, "measured"
    elif ball_status == "measured":
        true_release, release_status = ball_release, "measured"
    elif pose_status == "measured":
        true_release, release_status = pose_release, "measured"
    elif pose_status == "low_confidence" and pose_release is not None:
        true_release, release_status = pose_release, "low_confidence"

    # Final safety net — wrist-above-nose check
    if release_status == "estimated" and jump_frame is not None:
        wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST
        for f, _ in hip_data:
            if f < jump_frame:
                continue
            kps  = global_kps.get(f)
            if kps is None:
                continue
            nose, wrist = kps[_NOSE], kps[wrist_idx]
            if (nose[2] > _POSE_CONF_THR and wrist[2] > _POSE_CONF_THR
                    and wrist[1] < nose[1] - frame_height * 0.03):
                true_release, release_status = f, "low_confidence"
                break

    # Sanity cap: if release is implausibly far after shot_frame, rein it in.
    # This catches the wrong-person wrist-apex case (index-0 fallback in pose pass).
    _release_cap = shot_frame + int(fps * 1.5)
    if true_release > _release_cap:
        logger.warning(
            "Release frame %d is %.1fs after shot_frame %d — capping to shot_frame + 1.0s",
            true_release, (true_release - shot_frame) / fps, shot_frame,
        )
        true_release   = shot_frame + int(fps * 1.0)
        release_status = "estimated"

    land_frame: int | None = None
    for i, (f, _) in enumerate(hip_data):
        if f <= true_release:
            continue
        if vel[i] > land_thresh:
            land_frame = f
            break
    land_status: Status = "measured" if land_frame is not None else "missing"

    if jump_frame is not None and land_frame is None:
        cap_f = jump_frame + int(fps * 0.7)
        if any(f >= cap_f for f in frames):
            land_frame  = cap_f
            land_status = "estimated"

    if stance_frame is None and jump_frame is not None:
        stance_frame = max(frames[0], jump_frame - int(fps * 0.5))
        setup_status = "estimated"

    logger.info(
        "Timing — setup:%s(%s) jump:%s(%s) release:%d(%s) land:%s(%s)",
        stance_frame, setup_status, jump_frame, jump_status,
        true_release, release_status, land_frame, land_status,
    )
    return _ShotTiming(
        setup_frame=stance_frame,  setup_status=setup_status,
        jump_frame=jump_frame,     jump_status=jump_status,
        release_frame=true_release, release_status=release_status,
        land_frame=land_frame,     land_status=land_status,
        fps=fps,
    )
