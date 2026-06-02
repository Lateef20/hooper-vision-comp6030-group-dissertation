"""Per-metric calculations + cross-shot consistency.

Each metric function returns a `MetricResult` so the pipeline / frontend can
treat all metrics uniformly (value + status + verdict + detail + frame).
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from .pose import (
    _angle_between,
    _ankle_midpoint,
    _hip_centre,
    _safe_kps,
    _shoulder_width,
)
from .types import (
    MetricResult,
    _BallPos,
    _BasketCandidate,
    _POSE_CONF_THR,
    _NOSE,
    _L_SHOULDER, _R_SHOULDER,
    _L_ELBOW, _R_ELBOW,
    _L_WRIST, _R_WRIST,
    _L_HIP, _R_HIP,
    _L_KNEE, _R_KNEE,
    _L_ANKLE, _R_ANKLE,
)

logger = logging.getLogger(__name__)

# ── Threshold constants ────────────────────────────────────────────────────────
# Release angle (ball trajectory, degrees)
_ARC_TOO_FLAT_DEG    = 38
_ARC_TOO_STEEP_DEG   = 60

# Forearm angle at release (degrees, ideal 50–55°)
_FOREARM_TOO_FLAT_DEG   = 40
_FOREARM_TOO_STEEP_DEG  = 65

# Knee bend at deepest dip (degrees)
_KNEE_OVER_BEND_DEG   = 95
_KNEE_BARELY_BEND_DEG = 145

# Lateral drift and landing displacement (shoulder-widths)
_DRIFT_GOOD_SW    = 0.15
_DRIFT_MINOR_SW   = 0.40
_LANDING_GOOD_SW  = 0.20
_LANDING_MINOR_SW = 0.50

# Head stability (normalised spread, in shoulder-width units)
_HEAD_VERY_STABLE = 0.05
_HEAD_STABLE      = 0.10
_HEAD_MINOR       = 0.20

# Pocket position consistency across shots (spread in shoulder-widths)
_POCKET_VERY_CONSISTENT = 0.10
_POCKET_CONSISTENT      = 0.20
_POCKET_VARIABLE        = 0.35


# ── Basket selection ───────────────────────────────────────────────────────────

def _select_best_basket(
    candidates: list[_BasketCandidate],
    video_height: int,
    basket_conf_threshold: float = 0.15,
) -> list[float] | None:
    if not candidates:
        return None
    filtered = [
        c for c in candidates
        if c.conf >= basket_conf_threshold and (c.bbox[1] + c.bbox[3]) / 2 < video_height * 0.70
    ]
    pool = filtered if filtered else candidates
    top  = sorted(pool, key=lambda c: c.conf, reverse=True)[:20]
    return [
        float(np.median([c.bbox[0] for c in top])),
        float(np.median([c.bbox[1] for c in top])),
        float(np.median([c.bbox[2] for c in top])),
        float(np.median([c.bbox[3] for c in top])),
    ]


def _compute_release_angle_ball(
    ball_pos: list[_BallPos],
    shot_frame: int,
    frame_width: int,
) -> float | None:
    """Release angle from ball trajectory (parabola slope at the release point)."""
    pts = [p for p in ball_pos if shot_frame - 5 <= p.frame <= shot_frame + 60]
    if len(pts) < 3:
        return None
    xs = np.array([p.cx for p in pts], dtype=float)
    ys = np.array([p.cy for p in pts], dtype=float)
    if xs.max() - xs.min() < frame_width * 0.02:
        return None
    try:
        coeffs = np.polyfit(xs, ys, 2)
    except Exception:
        return None
    earliest = min(pts, key=lambda p: p.frame)
    x_rel    = float(earliest.cx)
    slope    = 2 * coeffs[0] * x_rel + coeffs[1]
    latest      = max(pts, key=lambda p: p.frame)
    going_right = latest.cx > earliest.cx
    angle_deg = float(np.degrees(np.arctan(-slope if going_right else slope)))
    if not (0.0 < angle_deg < 90.0):
        return None
    return round(angle_deg, 1)


def _arc_rating(angle: float | None) -> str:
    if angle is None:
        return "unknown"
    if angle < _ARC_TOO_FLAT_DEG:
        return "too_flat"
    if angle > _ARC_TOO_STEEP_DEG:
        return "too_steep"
    return "good"


# ── Follow-through ──────────────────────────────────────────────────────────────
# Peak-detection design (replaces a previous rigid threshold-voting scheme
# that consistently missed real follow-throughs — its window started at
# release+3 and so opened *after* the actual peak):
#
#   Window:  jump_frame .. release_frame + 1.5s
#            Wide enough to cover any shooter's full arm-rise → peak → hold,
#            regardless of how precisely release_frame is timed.
#   Score:   arm_extension_norm + wrist_lift_norm  per evaluable frame
#              arm_extension_norm = (shoulder→elbow→wrist) / 180
#              wrist_lift_norm    = max(0, shoulder_y − wrist_y) / torso_height
#   Smooth:  3-frame median on score (pose-model jitter).
#   Peak:    argmax of smoothed score across the window.
#   Detect:  peak arm ≥ 140°  AND  peak wrist above shoulder.
#
# `MetricResult.frame` is the peak frame, so the breakdown JPEG shows what
# the algorithm latched onto — diagnostic even when verdict is "no".

def _detect_follow_through(
    global_kps: dict[int, np.ndarray],
    jump_frame: int | None,
    release_frame: int,
    shooting_side: str,
    fps: float,
) -> MetricResult:
    wrist_idx    = _L_WRIST    if shooting_side == "left" else _R_WRIST
    elbow_idx    = _L_ELBOW    if shooting_side == "left" else _R_ELBOW
    shoulder_idx = _L_SHOULDER if shooting_side == "left" else _R_SHOULDER

    win_start = jump_frame if jump_frame is not None else release_frame - int(0.5 * fps)
    win_start = max(win_start, release_frame - int(fps * 0.5))
    win_start = max(0, win_start)
    win_end   = release_frame + int(1.5 * fps)
    frames_in_win = sorted(f for f in global_kps if win_start <= f <= win_end)

    evals: list[dict] = []
    for f in frames_in_win:
        kps = global_kps[f]
        sh, el, wr = kps[shoulder_idx], kps[elbow_idx], kps[wrist_idx]
        if sh[2] < _POSE_CONF_THR or el[2] < _POSE_CONF_THR or wr[2] < _POSE_CONF_THR:
            continue
        arm_angle = _angle_between(sh, el, wr)
        if arm_angle is None:
            continue

        hip = _hip_centre(kps)
        torso_h = abs(hip[1] - float(sh[1])) if hip is not None else 0.0
        if torso_h < 1.0:
            torso_h = 100.0  # avoids divide-by-zero on edge cases

        wrist_lift_norm = max(0.0, float(sh[1]) - float(wr[1])) / torso_h
        score = (arm_angle / 180.0) + wrist_lift_norm
        evals.append({
            "frame":                f,
            "score":                score,
            "arm_angle":            arm_angle,
            "wrist_lift":           wrist_lift_norm,
            "wrist_above_shoulder": float(wr[1]) < float(sh[1]),
        })

    if len(evals) < 5:
        logger.info("Follow-through: insufficient evaluable frames (%d) in window [%d,%d]",
                    len(evals), win_start, win_end)
        return MetricResult(
            value=None, status="insufficient_data",
            frame=release_frame, verdict="unknown",
            detail="Pose data too sparse to evaluate follow-through.",
        )

    scores = np.array([e["score"] for e in evals])
    smoothed = scores.copy()
    for i in range(1, len(scores) - 1):
        smoothed[i] = float(np.median(scores[i - 1:i + 2]))

    peak_idx   = int(np.argmax(smoothed))
    peak       = evals[peak_idx]
    peak_frame = peak["frame"]
    peak_angle = peak["arm_angle"]
    peak_lift  = peak["wrist_lift"]
    detected   = peak_angle >= 140.0 and peak["wrist_above_shoulder"]

    logger.debug(
        "Follow-through peak @ frame %d: arm=%.0f° wrist_lift=%.2f → detected=%s",
        peak_frame, peak_angle, peak_lift, detected,
    )

    if detected:
        detail = (f"Peak arm extension {peak_angle:.0f}°, wrist "
                  f"{peak_lift:.2f} torso-heights above shoulder.")
    elif peak_angle < 140.0:
        detail = (f"Arm only reached {peak_angle:.0f}° — needs ≥140° "
                  f"for a full follow-through.")
    else:
        detail = "Wrist never rose above shoulder height during the shot."

    return MetricResult(
        value=detected, status="measured",
        frame=peak_frame,
        verdict="yes" if detected else "no",
        detail=detail,
    )


# ── New per-shot metrics ────────────────────────────────────────────────────────

def _metric_forearm_release_angle(
    global_kps: dict[int, np.ndarray],
    release_frame: int,
    shooting_side: str,
) -> MetricResult:
    """Forearm-to-horizontal angle at release. Ideal 50–55°."""
    kps = _safe_kps(global_kps, release_frame, window=5)
    if kps is None:
        return MetricResult(value=None, status="missing", frame=release_frame,
                            verdict="unknown",
                            detail="No pose data at release frame.")

    elbow_idx = _L_ELBOW if shooting_side == "left" else _R_ELBOW
    wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST
    e, w = kps[elbow_idx], kps[wrist_idx]
    if e[2] < _POSE_CONF_THR or w[2] < _POSE_CONF_THR:
        return MetricResult(value=None, status="insufficient_data",
                            frame=release_frame, verdict="unknown",
                            detail="Elbow or wrist not visible at release.")

    dx = float(w[0] - e[0])
    dy = float(w[1] - e[1])
    angle = float(np.degrees(np.arctan2(-dy, abs(dx) + 1e-6)))
    angle = round(angle, 1)
    if angle < _FOREARM_TOO_FLAT_DEG:
        verdict, detail = "too_flat", f"Forearm only {angle}° — aim for 50–55°."
    elif angle > _FOREARM_TOO_STEEP_DEG:
        verdict, detail = "too_steep", f"Forearm at {angle}° — too vertical."
    else:
        verdict, detail = "good", f"Forearm at {angle}° — within ideal 50–55° band."
    return MetricResult(value=angle, status="measured",
                        frame=release_frame, verdict=verdict, detail=detail)


def _metric_knee_bend(
    global_kps: dict[int, np.ndarray],
    setup_frame: int | None,
    jump_frame: int | None,
    shooting_side: str,
) -> MetricResult:
    """Minimum knee angle during the load/dip phase (setup → jump)."""
    if setup_frame is None or jump_frame is None or jump_frame <= setup_frame:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="Setup or jump frame missing — cannot measure dip.")

    knee_idx, hip_idx, ankle_idx = (
        (_L_KNEE, _L_HIP, _L_ANKLE) if shooting_side == "left"
        else (_R_KNEE, _R_HIP, _R_ANKLE)
    )
    measurements: list[tuple[int, float]] = []
    for f in range(setup_frame, jump_frame + 1):
        kps = global_kps.get(f)
        if kps is None:
            continue
        ang = _angle_between(kps[hip_idx], kps[knee_idx], kps[ankle_idx])
        if ang is not None:
            measurements.append((f, ang))

    if len(measurements) < 3:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="Knee not visible during the load phase.")

    min_frame, min_angle = min(measurements, key=lambda fa: fa[1])
    min_angle = round(min_angle, 1)
    if min_angle < _KNEE_OVER_BEND_DEG:
        verdict = "over_bending"
        detail  = f"Deepest knee angle {min_angle}° — squatting more than needed."
    elif min_angle > _KNEE_BARELY_BEND_DEG:
        verdict = "barely_bending"
        detail  = f"Deepest knee angle {min_angle}° — almost no dip."
    else:
        verdict = "good"
        detail  = f"Deepest knee angle {min_angle}° — solid load."
    return MetricResult(value=min_angle, status="measured",
                        frame=min_frame, verdict=verdict, detail=detail)


def _metric_lateral_drift(
    global_kps: dict[int, np.ndarray],
    jump_frame: int | None,
    land_frame: int | None,
    release_frame: int,
) -> MetricResult:
    """Horizontal drift of hip centre between takeoff and the jump's peak."""
    if jump_frame is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="No takeoff frame — cannot measure drift.")

    end_frame = land_frame if land_frame is not None else release_frame + 15
    win = [f for f in global_kps if jump_frame <= f <= end_frame]
    if len(win) < 3:
        return MetricResult(value=None, status="insufficient_data",
                            frame=jump_frame, verdict="unknown",
                            detail="Pose data too sparse during jump.")

    hip_jump = _hip_centre(global_kps[jump_frame])
    if hip_jump is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=jump_frame, verdict="unknown",
                            detail="Hips not visible at takeoff.")

    best_y = float("inf")
    peak_frame = jump_frame
    for f in win:
        hc = _hip_centre(global_kps[f])
        if hc and hc[1] < best_y:
            best_y, peak_frame = hc[1], f

    hip_peak = _hip_centre(global_kps[peak_frame])
    sw = _shoulder_width(global_kps[jump_frame]) or _shoulder_width(global_kps[peak_frame])
    if hip_peak is None or sw is None or sw < 1.0:
        return MetricResult(value=None, status="insufficient_data",
                            frame=peak_frame, verdict="unknown",
                            detail="Insufficient data to normalise drift.")

    drift_px = hip_peak[0] - hip_jump[0]
    drift_norm = round(drift_px / sw, 2)
    if abs(drift_norm) < _DRIFT_GOOD_SW:
        verdict, detail = "good", f"Drift {drift_norm:+.2f} shoulder-widths — straight up jump."
    elif abs(drift_norm) < _DRIFT_MINOR_SW:
        verdict, detail = "minor", f"Drift {drift_norm:+.2f} shoulder-widths — slight fade."
    else:
        verdict, detail = "excessive", f"Drift {drift_norm:+.2f} shoulder-widths — leaning into the shot."
    return MetricResult(value=drift_norm, status="measured",
                        frame=peak_frame, verdict=verdict, detail=detail)


def _metric_landing_displacement(
    global_kps: dict[int, np.ndarray],
    jump_frame: int | None,
    land_frame: int | None,
) -> MetricResult:
    """Lateral distance between takeoff foot midpoint and landing foot midpoint."""
    if jump_frame is None or land_frame is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="Need both jump and landing frames.")

    jk = global_kps.get(jump_frame)
    lk = global_kps.get(land_frame)
    if jk is None or lk is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=land_frame, verdict="unknown",
                            detail="No pose data on takeoff or landing.")
    aj, al = _ankle_midpoint(jk), _ankle_midpoint(lk)
    sw = _shoulder_width(jk) or _shoulder_width(lk)
    if aj is None or al is None or sw is None or sw < 1.0:
        return MetricResult(value=None, status="insufficient_data",
                            frame=land_frame, verdict="unknown",
                            detail="Ankles not visible at jump/land.")

    disp_px = al[0] - aj[0]
    disp_norm = round(disp_px / sw, 2)
    if abs(disp_norm) < _LANDING_GOOD_SW:
        verdict, detail = "good", f"Landed {disp_norm:+.2f} shoulder-widths from takeoff — consistent base."
    elif abs(disp_norm) < _LANDING_MINOR_SW:
        verdict, detail = "minor", f"Landed {disp_norm:+.2f} shoulder-widths from takeoff."
    else:
        verdict, detail = "excessive", f"Landed {disp_norm:+.2f} shoulder-widths — significant drift."
    return MetricResult(value=disp_norm, status="measured",
                        frame=land_frame, verdict=verdict, detail=detail)


def _metric_ball_spin(
    input_path: str,
    ball_pos: list[_BallPos],
    release_frame: int,
) -> MetricResult:
    """Estimate ball rotation direction via dense optical flow on the ball ROI.

    Best-effort: returns low_confidence when the ball ROI is small / signal noisy.
    """
    post = sorted(
        [p for p in ball_pos if release_frame <= p.frame <= release_frame + 14
         and min(p.w, p.h) >= 24.0],
        key=lambda p: p.frame,
    )
    if len(post) < 4:
        return MetricResult(value=None, status="insufficient_data",
                            frame=release_frame, verdict="unknown",
                            detail="Ball too small or too few post-release detections to estimate spin.")

    cap = cv2.VideoCapture(input_path)
    rotation_signals: list[float] = []
    prev_gray = None
    sample_frame: int | None = None
    for bp in post:
        cap.set(cv2.CAP_PROP_POS_FRAMES, bp.frame)
        ok, frame = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (int(v) for v in bp.bbox)
        pad = 4
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(frame.shape[1], x2 + pad); y2 = min(frame.shape[0], y2 + pad)
        if x2 - x1 < 10 or y2 - y1 < 10:
            continue
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(cv2.resize(roi, (64, 64)), cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=2, winsize=15,
                iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
            )
            top    = flow[:32, :, 0].mean()
            bottom = flow[32:, :, 0].mean()
            rotation_signals.append(float(top - bottom))
            if sample_frame is None:
                sample_frame = bp.frame
        prev_gray = gray
    cap.release()

    if len(rotation_signals) < 3:
        return MetricResult(value=None, status="insufficient_data",
                            frame=release_frame, verdict="unknown",
                            detail="Could not compute optical flow on ball ROI.")

    avg = float(np.mean(rotation_signals))
    consistency = float(np.std(rotation_signals))
    confidence_ok = abs(avg) > consistency * 0.5 and abs(avg) > 0.3

    if not confidence_ok:
        return MetricResult(value=round(avg, 3), status="low_confidence",
                            frame=sample_frame or release_frame,
                            verdict="inconclusive",
                            detail=f"Spin signal noisy (Δ={avg:.2f} ± {consistency:.2f}). "
                                   "Higher resolution or closer-up footage would help.")

    direction = "backspin" if avg < 0 else "topspin_or_sidespin"
    detail    = ("Consistent backspin signal — good." if avg < 0
                 else "Spin direction suggests topspin or sidespin — backspin preferred.")
    return MetricResult(value=round(avg, 3), status="measured",
                        frame=sample_frame or release_frame,
                        verdict=direction, detail=detail)


def _metric_head_stability(
    global_kps: dict[int, np.ndarray],
    setup_frame: int | None,
    release_frame: int,
    fps: float,
) -> MetricResult:
    """Variance of head position relative to body during the shot."""
    win_start = setup_frame if setup_frame is not None else release_frame - int(fps)
    win_end   = release_frame + int(round(0.4 * fps))
    samples: list[tuple[int, float, float]] = []
    ref_sw: float | None = None

    for f in sorted(global_kps):
        if f < win_start or f > win_end:
            continue
        kps = global_kps[f]
        nose = kps[_NOSE]
        if nose[2] < _POSE_CONF_THR:
            continue
        hip = _hip_centre(kps)
        sw  = _shoulder_width(kps)
        if hip is None or sw is None or sw < 1.0:
            continue
        if ref_sw is None:
            ref_sw = sw
        samples.append((f, float(nose[0] - hip[0]) / ref_sw,
                           float(nose[1] - hip[1]) / ref_sw))

    if len(samples) < 4:
        return MetricResult(value=None, status="insufficient_data",
                            frame=release_frame, verdict="unknown",
                            detail="Head/hip data too sparse to measure stability.")

    dxs = np.array([s[1] for s in samples])
    dys = np.array([s[2] for s in samples])
    spread = float(np.hypot(dxs.std(), dys.std()))
    spread = round(spread, 3)

    mean_dx, mean_dy = float(dxs.mean()), float(dys.mean())
    worst_idx = int(np.argmax(np.hypot(dxs - mean_dx, dys - mean_dy)))
    worst_frame = samples[worst_idx][0]

    if spread < _HEAD_VERY_STABLE:
        verdict, detail = "very_stable", f"Head movement σ={spread} — very stable."
    elif spread < _HEAD_STABLE:
        verdict, detail = "stable",      f"Head movement σ={spread} — stable."
    elif spread < _HEAD_MINOR:
        verdict, detail = "minor",       f"Head movement σ={spread} — minor wobble."
    else:
        verdict, detail = "excessive",   f"Head movement σ={spread} — head is moving during the shot."
    return MetricResult(value=spread, status="measured",
                        frame=worst_frame, verdict=verdict, detail=detail)


def _metric_pocket(
    global_kps: dict[int, np.ndarray],
    ball_pos: list[_BallPos],
    setup_frame: int | None,
    jump_frame: int | None,
) -> tuple[MetricResult, tuple[float, float] | None]:
    """Per-shot pocket position. Returns (metric, normalised offset for cross-shot variance)."""
    if setup_frame is None or jump_frame is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="Need setup and jump frames."), None

    in_window = [p for p in ball_pos if setup_frame <= p.frame <= jump_frame]
    if not in_window:
        return MetricResult(value=None, status="insufficient_data",
                            frame=None, verdict="unknown",
                            detail="No ball detections during the load phase."), None

    pocket = max(in_window, key=lambda p: p.cy)
    kps = global_kps.get(pocket.frame)
    if kps is None:
        kps = _safe_kps(global_kps, pocket.frame, window=4)
    if kps is None:
        return MetricResult(value=None, status="insufficient_data",
                            frame=pocket.frame, verdict="unknown",
                            detail="No pose data at pocket frame."), None

    hip = _hip_centre(kps)
    sw  = _shoulder_width(kps)
    if hip is None or sw is None or sw < 1.0:
        return MetricResult(value=None, status="insufficient_data",
                            frame=pocket.frame, verdict="unknown",
                            detail="Hip/shoulder not visible at pocket."), None

    dx_norm = round((pocket.cx - hip[0]) / sw, 2)
    dy_norm = round((pocket.cy - hip[1]) / sw, 2)
    return MetricResult(
        value={"dx": dx_norm, "dy": dy_norm},
        status="measured",
        frame=pocket.frame,
        verdict="recorded",
        detail=f"Pocket at ({dx_norm:+.2f}, {dy_norm:+.2f}) shoulder-widths from hips.",
    ), (dx_norm, dy_norm)


def _cross_shot_pocket_consistency(
    offsets: list[tuple[float, float]],
) -> dict | None:
    """Std-dev of pocket positions across all shots in the session."""
    if len(offsets) < 3:
        return None
    dxs = np.array([o[0] for o in offsets])
    dys = np.array([o[1] for o in offsets])
    spread = float(round(float(np.hypot(dxs.std(), dys.std())), 3))
    if spread < _POCKET_VERY_CONSISTENT:
        verdict = "very_consistent"
    elif spread < _POCKET_CONSISTENT:
        verdict = "consistent"
    elif spread < _POCKET_VARIABLE:
        verdict = "variable"
    else:
        verdict = "inconsistent"
    return {
        "value": spread,
        "status": "measured",
        "verdict": verdict,
        "shots_evaluated": len(offsets),
    }
