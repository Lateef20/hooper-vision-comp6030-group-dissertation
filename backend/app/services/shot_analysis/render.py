"""Rendering: resolution-aware scale, draw helpers, frame extraction.

Everything that paints onto a frame lives here. `_RenderScale.from_dims(w, h)`
derives sizes from the input resolution so a 720p clip and a 4K clip end up
with comparable visual weight.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .pose import (
    _ankle_midpoint,
    _hip_centre,
    _safe_kps,
)
from .types import (
    _BallPos,
    _ShotEvent,
    _POSE_CONF_THR,
    _POSE_SKELETON,
    _POSE_WINDOW_AFTER,
    _NOSE,
    _L_SHOULDER, _R_SHOULDER,
    _L_ELBOW, _R_ELBOW,
    _L_WRIST, _R_WRIST,
    _L_HIP, _R_HIP,
    _L_KNEE, _R_KNEE,
    _L_ANKLE, _R_ANKLE,
)

logger = logging.getLogger(__name__)


# ── Colour palette (BGR) ────────────────────────────────────────────────────────
_BBOX_COLS: dict[int, tuple] = {
    0: (0, 165, 255),     # Ball           — orange
    1: (0, 215, 255),     # Ball in Basket — gold
    2: (180, 130, 90),    # Player         — slate blue (was harsh green)
    3: (0, 0, 255),       # Basket         — red
    4: (255, 100, 0),     # Player Shooting — blue
}
_BBOX_LABELS: dict[int, str] = {
    0: "Ball", 1: "IN BASKET", 2: "Player", 3: "Basket", 4: "Shooting",
}

_COL_SKELETON = (255, 80, 0)
_COL_KEYPOINT = (200, 160, 0)
_COL_ELBOW    = (0, 165, 255)
_COL_WRIST    = (128, 255, 128)
_COL_PEAK_FILL    = (255, 0, 255)
_COL_PEAK_OUTLINE = (0, 255, 255)

# Lighter font for video overlays — Hershey Duplex has smoother edges than
# Simplex and reads as a normal weight. Text thickness scales gently with
# resolution (1 at 720p, ~3 at 4K) — lines / boxes keep their bolder `scale.thick`.
_FONT = cv2.FONT_HERSHEY_DUPLEX


def _text_thick(scale: "_RenderScale") -> int:
    return max(1, round(scale.ref))


def _put_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float,
    color: tuple,
    thickness: int,
) -> None:
    """Draw text — any `°` characters are rendered as a small circle.

    OpenCV's Hershey fonts only support ASCII; the `°` glyph would otherwise
    render as a `?` placeholder, so we hand-draw it.
    """
    parts = text.split("°")
    cur_x, y = org
    for i, part in enumerate(parts):
        if part:
            cv2.putText(frame, part, (cur_x, y), _FONT, font_scale, color,
                        thickness, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(part, _FONT, font_scale, thickness)
            cur_x += tw
        if i < len(parts) - 1:
            (_, th), _ = cv2.getTextSize("0", _FONT, font_scale, thickness)
            r = max(2, int(th * 0.18))
            cx = cur_x + r + max(1, int(2 * font_scale))
            cy = y - int(th * 0.72)
            cv2.circle(frame, (cx, cy), r, color, thickness, cv2.LINE_AA)
            cur_x = cx + r + max(1, int(2 * font_scale))


# ── Render scale ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _RenderScale:
    """Pixel sizes derived from frame dimensions so overlays look comparable
    on 720p and 4K."""
    ref: float
    font: float
    thick: int
    kp_radius: int
    pad: int
    line_h: int
    peak_outer: int
    peak_inner: int
    peak_ring: int

    @classmethod
    def from_dims(cls, width: int, height: int) -> "_RenderScale":
        ref = max(1.0, min(width, height) / 720.0)
        return cls(
            ref=ref,
            font=max(0.5, 0.55 * ref),
            thick=max(2, round(2 * ref)),
            kp_radius=max(3, round(4 * ref)),
            pad=max(8, round(10 * ref)),
            line_h=max(20, round(24 * ref)),
            peak_outer=max(14, round(22 * ref)),
            peak_inner=max(8, round(13 * ref)),
            peak_ring=max(2, round(3 * ref)),
        )


# ── Pose / arc-peak / make celebration ──────────────────────────────────────────

def _draw_pose(
    frame: np.ndarray,
    kps: np.ndarray,
    shooting_side: str,
    elbow_angle: float | None,
    scale: _RenderScale,
) -> None:
    shoot_elbow_idx = _L_ELBOW if shooting_side == "left" else _R_ELBOW
    shoot_wrist_idx = _L_WRIST if shooting_side == "left" else _R_WRIST

    for i, j in _POSE_SKELETON:
        if kps[i][2] > _POSE_CONF_THR and kps[j][2] > _POSE_CONF_THR:
            cv2.line(frame,
                     (int(kps[i][0]), int(kps[i][1])),
                     (int(kps[j][0]), int(kps[j][1])),
                     _COL_SKELETON, scale.thick, cv2.LINE_AA)

    for idx in range(17):
        if kps[idx][2] > _POSE_CONF_THR:
            x, y = int(kps[idx][0]), int(kps[idx][1])
            if idx == shoot_elbow_idx:
                cv2.circle(frame, (x, y), scale.kp_radius, _COL_ELBOW, -1, cv2.LINE_AA)
            elif idx == shoot_wrist_idx:
                cv2.circle(frame, (x, y), scale.kp_radius, _COL_WRIST, -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), max(2, scale.kp_radius - 1),
                           _COL_KEYPOINT, -1, cv2.LINE_AA)

    if elbow_angle is not None and kps[shoot_elbow_idx][2] > _POSE_CONF_THR:
        ex, ey = int(kps[shoot_elbow_idx][0]), int(kps[shoot_elbow_idx][1])
        _put_text(frame, f"{elbow_angle:.0f}°",
                  (ex + int(8 * scale.ref), ey),
                  scale.font, _COL_ELBOW, _text_thick(scale))


def _draw_arc_peak(
    frame: np.ndarray, apex: tuple[int, int], fi: int, fps: float,
    scale: _RenderScale,
) -> None:
    """Big pulsing magenta dot with yellow outline + label."""
    cx, cy = apex
    pulse = 1.0 + 0.25 * float(np.sin(2.0 * np.pi * fi / max(fps, 1.0)))
    outer = max(scale.peak_outer, int(round(scale.peak_outer * pulse)))
    inner = max(scale.peak_inner, int(round(scale.peak_inner * pulse)))

    cv2.circle(frame, (cx, cy), outer + scale.peak_ring, (0, 0, 0),
               scale.peak_ring, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), outer, _COL_PEAK_OUTLINE,
               scale.peak_ring, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), inner, _COL_PEAK_FILL, -1, cv2.LINE_AA)
    label = "PEAK"
    (tw, th), _ = cv2.getTextSize(label, _FONT, scale.font, _text_thick(scale))
    cv2.putText(frame, label,
                (cx - tw // 2, cy - outer - max(6, int(8 * scale.ref))),
                _FONT, scale.font, _COL_PEAK_OUTLINE,
                _text_thick(scale), cv2.LINE_AA)


def _draw_make_animation(
    frame: np.ndarray, center_pos: tuple, progress: float, scale: _RenderScale,
) -> None:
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
            radius    = int((20 + local_prog * 100) * scale.ref)
            thickness = max(2, int(8 * scale.ref * (1 - local_prog)))
            cv2.circle(overlay, (cx, cy), radius, (0, 215, 255), thickness)

    pulse = 1.0 + np.sin(progress * np.pi * 4) * 0.3
    cv2.circle(overlay, (cx, cy), int(15 * scale.ref * pulse), (0, 255, 255), -1)
    cv2.addWeighted(overlay, alpha * 0.7, frame, 1 - alpha * 0.3, 0, frame)


# ── Bottom-of-frame HUD + per-shot panels ───────────────────────────────────────

def _draw_hud(
    frame: np.ndarray, shots: int, makes: int,
    width: int, height: int, scale: _RenderScale,
) -> None:
    panel_h = int(110 * scale.ref)
    panel_w = min(int(780 * scale.ref), width - int(30 * scale.ref))
    x, y    = int(15 * scale.ref), height - panel_h - int(15 * scale.ref)
    if x < 0 or y < 0 or x + panel_w > width or y + panel_h > height:
        return

    sub  = frame[y:y + panel_h, x:x + panel_w]
    dark = np.full(sub.shape, 30, dtype=np.uint8)
    cv2.addWeighted(sub, 0.2, dark, 0.8, 0, sub)
    frame[y:y + panel_h, x:x + panel_w] = sub
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h),
                  (0, 200, 255), scale.thick)

    font  = _FONT
    col_w = panel_w // 3

    def _col(off_x: int, label: str, value: str, color=(255, 255, 255)) -> None:
        cv2.putText(frame, label, (x + off_x, y + int(34 * scale.ref)),
                    font, 0.55 * scale.ref, (180, 180, 180), _text_thick(scale), cv2.LINE_AA)
        cv2.putText(frame, str(value), (x + off_x, y + int(82 * scale.ref)),
                    font, 1.4 * scale.ref, color, _text_thick(scale), cv2.LINE_AA)

    _col(int(20 * scale.ref), "SHOTS", shots)
    _col(int(20 * scale.ref) + col_w, "BASKETS", makes, (0, 255, 100))

    acc   = (makes / shots * 100) if shots > 0 else 0.0
    acc_x = x + 2 * col_w + int(20 * scale.ref)
    cv2.putText(frame, "ACCURACY", (acc_x, y + int(34 * scale.ref)),
                font, 0.55 * scale.ref, (180, 180, 180), _text_thick(scale), cv2.LINE_AA)
    cv2.putText(frame, f"{acc:.1f}%", (acc_x, y + int(82 * scale.ref)),
                font, 1.1 * scale.ref, (0, 255, 255), _text_thick(scale), cv2.LINE_AA)


def _draw_timing_hud(
    frame: np.ndarray, shot: _ShotEvent, fi: int, scale: _RenderScale,
) -> None:
    if shot.timing is None:
        return
    timing = shot.timing
    if timing.land_frame is not None:
        win_end = timing.land_frame + int(timing.fps)
    else:
        win_end = max(
            timing.release_frame + int(timing.fps * 2),
            shot.frame + _POSE_WINDOW_AFTER,
        )
    first_event = timing.setup_frame or timing.jump_frame or timing.release_frame
    if fi < first_event or fi > win_end:
        return

    if timing.land_frame is not None and fi >= timing.land_frame:
        phase, phase_col = "LANDED",   (128, 255, 128)
    elif timing.jump_frame is not None and fi >= timing.jump_frame:
        phase, phase_col = "IN AIR",   (0, 200, 255)
    elif timing.setup_frame is not None and fi >= timing.setup_frame:
        phase, phase_col = "SETUP",    (255, 200, 0)
    else:
        return

    def _mark(status: str) -> str:
        return "" if status == "measured" else "~"

    lines: list[tuple[str, tuple]] = [
        (f"SHOT {shot.shot_index}", (255, 255, 255)),
        (phase, phase_col),
    ]

    if timing.setup_frame is not None and fi >= timing.setup_frame:
        if timing.jump_frame is not None and fi >= timing.jump_frame:
            t = timing.setup_duration_ms()
            if t is not None:
                s = timing.derived_status(timing.setup_status, timing.jump_status)
                lines.append((f"Setup        {_mark(s)}{t}ms", (200, 200, 200)))
        else:
            live = round((fi - timing.setup_frame) / timing.fps * 1000)
            lines.append((f"Setup         {live}ms...", (255, 200, 0)))

    if timing.jump_frame is not None and fi >= timing.jump_frame:
        if timing.land_frame is not None and fi >= timing.land_frame:
            t = timing.time_airborne_ms()
            s = timing.derived_status(timing.jump_status, timing.land_status)
            lines.append((f"Air Time     {_mark(s)}{t}ms", (128, 255, 128)))
        else:
            live = round((fi - timing.jump_frame) / timing.fps * 1000)
            lines.append((f"Air Time      {live}ms...", (0, 200, 255)))

    if timing.jump_frame is not None and fi >= timing.release_frame:
        t = timing.jump_to_release_ms()
        if t is not None:
            s = timing.derived_status(timing.jump_status, timing.release_status)
            lines.append((f"Jump->Rel    {_mark(s)}{t}ms", (200, 200, 200)))

    pad    = scale.pad
    lh     = scale.line_h
    panel_w = int(360 * scale.ref)
    panel_h = pad * 2 + len(lines) * lh
    x, y    = int(15 * scale.ref), int(15 * scale.ref)

    h, w = frame.shape[:2]
    if x + panel_w > w or y + panel_h > h:
        return
    roi = frame[y:y + panel_h, x:x + panel_w]
    dark = np.full(roi.shape, 20, dtype=np.uint8)
    cv2.addWeighted(roi, 0.2, dark, 0.8, 0, roi)
    frame[y:y + panel_h, x:x + panel_w] = roi
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h),
                  (60, 60, 60), max(1, scale.thick - 1))

    for i, (text, col) in enumerate(lines):
        ty = y + pad + (i + 1) * lh - int(4 * scale.ref)
        _put_text(frame, text, (x + pad, ty),
                  scale.font, col, _text_thick(scale))


def _draw_feedback_panel(
    frame: np.ndarray, shot: _ShotEvent, fi: int,
    width: int, height: int, scale: _RenderScale,
) -> None:
    """Compact bottom-right panel — outcome + key metrics for the current shot."""
    if shot.timing is None and shot.pose_result is None:
        return
    win_start = shot.frame
    win_end = (shot.timing.land_frame + int(shot.timing.fps * 2)
               if shot.timing and shot.timing.land_frame
               else shot.frame + _POSE_WINDOW_AFTER + 60)
    if fi < win_start or fi > win_end:
        return

    ball_ang = shot.metrics.get("release_angle")
    fore_ang = shot.metrics.get("forearm_angle")
    elbow    = shot.metrics.get("elbow_angle")
    ft       = shot.metrics.get("follow_through")
    knee     = shot.metrics.get("knee_bend")

    outcome_txt = "MAKE" if shot.outcome == "make" else "MISS"
    outcome_col = (128, 255, 128) if shot.outcome == "make" else (0, 100, 255)

    def _fmt(metric, suffix=""):
        if metric is None or metric.value is None:
            return "—"
        if isinstance(metric.value, (int, float)):
            return f"{metric.value:.0f}{suffix}"
        if isinstance(metric.value, bool):
            return "Yes" if metric.value else "No"
        return str(metric.value)

    def _v_col(metric):
        if metric is None or metric.verdict in (None, "unknown", "inconclusive"):
            return (180, 180, 180)
        if metric.verdict in ("good", "very_stable", "stable", "yes"):
            return (128, 255, 128)
        if metric.verdict in ("minor",):
            return (0, 215, 255)
        return (0, 130, 255)

    lines: list[tuple[str, tuple]] = [
        (f"SHOT {shot.shot_index}   {outcome_txt}", outcome_col),
    ]
    if ball_ang and ball_ang.value is not None:
        lines.append((f"Release(ball) {_fmt(ball_ang, '°')}", _v_col(ball_ang)))
    if fore_ang and fore_ang.value is not None:
        lines.append((f"Release(arm)  {_fmt(fore_ang, '°')}", _v_col(fore_ang)))
    if elbow and elbow.value is not None:
        lines.append((f"Elbow         {_fmt(elbow, '°')}", _v_col(elbow)))
    if knee and knee.value is not None:
        lines.append((f"Knee dip      {_fmt(knee, '°')}", _v_col(knee)))
    if ft and ft.value is not None:
        lines.append((f"Follow-thru   {_fmt(ft)}", _v_col(ft)))

    pad     = scale.pad
    lh      = scale.line_h
    panel_w = int(420 * scale.ref)
    panel_h = pad * 2 + len(lines) * lh
    h, w = frame.shape[:2]
    x = w - panel_w - int(15 * scale.ref)
    y = h - panel_h - int(135 * scale.ref)
    if x < 0 or y < 0:
        return

    roi = frame[y:y + panel_h, x:x + panel_w]
    dark = np.full(roi.shape, 10, dtype=np.uint8)
    cv2.addWeighted(roi, 0.25, dark, 0.75, 0, roi)
    frame[y:y + panel_h, x:x + panel_w] = roi
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h),
                  outcome_col, max(2, scale.thick))

    for i, (text, col) in enumerate(lines):
        ty = y + pad + (i + 1) * lh - int(4 * scale.ref)
        _put_text(frame, text, (x + pad, ty),
                  scale.font, col, _text_thick(scale))


# ── Per-metric annotation helpers (used by frame extraction) ────────────────────

def _annotate_release_angle(
    img: np.ndarray, shot: _ShotEvent, ball_pos: list[_BallPos],
    scale: _RenderScale,
) -> None:
    tm = shot.timing
    release_f = tm.release_frame if tm else shot.frame
    arc_end = shot.make_frame if shot.make_frame else release_f + 90
    trail = sorted(
        [p for p in ball_pos if release_f <= p.frame <= arc_end],
        key=lambda p: p.frame,
    )
    if len(trail) < 2:
        return
    color = (0, 165, 255)
    pts = [(int(p.cx), int(p.cy)) for p in trail]
    for j in range(1, len(pts)):
        cv2.line(img, pts[j - 1], pts[j], color, scale.thick, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(img, pt, max(4, scale.kp_radius), color, -1, cv2.LINE_AA)
    earliest = pts[0]
    cv2.circle(img, earliest, scale.peak_inner, (0, 215, 255), -1, cv2.LINE_AA)
    m = shot.metrics.get("release_angle")
    if m and m.value is not None:
        _put_text(img, f"{m.value:.0f}°",
                  (earliest[0] + 12, earliest[1] - 6),
                  scale.font * 1.2, (0, 215, 255), _text_thick(scale))


def _annotate_arm(
    img: np.ndarray, kps: np.ndarray, shooting_side: str,
    scale: _RenderScale, value_label: str | None = None,
    col: tuple = (0, 215, 255),
) -> None:
    sh_idx = _L_SHOULDER if shooting_side == "left" else _R_SHOULDER
    el_idx = _L_ELBOW    if shooting_side == "left" else _R_ELBOW
    wr_idx = _L_WRIST    if shooting_side == "left" else _R_WRIST
    sh, el, wr = kps[sh_idx], kps[el_idx], kps[wr_idx]
    for a, b in ((sh, el), (el, wr)):
        if a[2] > _POSE_CONF_THR and b[2] > _POSE_CONF_THR:
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     col, scale.thick + 1, cv2.LINE_AA)
    for kp in (sh, el, wr):
        if kp[2] > _POSE_CONF_THR:
            cv2.circle(img, (int(kp[0]), int(kp[1])), scale.kp_radius + 2,
                       col, -1, cv2.LINE_AA)
    if value_label and el[2] > _POSE_CONF_THR:
        _put_text(img, value_label,
                  (int(el[0]) + 12, int(el[1]) + 4),
                  scale.font * 1.3, col, _text_thick(scale))


def _annotate_leg(
    img: np.ndarray, kps: np.ndarray, shooting_side: str,
    scale: _RenderScale, value_label: str | None = None,
) -> None:
    hip_idx, knee_idx, ankle_idx = (
        (_L_HIP, _L_KNEE, _L_ANKLE) if shooting_side == "left"
        else (_R_HIP, _R_KNEE, _R_ANKLE)
    )
    hp, kn, ak = kps[hip_idx], kps[knee_idx], kps[ankle_idx]
    col = (0, 255, 255)
    for a, b in ((hp, kn), (kn, ak)):
        if a[2] > _POSE_CONF_THR and b[2] > _POSE_CONF_THR:
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     col, scale.thick + 1, cv2.LINE_AA)
    for kp in (hp, kn, ak):
        if kp[2] > _POSE_CONF_THR:
            cv2.circle(img, (int(kp[0]), int(kp[1])), scale.kp_radius + 2,
                       col, -1, cv2.LINE_AA)
    if value_label and kn[2] > _POSE_CONF_THR:
        _put_text(img, value_label,
                  (int(kn[0]) + 12, int(kn[1]) + 4),
                  scale.font * 1.3, col, _text_thick(scale))


def _draw_movement_arrow(
    img: np.ndarray,
    from_pt: tuple[float, float],
    to_pt: tuple[float, float],
    scale: _RenderScale,
    value_label: str | None,
) -> None:
    """Draw an arrow from `from_pt` to `to_pt` with optional label at the tip."""
    cv2.circle(img, (int(from_pt[0]), int(from_pt[1])), scale.kp_radius + 3,
               (0, 165, 255), -1, cv2.LINE_AA)
    cv2.circle(img, (int(to_pt[0]), int(to_pt[1])), scale.kp_radius + 3,
               (128, 255, 128), -1, cv2.LINE_AA)
    cv2.arrowedLine(img, (int(from_pt[0]), int(from_pt[1])),
                    (int(to_pt[0]), int(to_pt[1])),
                    (0, 215, 255), scale.thick + 1, cv2.LINE_AA, tipLength=0.3)
    if value_label:
        cv2.putText(img, value_label,
                    (int(to_pt[0]) + 12, int(to_pt[1]) - 12),
                    _FONT, scale.font * 1.3,
                    (0, 215, 255), _text_thick(scale), cv2.LINE_AA)


def _annotate_lateral_drift(
    img: np.ndarray, kps_jump: np.ndarray | None, kps_peak: np.ndarray | None,
    scale: _RenderScale, value_label: str | None,
) -> None:
    if kps_jump is None or kps_peak is None:
        return
    hj = _hip_centre(kps_jump)
    hp = _hip_centre(kps_peak)
    if hj is None or hp is None:
        return
    h, w = img.shape[:2]
    cv2.line(img, (int(hj[0]), 0), (int(hj[0]), h), (180, 180, 180), 1, cv2.LINE_AA)
    _draw_movement_arrow(img, hj, hp, scale, value_label)


def _annotate_landing(
    img: np.ndarray, kps_jump: np.ndarray | None, kps_land: np.ndarray | None,
    scale: _RenderScale, value_label: str | None,
) -> None:
    if kps_jump is None or kps_land is None:
        return
    aj, al = _ankle_midpoint(kps_jump), _ankle_midpoint(kps_land)
    if aj is None or al is None:
        return
    _draw_movement_arrow(img, aj, al, scale, value_label)


def _annotate_ball_roi(
    img: np.ndarray, bp: _BallPos | None, scale: _RenderScale,
    label: str | None,
) -> None:
    if bp is None:
        return
    x1, y1, x2, y2 = (int(v) for v in bp.bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255),
                  scale.thick + 1, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (x1, max(20, y1 - 8)),
                    _FONT, scale.font * 1.2,
                    (255, 0, 255), _text_thick(scale), cv2.LINE_AA)


def _annotate_head(
    img: np.ndarray, kps: np.ndarray, scale: _RenderScale,
    label: str | None,
) -> None:
    nose = kps[_NOSE]
    if nose[2] < _POSE_CONF_THR:
        return
    cv2.circle(img, (int(nose[0]), int(nose[1])), scale.kp_radius * 3,
               (0, 255, 255), scale.thick, cv2.LINE_AA)
    if label:
        cv2.putText(img, label,
                    (int(nose[0]) + 14, int(nose[1]) - 14),
                    _FONT, scale.font * 1.2,
                    (0, 255, 255), _text_thick(scale), cv2.LINE_AA)


def _annotate_pocket(
    img: np.ndarray, kps: np.ndarray, bp: _BallPos | None,
    scale: _RenderScale, label: str | None,
) -> None:
    if bp is None:
        return
    hip = _hip_centre(kps)
    cv2.circle(img, (int(bp.cx), int(bp.cy)), scale.kp_radius * 3,
               (255, 200, 0), scale.thick, cv2.LINE_AA)
    if hip is not None:
        cv2.line(img, (int(hip[0]), int(hip[1])), (int(bp.cx), int(bp.cy)),
                 (255, 200, 0), scale.thick, cv2.LINE_AA)
        cv2.circle(img, (int(hip[0]), int(hip[1])), scale.kp_radius + 2,
                   (255, 200, 0), -1, cv2.LINE_AA)
    if label:
        cv2.putText(img, label,
                    (int(bp.cx) + 14, int(bp.cy) - 14),
                    _FONT, scale.font * 1.2,
                    (255, 200, 0), _text_thick(scale), cv2.LINE_AA)


def _annotate_follow_through(
    img: np.ndarray, kps: np.ndarray, shooting_side: str,
    scale: _RenderScale, detected: bool,
) -> None:
    col = (128, 255, 128) if detected else (0, 100, 255)
    _annotate_arm(img, kps, shooting_side, scale,
                  value_label="FT ✓" if detected else "FT ✗", col=col)


# ── Frame extraction pass ───────────────────────────────────────────────────────

_THUMB_MAX_WIDTH = 1280


def _resize_for_thumb(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w <= _THUMB_MAX_WIDTH:
        return img
    new_w = _THUMB_MAX_WIDTH
    new_h = int(round(h * new_w / w))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _nearest_ball(
    ball_by_frame: dict[int, _BallPos],
    target: int,
    max_gap: int = 5,
) -> _BallPos | None:
    bp = ball_by_frame.get(target)
    if bp is not None:
        return bp
    near = sorted(ball_by_frame.keys(), key=lambda f: abs(f - target))
    return ball_by_frame[near[0]] if near and abs(near[0] - target) <= max_gap else None


def _extract_metric_frames(
    input_path: str,
    shots: list[_ShotEvent],
    ball_pos: list[_BallPos],
    global_kps: dict[int, np.ndarray],
    scale: _RenderScale,
    frames_dir: Path,
) -> dict[tuple[int, str], str]:
    """Write annotated JPEGs for every shot/metric pair. Returns
    {(shot_index, metric_name): local_path_str}."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    out: dict[tuple[int, str], str] = {}

    cap = cv2.VideoCapture(input_path)

    def _grab(f: int | None) -> np.ndarray | None:
        if f is None:
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f))
        ok, frame = cap.read()
        return frame if ok else None

    ball_by_frame: dict[int, _BallPos] = {p.frame: p for p in ball_pos}

    for shot in shots:
        pr = shot.pose_result
        if pr is None:
            continue
        side = pr.shooting_side

        for metric_name, mr in shot.metrics.items():
            if mr.status == "missing":
                continue
            target = mr.frame
            if target is None:
                continue
            frame = _grab(target)
            if frame is None:
                continue
            img = frame.copy()

            if metric_name == "release_angle":
                _annotate_release_angle(img, shot, ball_pos, scale)
            elif metric_name == "forearm_angle":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    label = (f"{mr.value:.0f}°"
                             if isinstance(mr.value, (int, float)) else None)
                    _annotate_arm(img, kps, side, scale, label, (255, 0, 255))
            elif metric_name == "elbow_angle":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    label = (f"{mr.value:.0f}°"
                             if isinstance(mr.value, (int, float)) else None)
                    _annotate_arm(img, kps, side, scale, label, (0, 165, 255))
            elif metric_name == "release_height":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    wr = kps[_L_WRIST if side == "left" else _R_WRIST]
                    if wr[2] > _POSE_CONF_THR:
                        h, w = img.shape[:2]
                        cv2.line(img, (0, int(wr[1])), (w, int(wr[1])),
                                 (0, 255, 200), 2, cv2.LINE_AA)
                        cv2.circle(img, (int(wr[0]), int(wr[1])),
                                   scale.kp_radius + 3, (0, 255, 200),
                                   -1, cv2.LINE_AA)
                        if isinstance(mr.value, (int, float)):
                            cv2.putText(img, f"{int(mr.value * 100)}% from top",
                                        (int(wr[0]) + 14, int(wr[1]) - 14),
                                        _FONT,
                                        scale.font * 1.3, (0, 255, 200),
                                        _text_thick(scale), cv2.LINE_AA)
            elif metric_name == "follow_through":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    _annotate_follow_through(img, kps, side, scale,
                                             bool(mr.value))
            elif metric_name == "knee_bend":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    label = (f"{mr.value:.0f}°"
                             if isinstance(mr.value, (int, float)) else None)
                    _annotate_leg(img, kps, side, scale, label)
            elif metric_name == "lateral_drift":
                kps_jump = _safe_kps(global_kps, shot.timing.jump_frame
                                     if shot.timing else None)
                kps_peak = _safe_kps(global_kps, target)
                label = (f"{mr.value:+.2f} sw"
                         if isinstance(mr.value, (int, float)) else None)
                _annotate_lateral_drift(img, kps_jump, kps_peak, scale, label)
            elif metric_name == "landing":
                kps_jump = _safe_kps(global_kps, shot.timing.jump_frame
                                     if shot.timing else None)
                kps_land = _safe_kps(global_kps, target)
                label = (f"{mr.value:+.2f} sw"
                         if isinstance(mr.value, (int, float)) else None)
                _annotate_landing(img, kps_jump, kps_land, scale, label)
            elif metric_name == "ball_spin":
                bp = _nearest_ball(ball_by_frame, target, max_gap=5)
                label = mr.verdict.replace("_", " ") if mr.verdict else None
                _annotate_ball_roi(img, bp, scale, label)
            elif metric_name == "head_stability":
                kps = _safe_kps(global_kps, target)
                if kps is not None:
                    label = (f"σ={mr.value:.2f}"
                             if isinstance(mr.value, (int, float)) else None)
                    _annotate_head(img, kps, scale, label)
            elif metric_name == "pocket":
                kps = _safe_kps(global_kps, target)
                bp  = _nearest_ball(ball_by_frame, target, max_gap=3)
                if kps is not None:
                    _annotate_pocket(img, kps, bp, scale, "Shot pocket")

            thumb = _resize_for_thumb(img)
            path = frames_dir / f"shot_{shot.shot_index}_{metric_name}.jpg"
            if not cv2.imwrite(str(path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85]):
                logger.error("Failed to write metric frame: %s", path)
                continue
            out[(shot.shot_index, metric_name)] = str(path)

    cap.release()
    logger.info("Wrote %d metric breakdown frames to %s", len(out), frames_dir)
    return out
