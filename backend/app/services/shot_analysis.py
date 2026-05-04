"""Shot analysis service.

Two-pass pipeline:
  Pass 1 — detect ball and hoop positions in every frame (no frames stored).
  Pass 2 — re-open the video and write annotated frames with the arc overlay.

Stats returned:
  release_angle_deg  — angle from horizontal at the moment of release
  arc_rating         — "too_flat" | "good" | "too_steep" | "unknown"
  apex_frame         — frame index where the ball reached its highest point
  shot_outcome       — "make" | "miss" | "unknown"
  frames_analysed    — total frames read
  ball_detections    — number of frames the ball was detected
  hoop_detected      — whether the hoop was ever found
  feedback           — list of coaching strings shown in the UI
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TypedDict

import cv2
import numpy as np

from app.services.inference import get_model

logger = logging.getLogger(__name__)

_BALL_CLS  = 0
_HOOP_CLS  = 1
_MIN_CONF  = 0.35        # minimum detection confidence to accept a ball position
_MIN_DETS  = 6           # minimum ball detections needed to fit a parabola
_FLAT_DEG  = 38          # below this → too flat
_STEEP_DEG = 60          # above this → too steep

_COL_ARC   = (0, 165, 255)   # BGR orange — fitted parabola line
_COL_BALL  = (0, 255, 128)   # BGR green  — detected ball dots
_COL_HOOP  = (0, 255, 255)   # BGR yellow — hoop box
_COL_TEXT  = (255, 255, 255) # BGR white  — overlay text


@dataclass
class _BallPos:
    frame: int
    cx: float   # centre x (pixels)
    cy: float   # centre y (pixels)
    conf: float


class ShotStats(TypedDict):
    release_angle_deg: float | None
    arc_rating: str
    apex_frame: int | None
    shot_outcome: str
    frames_analysed: int
    ball_detections: int
    hoop_detected: bool
    feedback: list[str]


# ── Public entry point ────────────────────────────────────────────────────────

def analyse_shot(input_path: str, output_path: str) -> ShotStats:
    """Run the full pipeline, write annotated MP4, and return stats."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    model        = get_model()
    ball_pos:    list[_BallPos]  = []
    hoop_bbox:   list[float] | None = None
    frames_read  = 0

    # ── Pass 1: detect ball + hoop ────────────────────────────────────────
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.predict(frame, verbose=False, classes=[_BALL_CLS, _HOOP_CLS])
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if cls_id == _BALL_CLS and conf >= _MIN_CONF:
                    ball_pos.append(_BallPos(
                        frame=frames_read,
                        cx=(x1 + x2) / 2,
                        cy=(y1 + y2) / 2,
                        conf=conf,
                    ))
                elif cls_id == _HOOP_CLS and hoop_bbox is None:
                    hoop_bbox = [x1, y1, x2, y2]
        frames_read += 1
    cap.release()

    logger.info(
        "Shot scan: %d frames, %d ball detections, hoop=%s",
        frames_read, len(ball_pos), hoop_bbox is not None,
    )

    # ── Compute stats ─────────────────────────────────────────────────────
    stats = _compute_stats(ball_pos, hoop_bbox, frames_read)

    # ── Fit arc for overlay ───────────────────────────────────────────────
    arc_poly: np.poly1d | None = None
    x_arc:    np.ndarray | None = None

    if len(ball_pos) >= _MIN_DETS:
        xs = np.array([p.cx for p in ball_pos])
        ys = np.array([p.cy for p in ball_pos])
        try:
            coeffs   = np.polyfit(xs, ys, 2)
            arc_poly = np.poly1d(coeffs)
            x_arc    = np.linspace(xs.min(), xs.max(), 300)
        except Exception:
            pass

    # ── Pass 2: write annotated video ─────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(output_path, cv2.CAP_MSMF, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("Failed to initialise video writer.")

    cap2 = cv2.VideoCapture(input_path)
    fi   = 0
    try:
        while True:
            ok, frame = cap2.read()
            if not ok:
                break
            writer.write(_annotate_frame(frame, fi, ball_pos, hoop_bbox, arc_poly, x_arc, stats, width, height))
            fi += 1
    finally:
        cap2.release()
        writer.release()

    return stats


# ── Stats computation ─────────────────────────────────────────────────────────

def _compute_stats(
    positions: list[_BallPos],
    hoop_bbox: list[float] | None,
    frames_analysed: int,
) -> ShotStats:
    feedback: list[str] = []

    if len(positions) < _MIN_DETS:
        feedback.append(
            f"Only {len(positions)} ball detection(s) — not enough to analyse the arc. "
            "Make sure the ball is clearly visible throughout the shot."
        )
        return ShotStats(
            release_angle_deg=None, arc_rating="unknown", apex_frame=None,
            shot_outcome="unknown", frames_analysed=frames_analysed,
            ball_detections=len(positions), hoop_detected=hoop_bbox is not None,
            feedback=feedback,
        )

    xs = np.array([p.cx for p in positions])
    ys = np.array([p.cy for p in positions])

    try:
        a, b, c = np.polyfit(xs, ys, 2)
    except Exception:
        feedback.append("Could not fit a trajectory to the detected ball positions.")
        return ShotStats(
            release_angle_deg=None, arc_rating="unknown", apex_frame=None,
            shot_outcome="unknown", frames_analysed=frames_analysed,
            ball_detections=len(positions), hoop_detected=hoop_bbox is not None,
            feedback=feedback,
        )

    poly = np.poly1d([a, b, c])

    # In image coords (y increases downward) a proper shot arc opens upward (a > 0).
    if a <= 0:
        feedback.append(
            "Trajectory doesn't look like a shot arc — the ball may have been "
            "dribbled or passed rather than shot."
        )
        return ShotStats(
            release_angle_deg=None, arc_rating="unknown", apex_frame=None,
            shot_outcome="unknown", frames_analysed=frames_analysed,
            ball_detections=len(positions), hoop_detected=hoop_bbox is not None,
            feedback=feedback,
        )

    # Release angle: slope at whichever end has the ball going most steeply upward
    slope_left  = 2 * a * xs.min() + b
    slope_right = 2 * a * xs.max() + b
    slope_at_release = slope_left if slope_left < slope_right else slope_right
    release_angle = float(np.degrees(np.arctan(abs(slope_at_release))))

    # Apex frame: detection closest to the parabola vertex x-coordinate
    x_apex   = -b / (2 * a)
    apex_idx = int(np.argmin([abs(p.cx - x_apex) for p in positions]))
    apex_frame = positions[apex_idx].frame

    # Arc rating and primary feedback
    if release_angle < _FLAT_DEG:
        arc_rating = "too_flat"
        feedback.append(
            f"Arc is too flat at {release_angle:.0f}° — "
            "try releasing the ball at a steeper angle (aim for 45–55°). "
            "A higher arc gives the ball a larger window to enter the hoop."
        )
    elif release_angle > _STEEP_DEG:
        arc_rating = "too_steep"
        feedback.append(
            f"Arc is too steep at {release_angle:.0f}° — "
            "ease back your release angle a little. "
            "An overly steep arc is harder to control consistently."
        )
    else:
        arc_rating = "good"
        feedback.append(
            f"Great arc at {release_angle:.0f}° — right in the ideal 45–55° range. "
            "This angle gives the ball the best chance of entering the hoop cleanly."
        )

    # Shot outcome: project the parabola to the hoop's x position
    shot_outcome = "unknown"
    if hoop_bbox is not None:
        hx1, hy1, hx2, hy2 = hoop_bbox
        hoop_cx  = (hx1 + hx2) / 2
        hoop_cy  = (hy1 + hy2) / 2
        hoop_h   = hy2 - hy1
        if xs.min() <= hoop_cx <= xs.max():
            y_pred = float(poly(hoop_cx))
            if abs(y_pred - hoop_cy) <= hoop_h * 0.8:
                shot_outcome = "make"
                feedback.append("Shot outcome: MAKE — trajectory passes through the hoop.")
            else:
                shot_outcome = "miss"
                off = "above" if y_pred < hoop_cy else "below"
                feedback.append(f"Shot outcome: MISS — ball passed {off} the hoop.")
        else:
            feedback.append("Hoop is outside the tracked arc range — outcome could not be determined.")
    else:
        feedback.append("Hoop not detected in this clip — could not determine shot outcome.")

    # Ball count note
    feedback.append(f"Ball tracked across {len(positions)} frame(s) of {frames_analysed} total.")

    return ShotStats(
        release_angle_deg=round(release_angle, 1),
        arc_rating=arc_rating,
        apex_frame=apex_frame,
        shot_outcome=shot_outcome,
        frames_analysed=frames_analysed,
        ball_detections=len(positions),
        hoop_detected=hoop_bbox is not None,
        feedback=feedback,
    )


# ── Per-frame annotation ──────────────────────────────────────────────────────

def _annotate_frame(
    frame: np.ndarray,
    fi: int,
    ball_pos: list[_BallPos],
    hoop_bbox: list[float] | None,
    arc_poly: np.poly1d | None,
    x_arc: np.ndarray | None,
    stats: ShotStats,
    width: int,
    height: int,
) -> np.ndarray:
    out = frame.copy()

    # Fitted arc curve
    if arc_poly is not None and x_arc is not None:
        pts = np.column_stack([x_arc, arc_poly(x_arc)]).astype(np.int32)
        mask = (pts[:, 0] >= 0) & (pts[:, 0] < width) & \
               (pts[:, 1] >= 0) & (pts[:, 1] < height)
        pts = pts[mask]
        if len(pts) > 1:
            cv2.polylines(out, [pts], False, _COL_ARC, 2, cv2.LINE_AA)

    # Ball position dots — all detections up to the current frame
    for p in ball_pos:
        if p.frame <= fi:
            radius = max(5, int(9 * p.conf))
            cv2.circle(out, (int(p.cx), int(p.cy)), radius, _COL_BALL, -1, cv2.LINE_AA)
            # Highlight the apex frame
            if p.frame == stats.get("apex_frame"):
                cv2.circle(out, (int(p.cx), int(p.cy)), radius + 4, _COL_ARC, 2, cv2.LINE_AA)
                cv2.putText(out, "APEX", (int(p.cx) + 8, int(p.cy) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, _COL_ARC, 1, cv2.LINE_AA)

    # Hoop box
    if hoop_bbox is not None:
        hx1, hy1, hx2, hy2 = (int(v) for v in hoop_bbox)
        cv2.rectangle(out, (hx1, hy1), (hx2, hy2), _COL_HOOP, 2)
        cv2.putText(out, "HOOP", (hx1, hy1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _COL_HOOP, 1, cv2.LINE_AA)

    # Stats overlay (top-left corner)
    _draw_overlay(out, stats)

    return out


def _draw_overlay(frame: np.ndarray, stats: ShotStats) -> None:
    rating_label = {
        "good": "GOOD ARC", "too_flat": "TOO FLAT",
        "too_steep": "TOO STEEP", "unknown": "UNKNOWN",
    }
    lines = []
    if stats["release_angle_deg"] is not None:
        lines.append(f"Arc: {stats['release_angle_deg']:.0f} deg")
    lines.append(f"Rating: {rating_label.get(stats['arc_rating'], '?')}")
    lines.append(f"Outcome: {stats['shot_outcome'].upper()}")

    y = 24
    for line in lines:
        (tw, th), bl = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (8, y - th - 4), (14 + tw, y + bl), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, _COL_TEXT, 1, cv2.LINE_AA)
        y += th + 12
