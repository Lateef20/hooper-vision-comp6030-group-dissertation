"""Rendering helpers for the team-tracking pipeline.

Extracted from pipeline.py. Contains all OpenCV drawing functions, ball
interpolation, and the scored-video rewrite pass. No tracking logic lives here.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from app.services.jobs import open_video_writer

from .scoring import running_score_at
from .scoring_helpers import _is_static_ball
from .types import (
    _BALL_CLS,
    _BASKET_CLS,
    _PLAYER_CLS,
    _SHOOT_CLS,
    ScoreEvent,
    TeamAssignment,
    TeamLabel,
    TrackDetection,
)

logger = logging.getLogger(__name__)

# Ball interpolation: max gap (in frames) to linear-interpolate across when
# ball detections drop out. ~30 frames ≈ 1.0 s at 30 fps.
_BALL_INTERP_MAX_GAP = 30

# Scoreboard possession carry-forward: hold last known possession for this many
# frames before showing "—". ~2 s at 30 fps.
_POSS_HOLD_FRAMES = 60

# How long (seconds) the 2PT / 3PT flash banner stays on screen after a score.
_SCORE_FLASH_SECS = 2.5

# Team colours in BGR
_COLOUR_A:       tuple[int, int, int] = (60, 90, 240)    # red-orange
_COLOUR_B:       tuple[int, int, int] = (240, 160, 60)   # blue
_COLOUR_UNKNOWN: tuple[int, int, int] = (180, 180, 180)  # grey
_COLOUR_BALL:    tuple[int, int, int] = (0, 165, 255)    # orange
_COLOUR_BASKET:  tuple[int, int, int] = (0, 0, 255)      # red
_COLOUR_PS:      tuple[int, int, int] = (255, 100, 0)    # blue-ish


def _team_colour(team: TeamLabel | None) -> tuple[int, int, int]:
    if team == "A": return _COLOUR_A
    if team == "B": return _COLOUR_B
    return _COLOUR_UNKNOWN


def _draw_frame_team_overlay(
    frame: np.ndarray,
    fi: int,
    dets: list[TrackDetection],
    assignments: dict[int, TeamAssignment],
    width: int,
    height: int,
    static_ball_centres: list[tuple[float, float]] | None = None,
    expected_per_team: int = 0,
) -> None:
    """Paint team-coloured bboxes for players and the standard ball/basket boxes.

    Balls whose centre matches a known static off-court position are skipped so
    the overlay only tracks the live ball.

    When expected_per_team > 0, suppresses ghost tracks: if a team has more
    than expected_per_team player detections in this frame, the lowest-priority
    ones are dropped. Priority: seed-assigned > linked orphan (by identity_sim)
    > lowest YOLO confidence.
    """
    thick = max(2, round(min(width, height) / 540))
    font_scale = max(0.5, min(width, height) / 1440)

    if expected_per_team > 0:
        by_team: dict[str, list[TrackDetection]] = {}
        for det in dets:
            if det.cls_id not in (_PLAYER_CLS, _SHOOT_CLS):
                continue
            team = det.team
            if team is None and det.track_id >= 0:
                a = assignments.get(det.track_id)
                if a:
                    team = a.team
            if team:
                by_team.setdefault(team, []).append(det)
        drop: set[int] = set()
        for tdets in by_team.values():
            if len(tdets) > expected_per_team:
                tdets.sort(key=lambda d: (
                    1 if d.track_id in assignments else 0,
                    d.identity_sim or 0.0,
                    d.conf,
                ), reverse=True)
                for det in tdets[expected_per_team:]:
                    drop.add(id(det))
        if drop:
            dets = [d for d in dets if id(d) not in drop]

    for det in dets:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        if det.cls_id in (_PLAYER_CLS, _SHOOT_CLS):
            team = det.team
            if team is None and det.track_id >= 0:
                assign = assignments.get(det.track_id)
                if assign is not None:
                    team = assign.team
            team_colour = _team_colour(team)
            id_str = (
                f"#{det.identity_tid}" if det.identity_tid is not None
                else (f"#{det.track_id}" if det.track_id >= 0 else "")
            )
            label_team = team if team else "?"
            if det.cls_id == _SHOOT_CLS:
                halo_pad = max(4, thick * 2)
                cv2.rectangle(
                    frame,
                    (x1 - halo_pad, y1 - halo_pad),
                    (x2 + halo_pad, y2 + halo_pad),
                    _COLOUR_PS, thick + 2,
                )
                shot_label = f"SHOT T{label_team} {id_str}".strip()
                cv2.putText(
                    frame, shot_label,
                    (x1 - halo_pad, max(15, y1 - halo_pad - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, _COLOUR_PS,
                    max(1, thick), cv2.LINE_AA,
                )
            else:
                label = f"T{label_team} {id_str}".strip()
                if det.is_synthetic:
                    label += " *"
                cv2.rectangle(frame, (x1, y1), (x2, y2), team_colour, thick)
                cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, team_colour,
                            max(1, thick - 1), cv2.LINE_AA)
        elif det.cls_id == _BALL_CLS:
            if det.track_id == -1 and det.conf == 0.0:   # truly interpolated — defer to scoreboard pass
                continue
            if static_ball_centres and _is_static_ball(det.bbox, static_ball_centres):
                continue
            cv2.rectangle(frame, (x1, y1), (x2, y2), _COLOUR_BALL, thick)
        elif det.cls_id == _BASKET_CLS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), _COLOUR_BASKET, thick)


def _interpolate_ball_positions(
    detections_by_frame: dict[int, list[TrackDetection]],
) -> dict[int, tuple[float, float, float, float]]:
    """Linear-interpolate ball bboxes across gaps up to `_BALL_INTERP_MAX_GAP`
    frames. Mutates `detections_by_frame` by adding synthetic TrackDetection
    entries (track_id=-1, conf=0.0) for filled frames. Returns the {frame: bbox}
    of every interpolated frame so the caller can render them differently."""
    ball_by_frame: dict[int, tuple[float, float, float, float]] = {}
    for fi in sorted(detections_by_frame):
        best: TrackDetection | None = None
        for d in detections_by_frame[fi]:
            if d.cls_id != _BALL_CLS:
                continue
            if best is None or d.conf > best.conf:
                best = d
        if best is not None:
            ball_by_frame[fi] = best.bbox

    if len(ball_by_frame) < 2:
        return {}

    interpolated: dict[int, tuple[float, float, float, float]] = {}
    ordered = sorted(ball_by_frame)
    for a, b in zip(ordered, ordered[1:]):
        gap = b - a
        if gap <= 1 or gap > _BALL_INTERP_MAX_GAP:
            continue
        b1 = ball_by_frame[a]
        b2 = ball_by_frame[b]
        for k in range(1, gap):
            t = k / gap
            interp = (
                b1[0] + t * (b2[0] - b1[0]),
                b1[1] + t * (b2[1] - b1[1]),
                b1[2] + t * (b2[2] - b1[2]),
                b1[3] + t * (b2[3] - b1[3]),
            )
            interpolated[a + k] = interp
            detections_by_frame.setdefault(a + k, []).append(
                TrackDetection(
                    frame=a + k,
                    track_id=-1,
                    cls_id=_BALL_CLS,
                    bbox=interp,
                    conf=0.0,
                )
            )
    return interpolated


def _count_gaps(
    interpolated_balls: dict[int, tuple[float, float, float, float]],
) -> int:
    """Count contiguous runs in the interpolated-frame set — i.e. how many
    distinct ball-dropout gaps were filled."""
    if not interpolated_balls:
        return 0
    frames = sorted(interpolated_balls)
    gaps = 1
    for prev, cur in zip(frames, frames[1:]):
        if cur - prev > 1:
            gaps += 1
    return gaps


def _draw_score_flash(
    frame: np.ndarray,
    team: "TeamLabel | None",
    points: int,
    width: int,
    height: int,
    alpha: float = 1.0,
) -> None:
    """Draw a fading '2PT!' or '3PT!' banner after a basket is scored."""
    label = f"{points}PT!"
    colour = _team_colour(team)
    scale = max(0.8, min(width, height) / 720)
    font = cv2.FONT_HERSHEY_DUPLEX
    thickness = max(2, int(3 * scale))
    font_scale = 2.5 * scale

    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    cx = width // 2
    cy = height // 4
    x = cx - text_w // 2
    y = cy + text_h // 2
    pad = int(16 * scale)
    bx1, by1 = x - pad, y - text_h - pad
    bx2, by2 = x + text_w + pad, y + baseline + pad

    # Semi-transparent dark background
    bg_alpha = 0.72 * alpha
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, bg_alpha, frame, 1.0 - bg_alpha, 0, frame)

    # Coloured border + text
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), colour, max(1, int(2 * scale)))
    # Faded text colour
    faded = tuple(int(c * alpha) for c in colour)
    cv2.putText(frame, label, (x, y), font, font_scale, faded, thickness, cv2.LINE_AA)


def _rewrite_with_scoreboard(
    in_path: str,
    events: list[ScoreEvent],
    fps: float,
    width: int,
    height: int,
    interpolated_balls: dict[int, tuple[float, float, float, float]] | None = None,
    possession_by_frame: dict[int, tuple["TeamLabel | None", "int | None"]] | None = None,
    static_ball_centres: list[tuple[float, float]] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_cancel_check: Callable[[], bool] | None = None,
) -> None:
    """Re-encode `in_path` in place, baking in the running scoreboard HUD.

    Also draws interpolated ball bboxes (marked `ball*`). Static off-court balls
    in the interpolated set are filtered via `static_ball_centres`.
    """
    src = cv2.VideoCapture(in_path)
    if not src.isOpened():
        return
    total = int(src.get(cv2.CAP_PROP_FRAME_COUNT))

    tmp_path = in_path + ".scored.mp4"
    try:
        writer = open_video_writer(tmp_path, fps, width, height)
    except RuntimeError:
        src.release()
        return

    thick = max(2, round(min(width, height) / 540))
    font_scale = max(0.5, min(width, height) / 1440)

    poss_team: "TeamLabel | None" = None
    poss_identity: "int | None" = None
    poss_last_update = -_POSS_HOLD_FRAMES - 1

    # Pre-build flash lookup: frame_idx -> (team, points, event_frame)
    # Used to show the 2PT/3PT banner for _SCORE_FLASH_SECS after each basket.
    flash_duration = max(1, int(fps * _SCORE_FLASH_SECS))
    flash_lookup: dict[int, tuple] = {}
    for e in events:
        for flash_fi in range(e.frame, min(e.frame + flash_duration, total)):
            if flash_fi not in flash_lookup:
                flash_lookup[flash_fi] = (e.team, e.points, e.frame)

    fi = 0
    try:
        while True:
            if on_cancel_check and on_cancel_check():
                break
            ok, frame = src.read()
            if not ok:
                break
            a, b = running_score_at(events, fi)

            if possession_by_frame and fi in possession_by_frame:
                poss_team, poss_identity = possession_by_frame[fi]
                poss_last_update = fi
            if fi - poss_last_update > _POSS_HOLD_FRAMES:
                poss_team = None
                poss_identity = None

            if interpolated_balls and fi in interpolated_balls:
                interp_bbox = interpolated_balls[fi]
                if not (static_ball_centres and _is_static_ball(interp_bbox, static_ball_centres)):
                    bx1, by1, bx2, by2 = (int(v) for v in interp_bbox)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), _COLOUR_BALL, thick)
                    cv2.putText(
                        frame, "ball*", (bx1, max(15, by1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, _COLOUR_BALL,
                        max(1, thick - 1), cv2.LINE_AA,
                    )

            # 2PT / 3PT flash banner
            if fi in flash_lookup:
                flash_team, flash_pts, event_frame = flash_lookup[fi]
                elapsed = fi - event_frame
                alpha = max(0.0, 1.0 - elapsed / flash_duration)
                _draw_score_flash(frame, flash_team, flash_pts, width, height, alpha)

            _draw_scoreboard(frame, a, b, width, height, poss_team, poss_identity)
            writer.write(frame)
            fi += 1
            if on_progress:
                on_progress(fi, total)
    finally:
        src.release()
        writer.release()

    try:
        os.replace(str(tmp_path), str(in_path))
    except OSError:
        logger.exception("Failed to swap scored video into place")


def _draw_scoreboard(
    frame: np.ndarray,
    score_a: int,
    score_b: int,
    width: int,
    height: int,
    poss_team: "TeamLabel | None" = None,
    poss_identity: "int | None" = None,
) -> None:
    """Small fixed-position scoreboard in the top-right corner.
    Includes a possession row: '● POSS A #4' in team colour."""
    scale = max(0.6, min(width, height) / 1080)
    panel_w = int(260 * scale)
    panel_h = int(96 * scale)
    x = width - panel_w - int(20 * scale)
    y = int(20 * scale)
    if x < 0 or y < 0 or panel_w <= 0 or panel_h <= 0:
        return

    sub = frame[y:y + panel_h, x:x + panel_w]
    dark = np.full(sub.shape, 12, dtype=np.uint8)
    cv2.addWeighted(sub, 0.25, dark, 0.75, 0, sub)
    frame[y:y + panel_h, x:x + panel_w] = sub
    cv2.rectangle(frame, (x, y), (x + panel_w, y + panel_h), (200, 200, 200), 1)

    label_y = y + int(28 * scale)
    score_y = y + int(58 * scale)
    cv2.putText(frame, "A", (x + int(28 * scale), label_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.6 * scale, _COLOUR_A,
                max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.putText(frame, str(score_a), (x + int(12 * scale), score_y),
                cv2.FONT_HERSHEY_DUPLEX, 1.4 * scale, _COLOUR_A,
                max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.putText(frame, "B", (x + panel_w - int(40 * scale), label_y),
                cv2.FONT_HERSHEY_DUPLEX, 0.6 * scale, _COLOUR_B,
                max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.putText(frame, str(score_b),
                (x + panel_w - int(60 * scale), score_y),
                cv2.FONT_HERSHEY_DUPLEX, 1.4 * scale, _COLOUR_B,
                max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.putText(frame, "-",
                (x + panel_w // 2 - int(6 * scale), score_y),
                cv2.FONT_HERSHEY_DUPLEX, 1.4 * scale, (220, 220, 220),
                max(1, int(2 * scale)), cv2.LINE_AA)

    poss_y = y + int(86 * scale)
    dot_x  = x + int(10 * scale)
    dot_y  = y + int(79 * scale)
    dot_r  = max(4, int(5 * scale))
    poss_colour = _team_colour(poss_team)
    cv2.circle(frame, (dot_x, dot_y), dot_r, poss_colour, -1, cv2.LINE_AA)
    if poss_team is not None:
        id_str = f" #{poss_identity}" if poss_identity is not None else ""
        poss_label = f"POSS {poss_team}{id_str}"
    else:
        poss_label = "POSS  —"
        poss_colour = (160, 160, 160)
    cv2.putText(frame, poss_label,
                (dot_x + dot_r + int(6 * scale), poss_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale, poss_colour,
                max(1, int(1 * scale)), cv2.LINE_AA)
