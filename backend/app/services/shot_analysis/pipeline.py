"""Main shot-analysis pipeline.

Three passes:
  Pass 1     — model.track every frame; cooldown logic finds shots + makes.
  Pose pass  — yolov8l-pose every frame; one shooter selected per frame.
  Pass 2     — re-walk the video and paint the annotated MP4.

In between, per-shot computations populate `_ShotEvent.metrics` and
`_extract_metric_frames` writes per-metric JPEG breakdowns.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from .metrics import (
    _arc_rating,
    _compute_release_angle_ball,
    _cross_shot_pocket_consistency,
    _detect_follow_through,
    _metric_ball_spin,
    _metric_forearm_release_angle,
    _metric_head_stability,
    _metric_knee_bend,
    _metric_landing_displacement,
    _metric_lateral_drift,
    _metric_pocket,
    _select_best_basket,
)
from .pose import (
    _compute_pose_result,
    _run_full_pose_pass,
)
from .timing import _detect_shot_timing
from .render import (
    _BBOX_COLS,
    _BBOX_LABELS,
    _RenderScale,
    _draw_arc_peak,
    _draw_feedback_panel,
    _draw_hud,
    _draw_make_animation,
    _draw_pose,
    _draw_timing_hud,
    _extract_metric_frames,
)
from .ball_tracker import BallKalmanFilter
from .types import (
    AnalysisCancelled,
    AnalysisResult,
    MetricResult,
    ShootingSummary,
    ShotStats,
    _BallPos,
    _BasketCandidate,
    _ShotEvent,
    _BALL_CLS, _BIB_CLS, _BASKET_CLS, _SHOOT_CLS,
)
from app.core.detection_thresholds import CONF as _CONF, MIN_DRAW_CONF as _MIN_DRAW_CONF
from app.services.inference import get_model
from app.services.jobs import faststart_video, open_video_writer

logger = logging.getLogger(__name__)

# Cooldowns
_SHOT_COOLDOWN_SECS   = 1.5
_BASKET_COOLDOWN_SECS = 2.0
_ANIM_SECS            = 2.0
_MAKE_PAIR_WINDOW     = 150

# Rendering / detection constants
_SHOT_WINDOW_FRAMES  = 180    # fallback render/search window when timing data is absent
_FALLBACK_SHOT_SECS  = 0.30   # how far before ball apex to place a fallback shot
_FALLBACK_CUTOFF_PCT = 0.80   # ignore last 20% of clip (post-rebound noise)
_BASKET_PAD_X_RATIO  = 0.75   # horizontal bbox padding for proximity make detection
_BASKET_PAD_Y_RATIO  = 1.00   # vertical bbox padding


def _shot_to_stats(
    shot: _ShotEvent, frames_analysed: int, hoop_detected: bool,
    nearby_ball: int, fps: float,
) -> ShotStats:
    tm = shot.timing
    timing_dict: dict[str, dict] = {}
    if tm is not None:
        timing_dict = {
            "setup_duration_ms": {
                "value":  tm.setup_duration_ms(),
                "status": tm.derived_status(tm.setup_status, tm.jump_status),
                "frame":  tm.setup_frame,
            },
            "time_airborne_ms": {
                "value":  tm.time_airborne_ms(),
                "status": tm.derived_status(tm.jump_status, tm.land_status),
                "frame":  tm.jump_frame,
            },
            "jump_to_release_ms": {
                "value":  tm.jump_to_release_ms(),
                "status": tm.derived_status(tm.jump_status, tm.release_status),
                "frame":  tm.release_frame,
            },
            "release_frame": {
                "value":  tm.release_frame,
                "status": tm.release_status,
                "frame":  tm.release_frame,
            },
        }

    metrics_dict = {name: mr.to_dict() for name, mr in shot.metrics.items()}

    feedback: list[str] = ["MAKE — basket detected." if shot.outcome == "make"
                           else "MISS — no basket detected in window."]
    for name in ("release_angle", "forearm_angle", "elbow_angle",
                 "release_height", "knee_bend", "follow_through", "head_stability",
                 "lateral_drift", "landing", "ball_spin", "pocket"):
        m = shot.metrics.get(name)
        if m and m.detail:
            feedback.append(m.detail)

    return ShotStats(
        shot_index=shot.shot_index,
        frame_start=shot.frame,
        frame_end=shot.make_frame if shot.outcome == "make" else shot.frame + _SHOT_WINDOW_FRAMES,
        fps=fps,
        shot_outcome=shot.outcome,
        outcome_signal="bib" if shot.outcome == "make" else "miss",
        detection_method="player_shooting",
        frames_analysed=frames_analysed,
        ball_detections=nearby_ball,
        hoop_detected=hoop_detected,
        feedback=feedback,
        timing=timing_dict,
        metrics=metrics_dict,
    )


def _compute_summary(shots_stats: list[ShotStats],
                     pocket_consistency: dict | None) -> ShootingSummary:
    total  = len(shots_stats)
    makes  = sum(1 for s in shots_stats if s["shot_outcome"] == "make")
    misses = sum(1 for s in shots_stats if s["shot_outcome"] == "miss")

    angles = []
    for s in shots_stats:
        m = s["metrics"].get("release_angle")
        if m and m["value"] is not None:
            angles.append(m["value"])
    avg_angle = round(sum(angles) / len(angles), 1) if angles else None

    return ShootingSummary(
        total_shots=total,
        makes=makes,
        misses=misses,
        make_pct=round(makes / total * 100, 1) if total > 0 else None,
        avg_release_angle=avg_angle,
        pocket_consistency=pocket_consistency,
    )


def _interpolate_ball_pos(
    ball_pos: list[_BallPos], max_gap: int = 30,
) -> list[_BallPos]:
    """Fill temporal gaps in ball detections with linearly interpolated positions.

    Gaps up to `max_gap` frames are filled.  Interpolated entries carry a
    lower confidence (×0.7) so downstream code can distinguish them from real
    detections if needed.
    """
    if len(ball_pos) < 2:
        return ball_pos
    by_frame = {p.frame: p for p in ball_pos}
    sorted_frames = sorted(by_frame)
    extras: list[_BallPos] = []
    for i in range(len(sorted_frames) - 1):
        f1, f2 = sorted_frames[i], sorted_frames[i + 1]
        gap = f2 - f1 - 1
        if 0 < gap <= max_gap:
            p1, p2 = by_frame[f1], by_frame[f2]
            for g in range(1, gap + 1):
                t = g / (gap + 1)
                extras.append(_BallPos(
                    frame=f1 + g,
                    cx=p1.cx  + t * (p2.cx  - p1.cx),
                    cy=p1.cy  + t * (p2.cy  - p1.cy),
                    conf=min(p1.conf, p2.conf) * 0.7,
                    w=p1.w   + t * (p2.w   - p1.w),
                    h=p1.h   + t * (p2.h   - p1.h),
                    bbox=(
                        p1.bbox[0] + t * (p2.bbox[0] - p1.bbox[0]),
                        p1.bbox[1] + t * (p2.bbox[1] - p1.bbox[1]),
                        p1.bbox[2] + t * (p2.bbox[2] - p1.bbox[2]),
                        p1.bbox[3] + t * (p2.bbox[3] - p1.bbox[3]),
                    ),
                ))
    return sorted(ball_pos + extras, key=lambda p: p.frame)


def _run_pass1(
    model, fps: float, total: int, shot_cd: int, basket_cd: int,
    input_path: str, on_progress, on_cancel_check,
) -> tuple[list[_ShotEvent], list[_BasketCandidate], list[_BallPos], dict[int, list], int]:
    """Frame-by-frame YOLO tracking pass. Returns (shots, baskets, balls, detections, frames_read)."""
    cap = cv2.VideoCapture(input_path)
    shots:             list[_ShotEvent]       = []
    basket_candidates: list[_BasketCandidate] = []
    ball_pos:          list[_BallPos]         = []
    frame_detections:  dict[int, list]        = {}
    last_shot_frame   = -shot_cd
    last_basket_frame = -basket_cd
    last_basket_pos: tuple | None = None
    frames_read = 0

    while True:
        if on_cancel_check and on_cancel_check():
            cap.release()
            raise AnalysisCancelled()
        ok, frame = cap.read()
        if not ok:
            break
        fi = frames_read

        results = model.track(frame, persist=True, verbose=False,
                              tracker=str(Path(__file__).parent.parent.parent.parent
                                          / "cfg" / "botsort_basketball.yaml"))
        dets: list = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id          = int(box.cls[0])
                conf            = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy          = int((x1 + x2) / 2), int((y1 + y2) / 2)

                if cls_id == _BASKET_CLS and conf >= _CONF[3]:
                    basket_candidates.append(_BasketCandidate([x1, y1, x2, y2], conf, fi))
                    last_basket_pos = (cx, cy)

                if cls_id == _BALL_CLS and conf >= _CONF[0]:
                    ball_pos.append(_BallPos(
                        fi, float(cx), float(cy), conf,
                        float(x2 - x1), float(y2 - y1),
                        (float(x1), float(y1), float(x2), float(y2)),
                    ))

                if cls_id == _SHOOT_CLS and conf >= _CONF[4]:
                    if fi - last_shot_frame >= shot_cd:
                        shot = _ShotEvent(shot_index=len(shots) + 1, frame=fi)
                        shots.append(shot)
                        last_shot_frame = fi

                if cls_id == _BIB_CLS and conf >= _CONF[1]:
                    if fi - last_basket_frame >= basket_cd:
                        last_basket_frame = fi
                        target_pos = last_basket_pos or (cx, cy)
                        if not shots or fi - shots[-1].frame > shot_cd * 2:
                            auto = _ShotEvent(
                                shot_index=len(shots) + 1,
                                frame=max(0, fi - int(fps * 0.5)),
                            )
                            shots.append(auto)
                            last_shot_frame = auto.frame
                        for shot in reversed(shots):
                            if shot.outcome == "miss" and fi - shot.frame <= _MAKE_PAIR_WINDOW:
                                shot.outcome    = "make"
                                shot.make_frame = fi
                                shot.basket_pos = target_pos
                                break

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
    return shots, basket_candidates, ball_pos, frame_detections, frames_read


def _apply_fallback_shots(
    shots: list[_ShotEvent], ball_pos: list[_BallPos], fps: float, frames_read: int,
) -> None:
    """If Pass 1 found no shots, derive one from the ball trajectory or clip midpoint."""
    if shots:
        return
    cutoff = int(frames_read * _FALLBACK_CUTOFF_PCT)
    candidates = [p for p in ball_pos if p.frame <= cutoff]
    if candidates:
        # The shot apex is the frame where the ball is highest in the image
        # (minimum cy). Release is ~0.3 s before the apex.
        apex_ball = min(candidates, key=lambda p: p.cy)
        release_est = max(0, apex_ball.frame - int(fps * _FALLBACK_SHOT_SECS))
        shots.append(_ShotEvent(shot_index=1, frame=release_est))
        logger.warning(
            "PS class did not fire — ball-trajectory fallback: "
            "apex at frame %d (cy=%.0f), shot registered at frame %d.",
            apex_ball.frame, apex_ball.cy, release_est,
        )
    else:
        # No ball detections either. Last resort: assume shot happens at
        # 30 %% through the clip. Shot-feedback clips are always shot clips;
        # something is better than a completely empty result.
        fallback_frame = max(0, int(frames_read * 0.30))
        shots.append(_ShotEvent(shot_index=1, frame=fallback_frame))
        logger.warning(
            "No PS or ball detections — synthetic shot at frame %d "
            "(30 %% of %d). Results will be low quality.",
            fallback_frame, frames_read,
        )


def _apply_proximity_makes(
    shots: list[_ShotEvent], basket_bbox: list[float] | None,
    ball_pos: list[_BallPos], basket_cd: int,
) -> None:
    """Geometric make detection: mark a shot as 'make' when the ball crosses the basket bbox.

    BIB class fires reliably on NBA footage but not always on amateur clips.
    Ball and basket classes are both near-perfect (mAP50 0.85–0.99) so the
    geometric fallback is reliable when BIB doesn't fire.
    """
    if basket_bbox is None or not shots:
        return
    bx1, by1, bx2, by2 = basket_bbox
    bw, bh = bx2 - bx1, by2 - by1
    pad_x = bw * _BASKET_PAD_X_RATIO
    pad_y = bh * _BASKET_PAD_Y_RATIO
    ball_by_frame = {p.frame: p for p in ball_pos}
    last_make_frame = -basket_cd
    for shot in shots:
        if shot.outcome == "make":
            last_make_frame = shot.make_frame or shot.frame
            continue
        for fi in range(shot.frame, shot.frame + _MAKE_PAIR_WINDOW):
            if fi - last_make_frame < basket_cd:
                continue
            bp = ball_by_frame.get(fi)
            if bp is None:
                continue
            if (bx1 - pad_x <= bp.cx <= bx2 + pad_x and
                    by1 - pad_y <= bp.cy <= by2 + pad_y):
                shot.outcome = "make"
                shot.make_frame = fi
                shot.basket_pos = ((bx1 + bx2) / 2, (by1 + by2) / 2)
                last_make_frame = fi
                logger.info(
                    "Make via ball-basket proximity at frame %d "
                    "(ball cx=%.0f cy=%.0f | basket [%.0f,%.0f,%.0f,%.0f])",
                    fi, bp.cx, bp.cy, bx1, by1, bx2, by2,
                )
                break


def _compute_shot_metrics(
    shots: list[_ShotEvent], global_kps: dict[int, np.ndarray],
    ball_pos: list[_BallPos], fps: float, width: int, height: int,
    frames_read: int, input_path: str,
) -> list[tuple[float, float]]:
    """Compute pose, timing, and all per-shot metrics. Mutates shots in place.

    Returns pocket_offsets for cross-shot consistency calculation.
    All attributes are derived in a single pass per shot (pose → timing → apex → metrics).
    """
    pocket_offsets: list[tuple[float, float]] = []
    for shot in shots:
        # ── ball at release ──────────────────────────────────────────────────
        ball_near = [p for p in ball_pos if abs(p.frame - shot.frame) <= int(fps)]
        shot.ball_at_release = (
            min(ball_near, key=lambda p: abs(p.frame - shot.frame)) if ball_near else None
        )

        # ── pose result ──────────────────────────────────────────────────────
        try:
            shot.pose_result = _compute_pose_result(
                global_kps, shot.frame, shot.ball_at_release, height, frames_read,
            )
        except Exception:
            logger.exception("Pose result failed for shot %d", shot.shot_index)

        # ── timing (needs shooting_side from pose) ───────────────────────────
        # Arc fit needs the true release frame so ball positions from the loading
        # phase don't pollute the fit (was causing the inverted "∪" arc bug).
        side = shot.pose_result.shooting_side if shot.pose_result else "right"
        try:
            shot.timing = _detect_shot_timing(
                global_kps, shot.frame, fps, height, ball_pos, side,
            )
        except Exception:
            logger.exception("Timing failed for shot %d", shot.shot_index)

        # ── apex (needs timing) ──────────────────────────────────────────────
        tm = shot.timing
        release_f = tm.release_frame if tm else shot.frame
        arc_end = shot.make_frame if shot.make_frame is not None else release_f + int(fps * 2.5)
        in_window = [p for p in ball_pos if release_f <= p.frame <= arc_end]
        if len(in_window) >= 2:
            shot.apex_xy = tuple(map(int, (
                min(in_window, key=lambda p: p.cy).cx,
                min(in_window, key=lambda p: p.cy).cy,
            )))
        else:
            shot.apex_xy = None

        # ── per-shot metrics ─────────────────────────────────────────────────
        pr = shot.pose_result

        rel_ang = _compute_release_angle_ball(ball_pos, shot.frame, width)
        rating  = _arc_rating(rel_ang)
        shot.metrics["release_angle"] = MetricResult(
            value=rel_ang,
            status="measured" if rel_ang is not None else "insufficient_data",
            frame=release_f,
            verdict=rating,
            detail=({
                "good":      f"Ball-trajectory release {rel_ang}° — in the 45–55° band.",
                "too_flat":  f"Ball-trajectory release {rel_ang}° — too flat.",
                "too_steep": f"Ball-trajectory release {rel_ang}° — too steep.",
                "unknown":   "Not enough ball detections to fit a trajectory.",
            }.get(rating)),
        )

        if pr and pr.elbow_angle_deg is not None:
            ea = pr.elbow_angle_deg
            if ea < 70:
                ev, ed = "too_bent", f"Elbow only {ea:.0f}° at release — aim for ~90°."
            elif ea > 120:
                ev, ed = "too_straight", f"Elbow {ea:.0f}° — straighten less."
            else:
                ev, ed = "good", f"Elbow {ea:.0f}° — solid release angle."
            shot.metrics["elbow_angle"] = MetricResult(
                value=ea, status="measured", frame=release_f, verdict=ev, detail=ed,
            )
        else:
            shot.metrics["elbow_angle"] = MetricResult(
                value=None, status="insufficient_data", frame=release_f,
                verdict="unknown", detail="Shoulder/elbow/wrist not all visible at release.",
            )

        if pr and pr.release_height_pct is not None:
            rh = pr.release_height_pct
            if rh > 0.6:
                rhv, rhd = "low",  f"Release at {int(rh*100)}% from top — try a higher release point."
            elif rh > 0.45:
                rhv, rhd = "ok",   f"Release at {int(rh*100)}% from top."
            else:
                rhv, rhd = "high", f"Release at {int(rh*100)}% from top — nice and high."
            shot.metrics["release_height"] = MetricResult(
                value=rh, status="measured", frame=release_f, verdict=rhv, detail=rhd,
            )
        else:
            shot.metrics["release_height"] = MetricResult(
                value=None, status="insufficient_data", frame=release_f, verdict="unknown",
            )

        shot.metrics["forearm_angle"]   = _metric_forearm_release_angle(global_kps, release_f, side)
        shot.metrics["follow_through"]  = _detect_follow_through(
            global_kps, tm.jump_frame if tm else None, release_f, side, fps)
        shot.metrics["knee_bend"]       = _metric_knee_bend(
            global_kps, tm.setup_frame if tm else None, tm.jump_frame if tm else None, side)
        shot.metrics["lateral_drift"]   = _metric_lateral_drift(
            global_kps, tm.jump_frame if tm else None, tm.land_frame if tm else None, release_f)
        shot.metrics["landing"]         = _metric_landing_displacement(
            global_kps, tm.jump_frame if tm else None, tm.land_frame if tm else None)
        shot.metrics["ball_spin"]       = _metric_ball_spin(input_path, ball_pos, release_f)
        shot.metrics["head_stability"]  = _metric_head_stability(
            global_kps, tm.setup_frame if tm else None, release_f, fps)

        pocket_metric, pocket_offset = _metric_pocket(
            global_kps, ball_pos,
            tm.setup_frame if tm else None,
            tm.jump_frame if tm else None,
        )
        shot.metrics["pocket"] = pocket_metric
        shot.pocket_offset = pocket_offset
        if pocket_offset is not None:
            pocket_offsets.append(pocket_offset)

    return pocket_offsets


def _run_pass2_render(
    input_path: str, output_path: str,
    shots: list[_ShotEvent], ball_pos: list[_BallPos],
    frame_detections: dict[int, list], fps: float,
    width: int, height: int, frames_read: int,
    scale: _RenderScale, anim_dur: int,
    on_progress, on_cancel_check,
) -> None:
    """Write the annotated MP4 output (Pass 2)."""
    writer = open_video_writer(output_path, fps, width, height)
    cap2 = cv2.VideoCapture(input_path)
    fi   = 0
    try:
        while True:
            if on_cancel_check and on_cancel_check():
                raise AnalysisCancelled()
            ok, frame = cap2.read()
            if not ok:
                break
            out = frame.copy()

            running_shots = sum(1 for s in shots if s.frame <= fi)
            running_makes = sum(
                1 for s in shots
                if s.outcome == "make" and s.make_frame is not None and s.make_frame <= fi
            )

            for shot in shots:
                if shot.timing and shot.timing.land_frame is not None:
                    window_end = shot.timing.land_frame + int(fps * 1.5)
                else:
                    window_end = (shot.make_frame + int(fps * 1.5)
                                  if shot.make_frame else shot.frame + _SHOT_WINDOW_FRAMES)
                if fi < shot.frame or fi > window_end:
                    continue
                color     = (0, 200, 80) if shot.outcome == "make" else (0, 100, 255)
                arc_end_f = shot.make_frame if shot.make_frame else shot.frame + _SHOT_WINDOW_FRAMES

                trail_start = shot.timing.release_frame if shot.timing else shot.frame
                trail = [
                    (int(p.cx), int(p.cy))
                    for p in ball_pos
                    if trail_start <= p.frame <= min(fi, arc_end_f)
                ]
                if len(trail) >= 2:
                    for j in range(1, len(trail)):
                        cv2.line(out, trail[j - 1], trail[j], color, scale.thick, cv2.LINE_AA)
                for cx, cy in trail:
                    cv2.circle(out, (cx, cy), max(4, scale.kp_radius), color, -1, cv2.LINE_AA)

                if shot.apex_xy:
                    _draw_arc_peak(out, shot.apex_xy, fi, fps, scale)

            for cls_id, x1, y1, x2, y2, conf in frame_detections.get(fi, []):
                colour = _BBOX_COLS[cls_id]
                label  = _BBOX_LABELS[cls_id]
                cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), colour, scale.thick)
                cv2.putText(out, f"{label} {conf:.2f}", (int(x1), int(y1) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, scale.font, colour, scale.thick, cv2.LINE_AA)

            for shot in shots:
                if (shot.outcome == "make" and shot.make_frame is not None
                        and shot.basket_pos is not None and anim_dur > 0):
                    progress = (fi - shot.make_frame) / anim_dur
                    if 0 <= progress <= 1:
                        _draw_make_animation(out, shot.basket_pos, progress, scale)

            for shot in shots:
                pr = shot.pose_result
                if pr is not None and fi in pr.frame_keypoints:
                    show_elbow = pr.elbow_angle_deg if fi == pr.release_frame_idx else None
                    _draw_pose(out, pr.frame_keypoints[fi], pr.shooting_side, show_elbow, scale)
                _draw_timing_hud(out, shot, fi, scale)
                _draw_feedback_panel(out, shot, fi, width, height, scale)

            _draw_hud(out, running_shots, running_makes, width, height, scale)
            writer.write(out)
            fi += 1
            if on_progress: on_progress(fi, frames_read)
    finally:
        cap2.release()
        writer.release()


def analyse_shot(
    input_path: str,
    output_path: str,
    frames_dir: str | Path | None = None,
    on_progress=None,
    on_phase=None,
    on_cancel_check=None,
) -> tuple[AnalysisResult, dict[tuple[int, str], str]]:
    """Run the full shot analysis pipeline and write an annotated MP4.

    Returns `(analysis_result, metric_frame_paths)` where
    `metric_frame_paths` maps `(shot_index, metric_name)` → local JPEG path.
    The router uploads these to R2 (if configured) and serves them via
    `/shot/frame`.

    Raises `AnalysisCancelled` when `on_cancel_check()` returns True. The
    router catches this and marks the job as cancelled rather than failed.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale  = _RenderScale.from_dims(width, height)
    cap.release()
    logger.info("Shot analysis: %dx%d @ %.1f fps ~%d frames | scale.ref=%.2f | %s",
                width, height, fps, total, scale.ref, input_path)

    shot_cd   = int(fps * _SHOT_COOLDOWN_SECS)
    basket_cd = int(fps * _BASKET_COOLDOWN_SECS)
    anim_dur  = int(fps * _ANIM_SECS)

    if on_phase:    on_phase("scanning")
    if on_progress: on_progress(0, total)

    model = get_model()
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    shots, basket_candidates, ball_pos, frame_detections, frames_read = _run_pass1(
        model, fps, total, shot_cd, basket_cd, input_path, on_progress, on_cancel_check,
    )

    raw_ball_count = len(ball_pos)
    ball_pos = _interpolate_ball_pos(ball_pos, max_gap=30)
    logger.info("Ball detections: %d raw → %d after interpolation", raw_ball_count, len(ball_pos))

    _apply_fallback_shots(shots, ball_pos, fps, frames_read)

    basket_bbox = _select_best_basket(basket_candidates, height, basket_conf_threshold=_CONF[3])
    _apply_proximity_makes(shots, basket_bbox, ball_pos, basket_cd)

    if on_phase:    on_phase("pose")
    if on_progress: on_progress(0, frames_read)

    global_kps = _run_full_pose_pass(
        input_path, frames_read, ball_pos, frame_detections,
        on_progress=on_progress, on_cancel_check=on_cancel_check,
    )

    if not shots:
        if on_phase:    on_phase("no_shots")
        if on_progress: on_progress(1, 1)

    if on_phase:    on_phase("computing")
    if on_progress: on_progress(0, max(len(shots), 1))

    pocket_offsets = _compute_shot_metrics(
        shots, global_kps, ball_pos, fps, width, height, frames_read, input_path,
    )
    pocket_consistency = _cross_shot_pocket_consistency(pocket_offsets)

    metric_frame_paths: dict[tuple[int, str], str] = {}
    if frames_dir is not None and shots:
        if on_phase: on_phase("extracting")
        try:
            metric_frame_paths = _extract_metric_frames(
                input_path, shots, ball_pos, global_kps, scale, Path(frames_dir),
            )
        except Exception:
            logger.exception("Metric frame extraction failed")

    shots_stats: list[ShotStats] = []
    for shot in shots:
        nearby_ball = len([p for p in ball_pos if abs(p.frame - shot.frame) <= 90])
        shots_stats.append(_shot_to_stats(shot, frames_read, basket_bbox is not None, nearby_ball, fps))

    summary = _compute_summary(shots_stats, pocket_consistency)
    logger.info(
        "Summary: %d shots | %d makes | %d misses | %.0f%% | pocket=%s",
        summary["total_shots"], summary["makes"], summary["misses"],
        summary["make_pct"] or 0, summary["pocket_consistency"],
    )

    if on_phase:    on_phase("annotating")
    if on_progress: on_progress(0, frames_read)
    _run_pass2_render(
        input_path, output_path, shots, ball_pos, frame_detections,
        fps, width, height, frames_read, scale, anim_dur, on_progress, on_cancel_check,
    )

    faststart_video(output_path)
    return AnalysisResult(shots=shots_stats, summary=summary), metric_frame_paths
