"""Orchestrate shot and make attribution over a team-tracking session.

Lower-level helpers live in:
  scoring_helpers   — geometry utils, static-ball filter, basket detection,
                      rim-crossing check (_ball_crosses_rim_from_above)
  make_attribution  — PS gate, attribution cascade, resolve_make
"""
from __future__ import annotations

import logging

from .make_attribution import (
    _PS_LOOKBACK_FRAMES,
    _ShotAttributionState,
    _ps_has_ball_signal,
    resolve_make,
)
from .scoring_helpers import (
    _ball_reaches_basket_zone,
    _bbox_centre,
    _identify_static_ball_centres,
    _is_static_ball,
    _point_to_bbox_distance,
    build_consensus_basket,
)
from .types import (
    _BALL_CLS,
    _BIB_CLS,
    _PLAYER_CLS,
    _SHOOT_CLS,
    ScoreEvent,
    TeamAssignment,
    TeamLabel,
    TrackDetection,
    TrackStats,
)

logger = logging.getLogger(__name__)

# How long to suppress duplicate make events after one fires (shared by
# BIB class and geometric detector — one make → exactly one ScoreEvent).
_BIB_COOLDOWN_FRAMES = 60

# Ball-in-hand distance thresholds (adaptive by proximity to basket)
_BALL_HOLDER_PROX_FAR   = 0.35   # away from basket — arm-length holds
_BALL_HOLDER_PROX_NEAR  = 0.10   # near basket — tight to avoid false credit
_BALL_NEAR_BASKET_RADII = 2.0    # ball within N × basket_w of basket centre

# BIB persistence gate — require BIB to fire in at least _BIB_MIN_PERSIST_FRAMES
# of the most recent _BIB_PERSIST_WINDOW frames before registering a make.
# Single-frame spurious BIB fires (common on amateur footage) are suppressed;
# real makes produce 2+ consecutive frames of BIB. Set to 1 to disable.
_BIB_MIN_PERSIST_FRAMES = 1   # ball through net = 1–3 frames; require only 1 BIB fire
_BIB_PERSIST_WINDOW     = 5


def attribute_shots_and_makes(
    detections_by_frame: dict[int, list[TrackDetection]],
    assignments: dict[int, TeamAssignment],
) -> tuple[
    list[ScoreEvent],
    dict[int, TrackStats],
    dict[int, tuple["TeamLabel | None", "int | None"]],
    list[tuple[float, float]],
    list[dict],
]:
    """Walk per-frame detections to produce scoring results.

    Returns:
      events              — one ScoreEvent per made basket attributed to a team
      stats               — per-track {track_id: TrackStats}
      possession_by_frame — {frame: (team, identity_tid)} for scoreboard HUD
      static_ball_centres — off-court static ball positions for the render pass
      shot_attempt_events — all accepted PS events with frame/team/identity
    """
    stats:              dict[int, TrackStats] = {}
    events:             list[ScoreEvent]      = []
    shot_attempt_events: list[dict]           = []

    for tid, a in assignments.items():
        stats[tid] = TrackStats(track_id=tid, team=a.team)

    last_shot_by_track: dict[int, int] = {}
    last_shot_by_team:  dict[str, int] = {}   # team → last frame any player on that team shot
    last_make_frame = -_BIB_COOLDOWN_FRAMES

    possession_by_frame: dict[int, tuple[TeamLabel | None, int | None]] = {}

    static_ball_centres = _identify_static_ball_centres(detections_by_frame)
    consensus_basket    = build_consensus_basket(detections_by_frame)

    # Attribution state — passed into resolve_make as an explicit argument
    # instead of a closure to allow resolve_make to live in make_attribution.py.
    attr_state = _ShotAttributionState(
        detections_by_frame=detections_by_frame,
        assignments=assignments,
        stats=stats,
        last_shot_by_track=last_shot_by_track,
        consensus_basket=consensus_basket,
    )

    # BIB raw-frame accumulator for the persistence gate. Records every frame
    # where BIB fired (regardless of cooldown) so we can require N fires in
    # a sliding window before accepting the make.
    bib_raw_frames: list[int] = []

    for fi in sorted(detections_by_frame):
        frame_dets = detections_by_frame[fi]
        ball_dets = [
            d for d in frame_dets
            if d.cls_id == _BALL_CLS
            and not _is_static_ball(d.bbox, static_ball_centres)
        ]
        player_dets = [d for d in frame_dets if d.cls_id == _PLAYER_CLS]

        # Trim BIB accumulator to the current persistence window, then check
        # if any BIB fires in this frame to record them.
        bib_raw_frames = [f for f in bib_raw_frames if fi - f < _BIB_PERSIST_WINDOW]
        if any(d.cls_id == _BIB_CLS for d in frame_dets):
            bib_raw_frames.append(fi)
        bib_confident = len(bib_raw_frames) >= _BIB_MIN_PERSIST_FRAMES

        for det in frame_dets:
            if det.cls_id == _SHOOT_CLS and det.track_id >= 0:
                if not _ps_has_ball_signal(
                    det, ball_dets, player_dets,
                    attr_state.last_ball_holder_track,
                    attr_state.last_ball_holder_identity,
                    attr_state.last_ball_holder_frame,
                    fi,
                ):
                    reason = (
                        "pose-synth, no recent ball"
                        if (det.is_synthetic and det.shot_motion) else "no ball"
                    )
                    logger.info(
                        "PS event SKIPPED (%s) — frame %d: track %d identity=#%s conf=%.2f",
                        reason, fi, det.track_id, det.identity_tid, det.conf,
                    )
                    continue

                # Ball-height gate: if a ball is visible and close to this player,
                # require it to be in the upper portion of their body. In image
                # coords y increases downward, so "shooting position" = ball_cy
                # above the lower 40% of the player bbox. Filters passes/catches
                # (ball at chest/waist) from genuine shot attempts (arms raised).
                if ball_dets:
                    player_h = det.bbox[3] - det.bbox[1]
                    if player_h > 0:
                        nearby_ball = min(
                            ball_dets,
                            key=lambda b: _point_to_bbox_distance(_bbox_centre(b.bbox), det.bbox),
                        )
                        nearby_dist = _point_to_bbox_distance(_bbox_centre(nearby_ball.bbox), det.bbox)
                        if nearby_dist <= player_h * 0.5:
                            ball_cy = (nearby_ball.bbox[1] + nearby_ball.bbox[3]) * 0.5
                            reject_y = det.bbox[1] + player_h * 0.60
                            if ball_cy > reject_y:
                                logger.info(
                                    "PS SKIPPED (ball below midline) — frame %d: track %d "
                                    "identity=#%s ball_cy=%.0f reject_y=%.0f",
                                    fi, det.track_id, det.identity_tid, ball_cy, reject_y,
                                )
                                continue

                det_team = det.team
                if det_team is None:
                    det_team = assignments.get(
                        det.track_id, TeamAssignment(det.track_id, None, "unknown")
                    ).team
                ps_stat_key = det.identity_tid if det.identity_tid is not None else det.track_id
                last_seen = last_shot_by_track.get(ps_stat_key, -10_000)
                if fi - last_seen >= 45:    # 1.5 s anti-burst; real gate is basket-zone check
                    # Team-level dedup: two players on the same team cannot both be shooting
                    # the same ball. If a teammate already registered a shot within 10 frames,
                    # skip — the PS model fired on both players standing next to each other.
                    team_last = last_shot_by_team.get(det_team, -10_000) if det_team else -10_000
                    if det_team and fi - team_last < 10:
                        logger.info(
                            "PS SKIPPED (team shot dedup) — frame %d: identity=#%s team=%s "
                            "(%d frames since team last shot)",
                            fi, ps_stat_key, det_team, fi - team_last,
                        )
                        attr_state.recent_ps.append((fi, det.track_id, det.bbox, det_team, det.identity_tid))
                        continue
                    if _ball_reaches_basket_zone(
                        fi, detections_by_frame, consensus_basket, static_ball_centres,
                    ):
                        s = stats.setdefault(
                            ps_stat_key, TrackStats(track_id=ps_stat_key, team=det_team)
                        )
                        if s.team is None and det_team is not None:
                            s.team = det_team
                        s.shots += 1
                        last_shot_by_track[ps_stat_key] = fi
                        last_shot_by_team[det_team] = fi
                        shot_attempt_events.append({
                            "frame":    fi,
                            "team":     det_team,
                            "identity": ps_stat_key,
                        })
                attr_state.recent_ps.append((fi, det.track_id, det.bbox, det_team, det.identity_tid))
                source = "pose-synth" if (det.is_synthetic and det.shot_motion) else "yolo"
                logger.info(
                    "PS event ACCEPTED (%s) — frame %d: track %d identity=#%s team=%s "
                    "(det.team=%s, conf=%.2f)",
                    source, fi, det.track_id, det.identity_tid, det_team, det.team, det.conf,
                )

            # BIB detection with persistence gate. bib_confident is precomputed
            # for this frame above (before the inner loop) so all BIB detections
            # in the same frame share the same gate state.
            if det.cls_id == _BIB_CLS and fi - last_make_frame >= _BIB_COOLDOWN_FRAMES:
                if bib_confident:
                    last_make_frame = fi
                    event = resolve_make(fi, det.bbox, "unknown", attr_state)
                    logger.info(
                        "BIB event — frame %d: shooter_track=%s identity=#%s "
                        "attribution=%s team=%s",
                        fi, event.shooter_track, event.shooter_identity,
                        event.attribution, event.team,
                    )
                    events.append(event)
                else:
                    logger.debug(
                        "BIB event at frame %d HELD — persistence gate (%d/%d frames)",
                        fi, len(bib_raw_frames), _BIB_MIN_PERSIST_FRAMES,
                    )

        # Ball-in-hand update. Adaptive proximity: loose when ball is away from
        # the basket (catches arm-length holds), tight near the basket (prevents
        # the static off-court ball or a settled rebound from being credited).
        if ball_dets and player_dets:
            basket_w = (
                (consensus_basket[2] - consensus_basket[0])
                if consensus_basket is not None else 0.0
            )
            any_ball_near_basket = basket_w > 0 and any(
                _point_to_bbox_distance(_bbox_centre(b.bbox), consensus_basket) <
                basket_w * _BALL_NEAR_BASKET_RADII
                for b in ball_dets
            )
            prox_factor = _BALL_HOLDER_PROX_NEAR if any_ball_near_basket else _BALL_HOLDER_PROX_FAR

            best_pair: tuple[float, int, float, TeamLabel | None, int | None] | None = None
            for ball in ball_dets:
                bx_centre = _bbox_centre(ball.bbox)
                for pl in player_dets:
                    dist = _point_to_bbox_distance(bx_centre, pl.bbox)
                    player_h = pl.bbox[3] - pl.bbox[1]
                    if player_h <= 0:
                        continue
                    pl_team = pl.team
                    if pl_team is None and pl.track_id >= 0:
                        a = assignments.get(pl.track_id)
                        pl_team = a.team if a else None
                    if best_pair is None or dist < best_pair[0]:
                        best_pair = (dist, pl.track_id, player_h, pl_team, pl.identity_tid)
            if best_pair is not None:
                dist, tid, player_h, holder_team, holder_identity = best_pair
                max_dist = prox_factor * player_h
                if dist <= max_dist:
                    if attr_state.last_ball_holder_track != tid:
                        logger.info(
                            "Ball-in-hand update — frame %d: track %d identity=#%s team=%s "
                            "(dist %.1f px, max %.1f px)",
                            fi, tid, holder_identity, holder_team, dist, max_dist,
                        )
                    attr_state.last_ball_holder_track    = tid
                    attr_state.last_ball_holder_identity = holder_identity
                    attr_state.last_ball_holder_team     = holder_team
                    attr_state.last_ball_holder_frame    = fi
                    possession_by_frame[fi] = (holder_team, holder_identity)

        # Trim recent_ps to the lookback window to prevent unbounded growth
        if attr_state.recent_ps:
            cutoff = fi - _PS_LOOKBACK_FRAMES
            attr_state.recent_ps = [p for p in attr_state.recent_ps if p[0] >= cutoff]

    return events, stats, possession_by_frame, static_ball_centres, shot_attempt_events


def running_score_at(events: list[ScoreEvent], frame: int) -> tuple[int, int]:
    """Return (team_A_score, team_B_score) as of `frame`."""
    a = sum(e.points for e in events if e.team == "A" and e.frame <= frame)
    b = sum(e.points for e in events if e.team == "B" and e.frame <= frame)
    return a, b
