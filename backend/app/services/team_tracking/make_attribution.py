"""Shot attribution cascade: PS → ball-in-hand → spatial_link → proximity → ScoreEvent.

Extracted from scoring.py to keep the main scoring loop readable. The
`_ShotAttributionState` dataclass replaces the old nested-closure approach
where `_resolve_make` captured a dozen mutable variables from the outer scope.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

from .scoring_helpers import _bbox_centre, _iou, _point_to_bbox_distance
from .types import (
    _PLAYER_CLS,
    _SHOOT_CLS,
    ScoreEvent,
    TeamAssignment,
    TeamLabel,
    TrackDetection,
    TrackStats,
)

logger = logging.getLogger(__name__)

# Timing constants for the PS-to-make attribution window
_PS_LOOKBACK_FRAMES           = 45     # ~1.5 s — how long after PS we credit it for a make
_PS_BALL_HOLDER_RECENT_FRAMES = 5      # frames for YOLO PS ball-signal Path 1
_PS_SYNTH_BALL_HOLDER_FRAMES  = 45     # wider window for pose-synth PS (~1.5 s)
_PS_BALL_PROX_FACTOR          = 0.35   # fraction of player height for ball proximity

# Ball-in-hand fallback stale threshold — 3 s (90 frames). Basketball possession
# changes faster than 6 s; using stale state past 3 s causes misattribution.
_BALL_HOLDER_LOOKBACK_FRAMES  = 90

# Suppress adding a synthetic shot if a real PS-counted shot fired within this
# many frames of the make. Shot-to-basket travel is at most ~2.5 s in basketball;
# a 4 s window spans separate possessions and causes double-counts.
_SYNTHETIC_SHOT_LOOKBACK = 75

# Proximity fallback constants
_PROXIMITY_LOOKBACK_FRAMES    = 90     # ~3 s — wider than PS window
_PROXIMITY_RECENCY_TAU        = 30.0   # exponential decay constant for time-weighting
_PROXIMITY_MAX_DIST_FACTOR    = 4.0    # candidate must be ≤ N × basket_w from basket
_PROXIMITY_SHOT_MOTION_BOOST  = 8.0    # score multiplier for players with shooting pose


@dataclass
class _ShotAttributionState:
    """Mutable scoring state threaded through the frame loop.

    Passed into `resolve_make` as an explicit parameter so it can be a
    module-level function rather than a closure. The caller updates fields
    between frames (e.g. last_ball_holder_track after each ball-in-hand
    update).
    """
    detections_by_frame:       dict[int, list[TrackDetection]]
    assignments:               dict[int, TeamAssignment]
    stats:                     dict[int, TrackStats]
    last_shot_by_track:        dict[int, int]
    consensus_basket:          tuple[float, float, float, float] | None
    recent_ps:                 list[tuple[int, int, tuple[float, ...], "TeamLabel | None", "int | None"]] = field(default_factory=list)
    last_ball_holder_track:    int | None = None
    last_ball_holder_identity: int | None = None
    last_ball_holder_team:     "TeamLabel | None" = None
    last_ball_holder_frame:    int = -10_000


def _ps_has_ball_signal(
    det: TrackDetection,
    ball_dets: list[TrackDetection],
    player_dets: list[TrackDetection],
    last_ball_holder_track: int | None,
    last_ball_holder_identity: int | None,
    last_ball_holder_frame: int,
    fi: int,
) -> bool:
    """True if this PS detection has plausible ball signal.

    Two acceptance paths:
      (1) The PS player was the most recent ball holder within the last
          _PS_BALL_HOLDER_RECENT_FRAMES frames.
      (2) In the current frame the PS player is the player CLOSEST to a
          non-static ball AND within _PS_BALL_PROX_FACTOR × player_height.

    Pose-synth events use the same paths but with a wider recent-frames
    window (_PS_SYNTH_BALL_HOLDER_FRAMES) since the wrists-overhead pose
    can fire well after the last detected ball contact during the jump.
    """
    is_pose_synth = det.is_synthetic and det.shot_motion
    recent_frames = _PS_SYNTH_BALL_HOLDER_FRAMES if is_pose_synth else _PS_BALL_HOLDER_RECENT_FRAMES

    # Path 1: was the recent ball holder (by track or stable identity)
    if (
        last_ball_holder_track is not None
        and last_ball_holder_track == det.track_id
        and 0 <= fi - last_ball_holder_frame <= recent_frames
    ):
        return True
    if (
        last_ball_holder_identity is not None
        and det.identity_tid is not None
        and last_ball_holder_identity == det.identity_tid
        and 0 <= fi - last_ball_holder_frame <= recent_frames
    ):
        return True

    # Path 2: closest player to a non-static ball in the current frame
    if not ball_dets or not player_dets:
        return False
    player_h = det.bbox[3] - det.bbox[1]
    if player_h <= 0:
        return False
    max_dist = _PS_BALL_PROX_FACTOR * player_h
    for ball in ball_dets:
        bx_centre = _bbox_centre(ball.bbox)
        closest_pl: TrackDetection | None = None
        closest_dist = float("inf")
        for pl in player_dets:
            d = _point_to_bbox_distance(bx_centre, pl.bbox)
            if d < closest_dist:
                closest_dist = d
                closest_pl = pl
        if closest_pl is None or closest_dist > max_dist:
            continue
        same_track = (closest_pl.track_id == det.track_id and det.track_id >= 0)
        same_identity = (
            closest_pl.identity_tid is not None
            and det.identity_tid is not None
            and closest_pl.identity_tid == det.identity_tid
        )
        if same_track or same_identity:
            return True
    return False


def _resolve_make_by_proximity(
    fi: int,
    basket_bbox: tuple[float, ...] | None,
    detections_by_frame: dict[int, list[TrackDetection]],
    lookback: int = _PROXIMITY_LOOKBACK_FRAMES,
    tau: float = _PROXIMITY_RECENCY_TAU,
) -> tuple[int | None, int, TeamLabel] | None:
    """Identify the most likely shooter as the player nearest the basket
    in the recent past, weighted by recency. Returns (track_id, identity_tid,
    team) or None if no plausible candidate exists."""
    if basket_bbox is None:
        return None
    bx_c, by_c = _bbox_centre(basket_bbox)
    bw = basket_bbox[2] - basket_bbox[0]
    if bw <= 0:
        return None
    max_dist = bw * _PROXIMITY_MAX_DIST_FACTOR

    # First pass: find identities with shot_motion=True (get score boost)
    shot_motion_identities: set[int] = set()
    for cand_fi in range(max(0, fi - lookback), fi + 1):
        for det in detections_by_frame.get(cand_fi, []):
            if det.identity_tid is None:
                continue
            if det.cls_id == _SHOOT_CLS and det.shot_motion:
                shot_motion_identities.add(int(det.identity_tid))

    best_by_identity: dict[int, tuple[float, int, int | None, TeamLabel, bool]] = {}
    for cand_fi in range(max(0, fi - lookback), fi + 1):
        for det in detections_by_frame.get(cand_fi, []):
            if det.cls_id not in (_PLAYER_CLS, _SHOOT_CLS):
                continue
            if det.identity_tid is None or det.team is None:
                continue
            c = _bbox_centre(det.bbox)
            dist = ((c[0] - bx_c) ** 2 + (c[1] - by_c) ** 2) ** 0.5
            if dist > max_dist:
                continue
            recency = fi - cand_fi
            score = math.exp(-recency / tau) / max(1.0, dist)
            ident = int(det.identity_tid)
            has_shot_motion = ident in shot_motion_identities
            if has_shot_motion:
                score *= _PROXIMITY_SHOT_MOTION_BOOST
            existing = best_by_identity.get(ident)
            if existing is None or score > existing[0]:
                best_by_identity[ident] = (
                    score, recency,
                    det.track_id if det.track_id >= 0 else None,
                    det.team, has_shot_motion,
                )
    if not best_by_identity:
        return None

    ranked = sorted(best_by_identity.items(), key=lambda kv: kv[1][0], reverse=True)
    top_rows = ", ".join(
        f"#{ident}(score={row[0]:.4f},recency={row[1]},team={row[3]},shot_motion={row[4]})"
        for ident, row in ranked[:3]
    )
    logger.info("Proximity candidates (top 3 of %d) — frame %d: %s",
                len(ranked), fi, top_rows)

    winner_ident, (_, _, winner_track, winner_team, _) = ranked[0]
    return (winner_track, winner_ident, winner_team)


def resolve_make(
    fi: int,
    trigger_bbox: tuple[float, ...],
    default_attribution: str,
    state: _ShotAttributionState,
) -> ScoreEvent:
    """Run the PS → ball-in-hand → spatial_link → proximity attribution
    cascade and return a fully-populated ScoreEvent. Caller is responsible
    for the cooldown check before calling."""
    ps_window = [p for p in state.recent_ps if 0 <= fi - p[0] <= _PS_LOOKBACK_FRAMES]
    shooter_track:    int | None = None
    shooter_identity: int | None = None
    attribution:      str = default_attribution
    ps_team:          TeamLabel | None = None
    shooter_ps_frame: int | None = None
    shooter_ps_bbox:  tuple[float, ...] | None = None

    if ps_window:
        iou_scored = [(p, _iou(p[2], trigger_bbox)) for p in ps_window]
        best_iou = max(iou_scored, key=lambda x: x[1])
        if best_iou[1] > 0.0:
            chosen_ps = best_iou[0]
            attribution = "ps_iou"
        else:
            # Prefer the PS candidate whose identity matches the most recent ball
            # holder. This resolves "two players both fired PS near the basket"
            # by favouring the one who physically had the ball last.
            holder_match = None
            if (
                state.last_ball_holder_identity is not None
                and fi - state.last_ball_holder_frame <= _BALL_HOLDER_LOOKBACK_FRAMES
            ):
                for p in ps_window:
                    if p[4] == state.last_ball_holder_identity:   # p[4] = identity_tid
                        holder_match = p
                        break
            if holder_match is not None:
                chosen_ps = holder_match
                attribution = "ps_ball_holder"
                logger.info(
                    "PS ball-holder preference — frame %d: chose identity=#%s over "
                    "spatial distance (last holder %d frames ago)",
                    fi, state.last_ball_holder_identity,
                    fi - state.last_ball_holder_frame,
                )
            else:
                bib_c = _bbox_centre(trigger_bbox)
                chosen_ps = min(ps_window, key=lambda p: (
                    (_bbox_centre(p[2])[0] - bib_c[0]) ** 2 +
                    (_bbox_centre(p[2])[1] - bib_c[1]) ** 2
                ))
                attribution = "ps_distance"
        shooter_track    = chosen_ps[1]
        shooter_ps_frame = chosen_ps[0]
        shooter_ps_bbox  = chosen_ps[2]
        ps_team          = chosen_ps[3]
        shooter_identity = chosen_ps[4]

    ball_holder_team: TeamLabel | None = None
    if shooter_track is None and state.last_ball_holder_track is not None:
        staleness = fi - state.last_ball_holder_frame
        if staleness <= _BALL_HOLDER_LOOKBACK_FRAMES:
            shooter_track    = state.last_ball_holder_track
            shooter_identity = state.last_ball_holder_identity
            ball_holder_team = state.last_ball_holder_team
            attribution      = "ball_in_hand"
        else:
            logger.info(
                "Ball-in-hand TOO STALE — frame %d: last holder track %d "
                "was %d frames ago (max %d).",
                fi, state.last_ball_holder_track, staleness, _BALL_HOLDER_LOOKBACK_FRAMES,
            )

    team: TeamLabel | None = None
    if shooter_track is not None:
        team = ps_team or ball_holder_team
        if team is None:
            team = state.assignments.get(
                shooter_track, TeamAssignment(shooter_track, None, "unknown")
            ).team

        if team is None and shooter_ps_bbox is not None and shooter_ps_frame is not None:
            best_match: tuple[float, str, int | None] | None = None
            for pd in state.detections_by_frame.get(shooter_ps_frame, []):
                if pd.cls_id != _PLAYER_CLS:
                    continue
                pd_team = pd.team
                if pd_team is None and pd.track_id >= 0:
                    p_assign = state.assignments.get(pd.track_id)
                    pd_team = p_assign.team if p_assign else None
                if pd_team is None:
                    continue
                iou = _iou(pd.bbox, shooter_ps_bbox)
                if iou < 0.05:
                    continue
                if best_match is None or iou > best_match[0]:
                    best_match = (iou, pd_team, pd.identity_tid)
            if best_match is not None:
                team = best_match[1]
                if best_match[2] is not None:
                    shooter_identity = best_match[2]
                attribution = "spatial_link"
                logger.info(
                    "Spatial link — frame %d: shooter track %s identity=#%s had no team, "
                    "borrowing team %s from overlapping Player (IoU %.2f)",
                    fi, shooter_track, shooter_identity, team, best_match[0],
                )

    if (shooter_track is None or team is None) and state.consensus_basket is not None:
        prox = _resolve_make_by_proximity(fi, state.consensus_basket, state.detections_by_frame)
        if prox is not None:
            prox_track, prox_identity, prox_team = prox
            if shooter_track is None:
                shooter_track = prox_track if prox_track is not None else prox_identity
            if shooter_identity is None:
                shooter_identity = prox_identity
            if team is None:
                team = prox_team
            attribution = "proximity"
            logger.info(
                "Proximity fallback — frame %d: shooter identity=#%d (track=%s) team=%s",
                fi, prox_identity, prox_track, prox_team,
            )

    # Fill identity from the PS frame if still missing
    if shooter_identity is None and shooter_ps_frame is not None:
        for pd in state.detections_by_frame.get(shooter_ps_frame, []):
            if pd.cls_id == _SHOOT_CLS and pd.track_id == shooter_track and pd.identity_tid is not None:
                shooter_identity = pd.identity_tid
                break

    stat_key = shooter_identity if shooter_identity is not None else shooter_track
    if stat_key is not None:
        s = state.stats.setdefault(stat_key, TrackStats(track_id=stat_key, team=team))
        if s.team is None and team is not None:
            s.team = team
        s.makes += 1

        # Maintain shots ≥ makes invariant — credit a synthetic shot only when
        # no real PS-counted shot fired within _SYNTHETIC_SHOT_LOOKBACK frames.
        # Using the wider window (not _PS_LOOKBACK_FRAMES) prevents double-counting
        # when a legit PS fires but the ball takes >45 frames to reach the basket.
        last_seen_ps = state.last_shot_by_track.get(stat_key, -10_000)
        if fi - last_seen_ps > _SYNTHETIC_SHOT_LOOKBACK:
            s.shots += 1
            state.last_shot_by_track[stat_key] = fi
            logger.info(
                "Synthetic shot from make attribution — frame %d: "
                "shooter track %s identity=#%s (no PS in last %d frames)",
                fi, shooter_track, shooter_identity, _SYNTHETIC_SHOT_LOOKBACK,
            )

    return ScoreEvent(
        frame=fi,
        team=team,
        shooter_track=shooter_track,
        shooter_identity=shooter_identity,
        attribution=attribution,   # type: ignore[arg-type]
    )
