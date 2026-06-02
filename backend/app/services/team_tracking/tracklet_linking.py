"""Appearance-free tracklet re-linking (AFLink-inspired).

After the main Phase 2 loop, some tracklets end up with `identity_tid=None`
because OSNet couldn't commit a match (low-quality crop, partial occlusion,
similarity below the cross-team margin). AFLink rescues these by linking
each orphan tracklet to a recent identified tracklet using spatio-temporal
features only — no appearance needed. Velocity-extrapolated position of
the previous tracklet's endpoint must be within radius of the orphan's
starting point.

This complements the online ghost-track + spatial-inheritance machinery:
those run *during* tracking with limited future context. AFLink runs
*after* the full video is processed, with both past and future visible,
so it can resolve linking decisions that were ambiguous in real time.

Key design:
  • Group consecutive frames per `track_id` into "tracklets".
  • Compute per-tracklet velocity (endpoint - startpoint / duration).
  • For each orphan tracklet (no identity_tid), find a candidate
    identified tracklet ending shortly before and spatially close
    (velocity-extrapolated). Link forward; propagate identity_tid + team
    to every detection in the orphan tracklet.
  • Also do the reverse direction: an identified tracklet that *follows*
    an orphan can backfill the orphan's identity.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .types import _PLAYER_CLS, _SHOOT_CLS, TeamLabel, TrackDetection

logger = logging.getLogger(__name__)

# Maximum frame gap between two tracklets that can be linked. ~5 s @ 30 fps.
MAX_LINK_GAP = 150

# Minimum overlap of (velocity_extrapolated_position, orphan_start) vs
# velocity-scaled radius — the orphan must start where the previous
# tracklet would have moved to if it kept going.
_MIN_SPATIAL_RADIUS_PX = 120
_MAX_SPATIAL_RADIUS_PX = 600
_VELOCITY_MULT         = 1.8

# A tracklet must contain at least this many detections to be considered
# a reliable identity source for linking. Single-frame "tracks" are too
# noisy to extrapolate from.
_MIN_TRACKLET_LEN = 4


@dataclass
class _Tracklet:
    track_id:    int
    identity_tid: int | None
    team:        TeamLabel | None
    frames:      list[int] = field(default_factory=list)
    centres:     list[tuple[float, float]] = field(default_factory=list)
    detections:  list[TrackDetection] = field(default_factory=list)

    @property
    def start_frame(self) -> int:
        return self.frames[0]

    @property
    def end_frame(self) -> int:
        return self.frames[-1]

    @property
    def start_centre(self) -> tuple[float, float]:
        return self.centres[0]

    @property
    def end_centre(self) -> tuple[float, float]:
        return self.centres[-1]

    def velocity_px_per_frame(self) -> tuple[float, float]:
        """Bbox-centre velocity averaged over the tracklet."""
        if len(self.frames) < 2:
            return (0.0, 0.0)
        dt = max(1, self.frames[-1] - self.frames[0])
        return (
            (self.end_centre[0] - self.start_centre[0]) / dt,
            (self.end_centre[1] - self.start_centre[1]) / dt,
        )


def link_orphan_tracklets(
    detections_by_frame: dict[int, list[TrackDetection]],
    max_gap: int = MAX_LINK_GAP,
) -> int:
    """Walk all tracklets; link orphan tracklets to identified neighbours.

    Returns the number of orphan tracklets that successfully inherited an
    identity. Mutates `detections_by_frame` in place — every detection in
    a linked tracklet gets its identity_tid + team filled in.
    """
    tracklets = _build_tracklets(detections_by_frame)
    if not tracklets:
        return 0

    # Index identified tracklets by their end_frame for fast lookup
    identified = [t for t in tracklets if t.identity_tid is not None and len(t.frames) >= _MIN_TRACKLET_LEN]
    orphans    = [t for t in tracklets if t.identity_tid is None]
    if not identified or not orphans:
        return 0

    linked = 0
    for orphan in orphans:
        candidate = _find_link_candidate(orphan, identified, max_gap, direction="backward")
        if candidate is None:
            # Try forward (orphan precedes an identified tracklet)
            candidate = _find_link_candidate(orphan, identified, max_gap, direction="forward")
        if candidate is None:
            continue
        _apply_identity(orphan, candidate.identity_tid, candidate.team)
        linked += 1
        logger.info(
            "AFLink — orphan track %d (frames %d-%d) → identity %d, team %s (from track %d)",
            orphan.track_id, orphan.start_frame, orphan.end_frame,
            candidate.identity_tid, candidate.team, candidate.track_id,
        )

    if linked:
        logger.info("AFLink — propagated identity to %d/%d orphan tracklets", linked, len(orphans))
    return linked


def _build_tracklets(
    detections_by_frame: dict[int, list[TrackDetection]],
) -> list[_Tracklet]:
    """Group consecutive frames per track_id into tracklets. A break in
    detection frames > 1 starts a new tracklet (BoT-SORT may reuse a
    track_id after a gap, but those are different physical persons by
    definition of "lost track")."""
    by_track: dict[int, list[TrackDetection]] = {}
    for fi in sorted(detections_by_frame):
        for det in detections_by_frame[fi]:
            if det.cls_id not in (_PLAYER_CLS, _SHOOT_CLS):
                continue
            if det.track_id < 0 or det.is_synthetic:
                continue
            by_track.setdefault(det.track_id, []).append(det)

    tracklets: list[_Tracklet] = []
    for tid, dets in by_track.items():
        dets.sort(key=lambda d: d.frame)
        current: _Tracklet | None = None
        prev_frame: int | None = None
        for det in dets:
            if current is None or (prev_frame is not None and det.frame - prev_frame > 1):
                if current is not None:
                    tracklets.append(current)
                current = _Tracklet(
                    track_id=tid,
                    identity_tid=det.identity_tid,
                    team=det.team,
                )
            cx = (det.bbox[0] + det.bbox[2]) * 0.5
            cy = (det.bbox[1] + det.bbox[3]) * 0.5
            current.frames.append(det.frame)
            current.centres.append((cx, cy))
            current.detections.append(det)
            # Tracklet identity = majority vote across detections that
            # have one. If the first frame had no identity but later
            # frames did, treat the tracklet as identified.
            if current.identity_tid is None and det.identity_tid is not None:
                current.identity_tid = det.identity_tid
                current.team = det.team
            prev_frame = det.frame
        if current is not None:
            tracklets.append(current)
    return tracklets


def _find_link_candidate(
    orphan: _Tracklet,
    identified: list[_Tracklet],
    max_gap: int,
    direction: str,
) -> _Tracklet | None:
    """Find the best identified tracklet to link the orphan to.

    direction="backward": orphan starts AFTER identified ends; extrapolate
    identified.end forward by gap*velocity.
    direction="forward": orphan ends BEFORE identified starts; extrapolate
    identified.start backward.
    """
    best: tuple[float, _Tracklet] | None = None

    for cand in identified:
        if direction == "backward":
            gap = orphan.start_frame - cand.end_frame
            if gap <= 0 or gap > max_gap:
                continue
            vx, vy = cand.velocity_px_per_frame()
            ex = cand.end_centre[0] + vx * gap
            ey = cand.end_centre[1] + vy * gap
            target = orphan.start_centre
        else:
            gap = cand.start_frame - orphan.end_frame
            if gap <= 0 or gap > max_gap:
                continue
            vx, vy = cand.velocity_px_per_frame()
            ex = cand.start_centre[0] - vx * gap
            ey = cand.start_centre[1] - vy * gap
            target = orphan.end_centre

        speed = (vx * vx + vy * vy) ** 0.5
        radius = min(
            _MAX_SPATIAL_RADIUS_PX,
            max(_MIN_SPATIAL_RADIUS_PX, speed * gap * _VELOCITY_MULT),
        )
        dist = ((ex - target[0]) ** 2 + (ey - target[1]) ** 2) ** 0.5
        if dist > radius:
            continue
        # Cost: smaller is better — favour closer matches in space *and* time
        cost = dist + gap * 2.0
        if best is None or cost < best[0]:
            best = (cost, cand)

    return best[1] if best else None


def _apply_identity(
    tracklet: _Tracklet,
    identity_tid: int | None,
    team: TeamLabel | None,
) -> None:
    """Stamp the inherited identity onto every detection in the tracklet."""
    if identity_tid is None or team is None:
        return
    for det in tracklet.detections:
        if det.identity_tid is None:
            det.identity_tid = identity_tid
        if det.team is None:
            det.team = team


def coalesce_tracklet_identities(
    detections_by_frame: dict[int, list[TrackDetection]],
    seed_to_team: dict[int, TeamLabel],
) -> int:
    """Globally consistent identity per tracklet.

    For each tracklet, count how often each identity_tid appears across
    its detections (weighted by per-detection similarity when available).
    The majority winner is stamped onto every detection in that tracklet.

    Why this matters: even with EMA + commitment smoothing, OSNet can
    flip-flop on hard frames. Without coalescence, a single tracklet may
    contain detections labelled (3, 3, 3, 5, 3, 3) — the lone 5 is almost
    certainly a miss. Tracklet-level majority restores consistency.

    Returns the count of detections whose identity was rewritten.
    """
    tracklets = _build_tracklets(detections_by_frame)
    rewritten = 0
    for t in tracklets:
        if len(t.frames) < _MIN_TRACKLET_LEN:
            continue
        scores: dict[int, float] = {}
        for det in t.detections:
            if det.identity_tid is None:
                continue
            weight = max(0.01, det.identity_sim or 0.5)
            scores[det.identity_tid] = scores.get(det.identity_tid, 0.0) + weight
        if not scores:
            continue
        winner = max(scores, key=lambda k: scores[k])
        winner_team = seed_to_team.get(winner)
        if winner_team is None:
            continue
        for det in t.detections:
            if det.identity_tid != winner:
                det.identity_tid = winner
                det.team = winner_team
                rewritten += 1
    if rewritten:
        logger.info(
            "Tracklet coalescence — rewrote %d detection identities to majority vote",
            rewritten,
        )
    return rewritten
