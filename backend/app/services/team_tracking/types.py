"""Shared types for the team-tracking pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# Frozen team labels — "A" / "B" / None (unassigned/skipped).
TeamLabel = Literal["A", "B"]
GameType  = Literal["1v1", "2v2", "3v3", "4v4", "5v5"]

# Class IDs from the 5-class model — duplicated here so we don't depend on
# shot_analysis.types (these subpackages are independent).
_BALL_CLS   = 0
_BIB_CLS    = 1
_PLAYER_CLS = 2
_BASKET_CLS = 3
_SHOOT_CLS  = 4


def players_per_team(game_type: GameType) -> int:
    """Number of players each team is expected to field. 3v3 → 3."""
    return int(game_type[0])


@dataclass
class TrackDetection:
    """A single bbox returned by model.track(persist=True). One per frame
    per active track."""
    frame:    int
    track_id: int
    cls_id:   int
    bbox:     tuple[float, float, float, float]   # x1, y1, x2, y2
    conf:     float
    # Per-detection identity (set by identify_by_embedding in Phase 2).
    # When set, drawing + scoring use these instead of assignments[track_id].
    # This makes team assignment robust to BoT-SORT ID switches: even if a
    # track loses its ID, the detection's appearance still matches a seed.
    team:        "TeamLabel | None" = None
    identity_tid: int | None = None
    identity_sim: float | None = None
    # True for detections synthesized from pose backup (track_id will be -1).
    is_synthetic: bool = False
    # True when the pose keypoints for this detection match a shooting
    # motion (wrists above shoulders + arm overhead). Set by the pose
    # backup pass; used by scoring to (a) emit synthetic PS events when
    # YOLO PS misses, and (b) boost the proximity score of shooters over
    # rebounders/defenders standing under the basket.
    shot_motion: bool = False


@dataclass
class TrackProfile:
    """Aggregated info for one player track ID built during Phase 1."""
    track_id:    int
    crops:       list[np.ndarray] = field(default_factory=list)
    bboxes:      list[tuple[float, float, float, float]] = field(default_factory=list)
    frames:      list[int] = field(default_factory=list)
    embedding:   np.ndarray | None = None
    # Diverse exemplar embeddings — replaces single mean-pool with a small
    # gallery (default 8). Matching uses max(cosine_sim) across this set,
    # which handles pose variation (shooting, defending) far better than
    # one averaged vector. Coexists with `embedding` for backward compat.
    exemplars:   list[np.ndarray] = field(default_factory=list)
    visible_in_seed_frame: bool = False
    seed_bbox:   tuple[float, float, float, float] | None = None
    # Phase-1 motion estimate used for velocity-scaled spatial inheritance
    # and ghost-track radius. Pixel displacement per frame, computed from
    # bbox centres across `frames`.
    avg_velocity_px: float = 0.0


@dataclass
class TeamAssignment:
    """Final team label for one track. `confidence` is the cosine similarity
    to the closest seed; only populated for ReID-propagated assignments."""
    track_id:   int
    team:       TeamLabel | None
    source:     Literal["seed", "reid", "skip", "unknown"]
    confidence: float | None = None


@dataclass
class ScoreEvent:
    """One basket made by one team, attributed via the closest PS bbox at
    BIB time → its track ID → its team label."""
    frame:           int
    team:            TeamLabel | None    # None when no plausible shooter found
    shooter_track:   int | None
    # Stable seed identity of the shooter (what the user sees on the
    # rendered video, e.g. "#5"). May be None when only the volatile
    # track_id is known. Surfaces in the log + result payload so users
    # can correlate score events with the on-screen identity labels.
    shooter_identity: int | None = None
    points:          int = 2
    attribution:     Literal[
        "ps_iou", "ps_distance", "ps_ball_holder", "ball_in_hand", "spatial_link",
        "geometric", "proximity", "unknown",
    ] = "unknown"


@dataclass
class TrackStats:
    """Per-player stats — shots taken / makes / FG%. Built in Phase 2.

    `track_id` here doubles as the stable per-player key (i.e., the
    seed identity_tid when available, falling back to the BoT-SORT
    track_id only for unidentified players). Keying by identity_tid
    keeps stats stable across the volatile BoT-SORT id reassignments
    that happen on every occlusion.
    """
    track_id: int
    team:     TeamLabel | None
    shots:    int = 0
    makes:    int = 0
    # URL the frontend uses to fetch the player's seed-frame crop. Set
    # by the router when assembling the response from the team_seeds
    # directory; None when no crop exists for this id (e.g. unidentified).
    crop_url: str | None = None

    @property
    def fg_pct(self) -> float | None:
        return round(self.makes / self.shots * 100, 1) if self.shots else None

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "team":     self.team,
            "shots":    self.shots,
            "makes":    self.makes,
            "fg_pct":   self.fg_pct,
            "crop_url": self.crop_url,
        }
