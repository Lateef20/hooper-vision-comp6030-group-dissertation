"""Shared constants, dataclasses and exception types for the shot pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

import numpy as np


# ── Detection class IDs (5class_model.pt) ───────────────────────────────────────
_BALL_CLS   = 0
_BIB_CLS    = 1
_PLAYER_CLS = 2
_BASKET_CLS = 3
_SHOOT_CLS  = 4

# ── Pose model wiring ───────────────────────────────────────────────────────────
_POSE_CONF_THR = 0.3
_NOSE = 0
_L_EYE, _R_EYE = 1, 2
_L_EAR, _R_EAR = 3, 4
_L_SHOULDER, _R_SHOULDER = 5, 6
_L_ELBOW,    _R_ELBOW    = 7, 8
_L_WRIST,    _R_WRIST    = 9, 10
_L_HIP,      _R_HIP      = 11, 12
_L_KNEE,     _R_KNEE     = 13, 14
_L_ANKLE,    _R_ANKLE    = 15, 16
_POSE_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# How long after a shot's release frame we keep showing the pose / timing HUD.
_POSE_WINDOW_AFTER = 60


# ── Status / exception ──────────────────────────────────────────────────────────
Status = Literal[
    "measured", "estimated", "low_confidence",
    "missing", "insufficient_data", "not_applicable",
]


class AnalysisCancelled(Exception):
    """Raised by analyse_shot when on_cancel_check() returns True. The router
    catches this and marks the job as cancelled rather than failed."""


# ── Dataclasses ─────────────────────────────────────────────────────────────────

@dataclass
class _BallPos:
    frame: int
    cx: float
    cy: float
    conf: float
    w: float = 0.0
    h: float = 0.0
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)


@dataclass
class _BasketCandidate:
    bbox: list[float]
    conf: float
    frame: int


@dataclass
class _PoseResult:
    elbow_angle_deg: float | None
    release_height_pct: float | None
    shooting_side: str
    release_frame_idx: int
    after_release_frame_idx: int
    frame_keypoints: dict = field(default_factory=dict)


@dataclass
class _ShotTiming:
    setup_frame:   int | None
    setup_status:  Status
    jump_frame:    int | None
    jump_status:   Status
    release_frame: int
    release_status: Status
    land_frame:    int | None
    land_status:   Status
    fps:           float

    def setup_duration_ms(self) -> int | None:
        if self.setup_frame is None or self.jump_frame is None:
            return None
        return round((self.jump_frame - self.setup_frame) / self.fps * 1000)

    def jump_to_release_ms(self) -> int | None:
        if self.jump_frame is None:
            return None
        return round((self.release_frame - self.jump_frame) / self.fps * 1000)

    def time_airborne_ms(self) -> int | None:
        if self.jump_frame is None or self.land_frame is None:
            return None
        return round((self.land_frame - self.jump_frame) / self.fps * 1000)

    def derived_status(self, *parts: Status) -> Status:
        """Worst-of policy: any non-measured input demotes the derived value."""
        priority = {
            "measured": 0,
            "low_confidence": 1,
            "estimated": 2,
            "insufficient_data": 3,
            "missing": 4,
            "not_applicable": 5,
        }
        return max(parts, key=lambda s: priority[s])


@dataclass
class MetricResult:
    """Generic carrier for a single biomechanics metric."""
    value: Any
    status: Status
    frame: int | None = None
    verdict: str | None = None
    detail: str | None = None

    def to_dict(self) -> dict:
        return {
            "value":   self.value,
            "status":  self.status,
            "frame":   self.frame,
            "verdict": self.verdict,
            "detail":  self.detail,
        }


@dataclass
class _ShotEvent:
    shot_index: int
    frame: int
    outcome: str = "miss"
    make_frame: int | None = None
    basket_pos: tuple | None = None
    ball_at_release: _BallPos | None = None
    pose_result: _PoseResult | None = None
    timing: _ShotTiming | None = None
    arc_points: list[tuple[int, int]] = field(default_factory=list)
    apex_xy: tuple[int, int] | None = None
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    pocket_offset: tuple[float, float] | None = None


# ── Public TypedDicts (what the router serialises to JSON) ──────────────────────

class ShotStats(TypedDict):
    shot_index: int
    frame_start: int
    frame_end: int
    fps: float
    shot_outcome: str
    outcome_signal: str
    detection_method: str
    frames_analysed: int
    ball_detections: int
    hoop_detected: bool
    feedback: list[str]
    timing: dict[str, dict]
    metrics: dict[str, dict]


class ShootingSummary(TypedDict):
    total_shots: int
    makes: int
    misses: int
    make_pct: float | None
    avg_release_angle: float | None
    pocket_consistency: dict | None


class AnalysisResult(TypedDict):
    shots: list[ShotStats]
    summary: ShootingSummary
