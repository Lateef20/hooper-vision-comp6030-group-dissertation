"""Post-processing bbox interpolation for player tracklets.
"""
from __future__ import annotations

import logging

import numpy as np

from .types import _PLAYER_CLS, _SHOOT_CLS, TeamLabel, TrackDetection

logger = logging.getLogger(__name__)

# Max frames to interpolate across. 20 ≈ 0.7 s @ 30 fps. Longer gaps are
# likely actual tracking failure (player off-screen, behind a pillar) and
# guessed bboxes would be unreliable.
MAX_GAP_FRAMES = 20

# Minimum anchors per side for cubic. Below this, linear is used.
_CUBIC_MIN_ANCHORS = 4

# How many anchor frames to grab on each side of the gap. More gives a
# smoother spline but slower; 6 is plenty for cubic.
_ANCHOR_WINDOW = 6


def interpolate_player_bboxes(
    detections_by_frame: dict[int, list[TrackDetection]],
    max_gap: int = MAX_GAP_FRAMES,
) -> dict[int, tuple[int, TeamLabel, tuple[float, float, float, float]]]:
    """Fill gaps in player tracklets grouped by identity_tid.

    Mutates `detections_by_frame` in place by appending synthetic Player
    detections (track_id=-1, is_synthetic=True) at the filled frames, with
    identity_tid + team copied from the surrounding anchors.

    Returns {frame: (identity_tid, team, bbox)} for the synthetically
    filled detections — useful for diagnostic logging / rendering.
    """
    # Group detections by identity_tid. We treat PS and Player detections
    # together since they refer to the same physical person; we only fill
    # Player bboxes (PS is too sparse to anchor an interpolation).
    by_identity: dict[int, list[tuple[int, TeamLabel | None, tuple[float, ...]]]] = {}
    for fi in sorted(detections_by_frame):
        for det in detections_by_frame[fi]:
            if det.cls_id not in (_PLAYER_CLS, _SHOOT_CLS):
                continue
            if det.identity_tid is None or det.team is None:
                continue
            by_identity.setdefault(det.identity_tid, []).append(
                (fi, det.team, det.bbox)
            )

    filled: dict[int, tuple[int, TeamLabel, tuple[float, float, float, float]]] = {}
    gaps_filled = 0
    total_frames_filled = 0

    for ident_tid, entries in by_identity.items():
        # De-duplicate per frame (could have both Player + PS for same identity)
        per_frame: dict[int, tuple[TeamLabel, tuple[float, ...]]] = {}
        for fi, team, bbox in entries:
            if fi not in per_frame:
                per_frame[fi] = (team, bbox)
        ordered = sorted(per_frame)
        if len(ordered) < 2:
            continue

        for prev_fi, next_fi in zip(ordered, ordered[1:]):
            gap = next_fi - prev_fi - 1
            if gap <= 0 or gap > max_gap:
                continue

            # Collect anchor frames on each side (in time order)
            left_anchors = [(f, per_frame[f][1]) for f in ordered if f <= prev_fi][-_ANCHOR_WINDOW:]
            right_anchors = [(f, per_frame[f][1]) for f in ordered if f >= next_fi][:_ANCHOR_WINDOW]
            anchors = left_anchors + right_anchors
            if len(anchors) < 2:
                continue

            xs = np.array([a[0] for a in anchors], dtype=np.float64)
            bboxes = np.array([a[1] for a in anchors], dtype=np.float64)

            try_cubic = (
                len(left_anchors) >= _CUBIC_MIN_ANCHORS
                and len(right_anchors) >= _CUBIC_MIN_ANCHORS
            )

            interp_fn = _make_interpolator(xs, bboxes, cubic=try_cubic)

            team = per_frame[prev_fi][0] or per_frame[next_fi][0]
            if team is None:
                continue

            for gap_fi in range(prev_fi + 1, next_fi):
                bx = interp_fn(float(gap_fi))
                bbox = (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]))
                filled[gap_fi] = (ident_tid, team, bbox)
                detections_by_frame.setdefault(gap_fi, []).append(
                    TrackDetection(
                        frame=gap_fi,
                        track_id=-1,
                        cls_id=_PLAYER_CLS,
                        bbox=bbox,
                        conf=0.0,
                        team=team,
                        identity_tid=ident_tid,
                        identity_sim=0.0,
                        is_synthetic=True,
                    )
                )
                total_frames_filled += 1
            gaps_filled += 1

    if gaps_filled:
        logger.info(
            "GSI bbox interpolation — filled %d frame(s) across %d gap(s) for %d identities (max gap %d)",
            total_frames_filled, gaps_filled, len(by_identity), max_gap,
        )
    return filled


def _make_interpolator(xs: np.ndarray, bboxes: np.ndarray, cubic: bool):
    """Return a callable interp(frame) -> [x1, y1, x2, y2] using either
    a cubic spline (if enough anchors and scipy is available) or linear
    interpolation as a fallback. Smooths motion to physical plausibility.
    """
    if cubic:
        try:
            from scipy.interpolate import CubicSpline
            splines = [CubicSpline(xs, bboxes[:, i], bc_type="natural") for i in range(4)]
            def interp(f: float) -> np.ndarray:
                return np.array([s(f) for s in splines], dtype=np.float64)
            return interp
        except Exception:
            logger.debug("CubicSpline failed; falling back to linear", exc_info=True)

    def interp(f: float) -> np.ndarray:
        return np.array([np.interp(f, xs, bboxes[:, i]) for i in range(4)], dtype=np.float64)
    return interp
