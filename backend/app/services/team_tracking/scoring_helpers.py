"""Low-level geometry helpers, static-ball filtering, basket detection,
and the rim-crossing check used by the geometric make detector."""
from __future__ import annotations

import logging

from .types import _BALL_CLS, _BASKET_CLS, TrackDetection

logger = logging.getLogger(__name__)

# ── Static-ball filtering ────────────────────────────────────────────────────
_STATIC_BALL_RADIUS_PX  = 30
_STATIC_BALL_MIN_FRAMES = 30

# ── Consensus basket ─────────────────────────────────────────────────────────
_CONSENSUS_BASKET_MIN_CONF       = 0.25
_CONSENSUS_BASKET_MIN_DETECTIONS = 5

# ── Rim-crossing (above-then-below-rim, bballvision pattern) ─────────────────
# Replaces the old padded-region check (`_GEOMETRIC_BASKET_PAD_X/Y`) which
# fired as soon as a ball centre entered a very generous zone around the
# basket — including balls held near the rim or passing beside it.
#
# The new check requires three conditions:
#   1. Horizontal alignment: ball cx within ±_RIM_TIGHT_PAD_X × basket_w
#      of basket centre. This is much tighter than the old ±1.75 × basket_w.
#   2. Ball is at or near rim level now (not still way above it).
#   3. Within the last _RIM_CROSS_LOOKBACK frames the ball was ABOVE the rim
#      (cy < basket_y1). This confirms the ball came from above — catches
#      both regular jumpshots and dunks (player holds ball above rim then
#      drives it through).
_RIM_TIGHT_PAD_X    = 0.45   # fraction of basket_w each side of basket centre (was 0.65)
_RIM_CROSS_LOOKBACK = 30     # frames to look back for above-rim detection (~1 s at 30 fps)
_RIM_ABOVE_MARGIN   = 0.0    # ball must be AT or below rim top — no margin above


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    a_area = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = a_area + b_area - inter
    return inter / union if union > 0 else 0.0


def _bbox_centre(b: tuple[float, ...]) -> tuple[float, float]:
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def _point_to_bbox_distance(point: tuple[float, float], bbox: tuple[float, ...]) -> float:
    """Shortest pixel distance from a point to a bbox (0 if the point is inside)."""
    x, y = point
    x1, y1, x2, y2 = bbox
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return (dx * dx + dy * dy) ** 0.5


def _identify_static_ball_centres(
    detections_by_frame: dict[int, list[TrackDetection]],
) -> list[tuple[float, float]]:
    """Cluster ball detection centres across the whole video.

    A cluster accumulating ≥ _STATIC_BALL_MIN_FRAMES detections within
    _STATIC_BALL_RADIUS_PX of a centroid is treated as a static off-court
    ball (gym equipment, spare balls, etc.). Returns cluster centroids.
    """
    clusters: list[list] = []   # each: [cx, cy, count]
    for fi in detections_by_frame:
        for d in detections_by_frame[fi]:
            if d.cls_id != _BALL_CLS:
                continue
            cx = (d.bbox[0] + d.bbox[2]) * 0.5
            cy = (d.bbox[1] + d.bbox[3]) * 0.5
            matched = False
            for c in clusters:
                if ((cx - c[0]) ** 2 + (cy - c[1]) ** 2) ** 0.5 <= _STATIC_BALL_RADIUS_PX:
                    n = c[2] + 1
                    c[0] = (c[0] * c[2] + cx) / n
                    c[1] = (c[1] * c[2] + cy) / n
                    c[2] = n
                    matched = True
                    break
            if not matched:
                clusters.append([cx, cy, 1])
    statics = [(c[0], c[1]) for c in clusters if c[2] >= _STATIC_BALL_MIN_FRAMES]
    if statics:
        logger.info(
            "Static-ball filter — found %d static-ball cluster(s): %s",
            len(statics),
            [(round(x), round(y)) for x, y in statics],
        )
    return statics


def _is_static_ball(
    ball_bbox: tuple[float, ...],
    static_centres: list[tuple[float, float]],
) -> bool:
    """True if a ball detection's centre falls inside any static cluster."""
    if not static_centres:
        return False
    cx = (ball_bbox[0] + ball_bbox[2]) * 0.5
    cy = (ball_bbox[1] + ball_bbox[3]) * 0.5
    for sx, sy in static_centres:
        if ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5 <= _STATIC_BALL_RADIUS_PX:
            return True
    return False


def build_consensus_basket(
    detections_by_frame: dict[int, list[TrackDetection]],
    min_conf: float = _CONSENSUS_BASKET_MIN_CONF,
) -> tuple[float, float, float, float] | None:
    """Aggregate Basket (cls 3) detections into a single stable median bbox.

    The basket is stationary, so taking the median of every coordinate
    across high-confidence Basket detections produces a robust consensus
    bbox even if a handful of frames have noisy boxes. Returns None if
    fewer than _CONSENSUS_BASKET_MIN_DETECTIONS detections are found.
    """
    xs1: list[float] = []; ys1: list[float] = []
    xs2: list[float] = []; ys2: list[float] = []
    for fi in detections_by_frame:
        for d in detections_by_frame[fi]:
            if d.cls_id != _BASKET_CLS or d.conf < min_conf:
                continue
            xs1.append(d.bbox[0]); ys1.append(d.bbox[1])
            xs2.append(d.bbox[2]); ys2.append(d.bbox[3])
    n = len(xs1)
    if n < _CONSENSUS_BASKET_MIN_DETECTIONS:
        return None
    xs1.sort(); ys1.sort(); xs2.sort(); ys2.sort()
    mid = n // 2
    bbox = (xs1[mid], ys1[mid], xs2[mid], ys2[mid])
    logger.info(
        "Consensus basket — built from %d detections: bbox=(%.0f, %.0f, %.0f, %.0f)",
        n, *bbox,
    )
    return bbox


# ── PS shot gate: ball must reach basket zone ──────────────────────────────
_PS_BALL_REACH_FRAMES = 45      # 1.5 s at 30 fps — shot reaches basket in ≤1.5 s
_PS_BASKET_REACH_MULT = 1.5     # ball must enter within N × basket_w of basket centre


def _ball_reaches_basket_zone(
    ps_frame: int,
    detections_by_frame: dict[int, list[TrackDetection]],
    consensus_basket: tuple[float, float, float, float] | None,
    static_ball_centres: list[tuple[float, float]],
    lookahead: int = _PS_BALL_REACH_FRAMES,
) -> bool:
    """True if a live ball enters basket proximity within `lookahead` frames of
    `ps_frame`. Gates PS events so passes and false reaches are not counted."""
    if consensus_basket is None:
        return True   # no basket detected — can't gate, allow
    bx1, by1, bx2, by2 = consensus_basket
    basket_cx = (bx1 + bx2) * 0.5
    basket_cy = (by1 + by2) * 0.5
    basket_w  = bx2 - bx1
    basket_h  = by2 - by1
    threshold = basket_w * _PS_BASKET_REACH_MULT
    # Ball must be at or above the basket centre vertically — filters out balls
    # rolling along the court near the basket during normal play.
    height_cutoff = basket_cy + basket_h * 0.5
    max_fi = max(detections_by_frame, default=ps_frame)
    for fi in range(ps_frame, min(ps_frame + lookahead + 1, max_fi + 1)):
        for d in detections_by_frame.get(fi, []):
            if d.cls_id != _BALL_CLS or _is_static_ball(d.bbox, static_ball_centres):
                continue
            bx = (d.bbox[0] + d.bbox[2]) * 0.5
            by = (d.bbox[1] + d.bbox[3]) * 0.5
            if by <= height_cutoff and ((bx - basket_cx) ** 2 + (by - basket_cy) ** 2) ** 0.5 <= threshold:
                return True
    return False


def _smooth_ball_detections(
    detections_by_frame: dict[int, list[TrackDetection]],
    alpha: float = 0.80,
) -> None:
    """Apply EWM smoothing to ball bbox positions in-place. Reduces YOLO jitter."""
    smoothed: tuple[float, float, float, float] | None = None
    for fi in sorted(detections_by_frame):
        for d in detections_by_frame[fi]:
            if d.cls_id != _BALL_CLS or d.track_id == -1:
                continue
            if smoothed is None:
                smoothed = d.bbox
            else:
                smoothed = tuple(  # type: ignore[assignment]
                    alpha * n + (1.0 - alpha) * o for n, o in zip(d.bbox, smoothed)
                )
                d.bbox = smoothed  # type: ignore[assignment]


def _ball_crosses_rim_from_above(
    ball_bbox: tuple[float, ...],
    basket_bbox: tuple[float, float, float, float],
    ball_cy_history: dict[int, list[float]],
    fi: int,
) -> bool:
    """True only when the ball transitions from above the rim to at/through it.

    Implements the bballvision / arturchichorro pattern: a make is registered
    only when all three conditions hold:

      1. Horizontal alignment — ball cx within ±_RIM_TIGHT_PAD_X × basket_w
         of basket centre. Balls outside the rim's horizontal footprint cannot
         have gone through it (near-misses, wide passes beside the basket).

      2. Ball is at or near rim level now — cy >= basket_y1 - _RIM_ABOVE_MARGIN
         × basket_h. The ball has actually descended to the rim, not just
         arced past somewhere nearby at a higher altitude.

      3. Ball was above the rim recently — within _RIM_CROSS_LOOKBACK frames,
         at least one ball detection had cy < basket_y1. Confirms the ball
         came from above rather than having been held at rim level throughout.

    This naturally handles:
      • Jump shots: ball arcs up (cy < basket_y1), peaks, then descends
        through the rim (cy crosses basket_y1).
      • Dunks: player holds ball above the rim (cy < basket_y1), drives it
        down through (cy crosses basket_y1). No arc above the basket needed.
      • Near-misses: ball's cy never reaches basket_y1 (passes just above the
        rim) — condition 2 rejects them.
      • Balls held near basket: cy stays above basket_y1 the whole time —
        condition 3's "ball was above" becomes permanent True, but condition 2
        rejects them if cy hasn't actually crossed the rim top yet.
    """
    bx1, by1, bx2, by2 = basket_bbox
    bw = bx2 - bx1
    bh = by2 - by1
    basket_cx = (bx1 + bx2) * 0.5
    cx = (ball_bbox[0] + ball_bbox[2]) * 0.5
    cy = (ball_bbox[1] + ball_bbox[3]) * 0.5

    # 1. Tight horizontal alignment
    if abs(cx - basket_cx) > bw * _RIM_TIGHT_PAD_X:
        return False

    # 2. Ball must be at or near rim level (has descended to the rim)
    if cy < by1 - bh * _RIM_ABOVE_MARGIN:
        return False

    # 3. Ball was above the rim recently (came from above, shot/dunk arc)
    for past_fi in range(max(0, fi - _RIM_CROSS_LOOKBACK), fi):
        for past_cy in ball_cy_history.get(past_fi, []):
            if past_cy < by1:
                return True

    return False
