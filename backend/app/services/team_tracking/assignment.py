"""Seed-frame selection + ReID-driven track → team assignment."""
from __future__ import annotations

import logging

import cv2
import numpy as np

from .reid import (
    aggregate_embeddings,
    aggregate_exemplars,
    compute_embedding,
    cosine_similarity,
    max_similarity_to_set,
)
from .tracker import crop_bbox
from .types import (
    _PLAYER_CLS,
    TeamAssignment,
    TeamLabel,
    TrackDetection,
    TrackProfile,
)

logger = logging.getLogger(__name__)

# Minimum max-cosine similarity for a ReID match to count. Below this, the
# track is left unassigned (drawn in grey rather than miscoloured).
_REID_THRESHOLD = 0.65


def _get_exemplars(prof: TrackProfile) -> list[np.ndarray]:
    """Return the appearance exemplar list for a profile.

    Falls back to a single averaged embedding for profiles that were pickled
    before the exemplars field was added.
    """
    exemplars: list[np.ndarray] = getattr(prof, "exemplars", None) or []
    if not exemplars and prof.embedding is not None and prof.embedding.size > 0:
        return [prof.embedding]
    return exemplars

# Skip very small crops — torso features are unreliable below ~80 px tall.
_MIN_CROP_HEIGHT = 60
# Larger crop budget per track in Phase 1 — feeds into exemplar selection
# (we keep the top 8 most-diverse, see reid.EXEMPLAR_CAP).
_MAX_CROPS_PER_TRACK = 32

# Spatial inheritance: if a SKIPPED track (margin too small) has its last
# Phase 1 bbox centroid within this distance of the best-matching seed
# identity, inherit that identity anyway. Position disambiguates appearance
# ambiguity when two players look similar across viewing angles.
_SPATIAL_INHERIT_MAX_DIST = 200.0  # pixels




def _avg_velocity_px(
    bboxes: list[tuple[float, float, float, float]],
    frames: list[int],
) -> float:
    """Average per-frame pixel displacement of bbox centres. Used to scale
    the spatial inheritance / ghost radius for fast-moving players."""
    if len(bboxes) < 2:
        return 0.0
    centres = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in bboxes]
    total_d = 0.0
    total_dt = 0
    for (c1, c2), (f1, f2) in zip(zip(centres, centres[1:]), zip(frames, frames[1:])):
        dt = max(1, f2 - f1)
        d = ((c2[0] - c1[0]) ** 2 + (c2[1] - c1[1]) ** 2) ** 0.5
        total_d += d
        total_dt += dt
    return total_d / total_dt if total_dt > 0 else 0.0


def _bbox_iou(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union (IoU) of two bounding boxes (x1, y1, x2, y2)."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_area = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def pick_seed_frame(
    detections_by_frame: dict[int, list[TrackDetection]],
    expected_players: int,
    frame_width: int | None = None,
    frame_height: int | None = None,
    min_players: int | None = None,
    valid_track_ids: set[int] | None = None,
    exclude_frames: set[int] | None = None,
) -> int | None:
    """Pick the best frame to ask the user to seed from using a multi-factor quality heuristic."""
    if not detections_by_frame:
        return None

    best_score: float = -99999.0
    best_frame: int | None = None
    target = expected_players * 2

    for fi in sorted(detections_by_frame):
        if exclude_frames and fi in exclude_frames:
            continue

        # Gather player detections with valid track_id >= 0
        players = [d for d in detections_by_frame[fi] if d.cls_id == _PLAYER_CLS and d.track_id >= 0]

        # Optionally restrict to tracks we have enough crops for
        if valid_track_ids is not None:
            players = [p for p in players if p.track_id in valid_track_ids]

        # Dedup by track_id
        seen_tids = set()
        unique_players = []
        for p in players:
            if p.track_id not in seen_tids:
                seen_tids.add(p.track_id)
                unique_players.append(p)
        players = unique_players
        n = len(players)
        if n == 0:
            continue

        # Skip frames that don't meet the minimum player requirement
        if min_players is not None and n < min_players:
            continue

        # 1. Base Score (rewards target player count, penalizes extra detections slightly)
        if n <= target:
            base_score = float(n)
        else:
            base_score = float(target - 0.25 * (n - target))

        # 2. Edge Clipping Penalty (penalize players too close to borders)
        edge_clipping_penalty = 0.0
        if frame_width is not None and frame_height is not None:
            margin_x = 15.0
            margin_y = 15.0
            clipped_count = 0
            for p in players:
                x1, y1, x2, y2 = p.bbox
                if x1 < margin_x or y1 < margin_y or x2 > (frame_width - margin_x) or y2 > (frame_height - margin_y):
                    clipped_count += 1
            edge_clipping_penalty = 0.5 * clipped_count

        # 4. Resolution Reward (prefer larger player boxes/closer to camera)
        avg_height = sum(p.bbox[3] - p.bbox[1] for p in players) / n
        size_reward = avg_height * 0.002

        # 5. Confidence Reward (prefer clearer/more confident detections)
        avg_conf = sum(p.conf for p in players) / n
        conf_reward = avg_conf * 0.5

        # 6. Temporal Bias (micro tie-breaker — earlier frames preferred)
        temporal_bias = -fi * 1e-6

        # 7. Overlap Penalty (prefer frames where players are clearly separated)
        overlap_penalty = 0.0
        if n > 1:
            bboxes = [p.bbox for p in players]
            for i in range(n):
                for j in range(i + 1, n):
                    iou = _bbox_iou(bboxes[i], bboxes[j])
                    if iou > 0.05:
                        overlap_penalty += 2.0 * iou

        # Calculate final score
        score = base_score - edge_clipping_penalty + size_reward + conf_reward - overlap_penalty + temporal_bias

        if score > best_score:
            best_score = score
            best_frame = fi

    return best_frame


def pick_top_n_seed_frames(
    detections_by_frame: dict[int, list[TrackDetection]],
    expected_players: int,
    n: int = 10,
    frame_width: int | None = None,
    frame_height: int | None = None,
    valid_track_ids: set[int] | None = None,
) -> list[int]:
    """Return up to N temporally-diverse high-quality frame indices for the candidates strip.

    The video is divided into N equal segments; the best-scoring frame from each
    segment is returned. This ensures the user sees coverage across the whole clip
    rather than N frames clustered at the start.
    """
    if not detections_by_frame:
        return []

    all_frames = sorted(detections_by_frame)
    total = len(all_frames)
    segments = min(n, total)
    seg_size = max(1, total // segments)

    target = expected_players * 2
    result: list[int] = []

    for seg_idx in range(segments):
        seg_start = seg_idx * seg_size
        seg_end   = seg_start + seg_size if seg_idx < segments - 1 else total
        seg_frames = all_frames[seg_start:seg_end]

        best_score: float = -99999.0
        best_fi: int | None = None

        for fi in seg_frames:
            players = [d for d in detections_by_frame[fi] if d.cls_id == _PLAYER_CLS and d.track_id >= 0]
            if valid_track_ids is not None:
                players = [p for p in players if p.track_id in valid_track_ids]

            seen: set[int] = set()
            unique: list = []
            for p in players:
                if p.track_id not in seen:
                    seen.add(p.track_id)
                    unique.append(p)
            players = unique
            npl = len(players)
            if npl == 0:
                continue

            base = float(npl) if npl <= target else float(target - 0.25 * (npl - target))
            avg_h = sum(p.bbox[3] - p.bbox[1] for p in players) / npl
            score = base + avg_h * 0.002 + sum(p.conf for p in players) / npl * 0.5

            if frame_width and frame_height:
                mx, my = 15.0, 15.0
                clipped = sum(
                    1 for p in players
                    if p.bbox[0] < mx or p.bbox[1] < my
                    or p.bbox[2] > frame_width - mx or p.bbox[3] > frame_height - my
                )
                score -= 0.5 * clipped

            if score > best_score:
                best_score = score
                best_fi = fi

        if best_fi is not None:
            result.append(best_fi)

    return result


def annotate_seed_bboxes(
    profiles: dict[int, TrackProfile],
    seed_detections: list[TrackDetection],
) -> None:
    """Mark which tracks are visible in the seed frame + record the bbox."""
    for det in seed_detections:
        if det.cls_id != _PLAYER_CLS or det.track_id < 0:
            continue
        prof = profiles.get(det.track_id)
        if prof is None:
            continue
        prof.visible_in_seed_frame = True
        prof.seed_bbox = det.bbox


def build_seed_exemplars(
    profiles: dict[int, TrackProfile],
    seed_choices: dict[int, TeamLabel | None],
) -> dict[int, tuple[list[np.ndarray], TeamLabel]]:
    """Return {seed_track_id: (exemplar_list, team_label)} — the gallery
    each seeded player carries into Phase 2.

    Used by the per-detection identity matcher in `identity.py`. The
    matcher takes max(cosine_sim) across exemplars per seed, which is
    significantly more discriminative than matching against a single
    averaged vector when players move through varied poses.
    """
    out: dict[int, tuple[list[np.ndarray], TeamLabel]] = {}
    for tid, label in seed_choices.items():
        if label is None:
            continue
        prof = profiles.get(tid)
        if prof is None:
            continue
        exemplars = _get_exemplars(prof)
        if not exemplars:
            continue
        out[tid] = (exemplars, label)
    return out


def _build_latest_centroids(
    fixed: dict[int, tuple[int, "TeamLabel"]],
    profiles: dict[int, TrackProfile],
) -> dict[int, tuple[float, float]]:
    """Return the latest-known bbox centroid for each identity across ALL assigned tracks.

    The seed track for a given identity often goes inactive early in the video.
    Using only the seed track's last bbox gives a stale reference that misses
    late-video reappearances (e.g. the shooter near the basket at frame 290).
    This function takes the latest frame across every track mapped to the same
    identity so spatial proximity checks stay accurate.
    """
    centroid: dict[int, tuple[float, float]] = {}
    latest_frame: dict[int, int] = {}
    for track_id, (identity_tid, _) in fixed.items():
        prof = profiles.get(track_id)
        if not prof or not prof.bboxes or not prof.frames:
            continue
        last_fi = prof.frames[-1]
        if identity_tid not in latest_frame or last_fi > latest_frame[identity_tid]:
            lb = prof.bboxes[-1]
            centroid[identity_tid] = ((lb[0] + lb[2]) * 0.5, (lb[1] + lb[3]) * 0.5)
            latest_frame[identity_tid] = last_fi
    return centroid


def _run_spatial_inheritance_pass(
    fixed: dict[int, tuple[int, "TeamLabel"]],
    profiles: dict[int, TrackProfile],
    seed_galleries: dict[int, tuple[list[np.ndarray], "TeamLabel"]],
    fixed_last_centroid: dict[int, tuple[float, float]],
    min_sim: float,
) -> None:
    """One pass of spatial inheritance. Mutates `fixed` in place.

    For each unassigned track, finds the best-matching seed identity by
    appearance and assigns it if the track's last bbox is within
    `_SPATIAL_INHERIT_MAX_DIST` px of that identity's latest centroid.
    """
    for track_id, prof in profiles.items():
        if track_id in fixed or not prof.bboxes:
            continue
        exemplars = _get_exemplars(prof)
        if not exemplars:
            continue
        best_seed_tid, best_team, best_sim, _ = _best_seed_match(exemplars, seed_galleries)
        if best_seed_tid is None or best_sim < min_sim:
            continue
        centroid = fixed_last_centroid.get(best_seed_tid)
        if centroid is None:
            continue
        lb = prof.bboxes[-1]
        tx = (lb[0] + lb[2]) * 0.5
        ty = (lb[1] + lb[3]) * 0.5
        dist = ((tx - centroid[0]) ** 2 + (ty - centroid[1]) ** 2) ** 0.5
        if dist > _SPATIAL_INHERIT_MAX_DIST:
            continue
        fixed[track_id] = (best_seed_tid, best_team)
        logger.info(
            "Spatial inheritance — track %d → identity #%d team=%s (sim=%.3f dist=%.1f px)",
            track_id, best_seed_tid, best_team, best_sim, dist,
        )


def assign_all_tracks_offline(
    profiles: dict[int, TrackProfile],
    seed_choices: dict[int, TeamLabel | None],
    seed_galleries: dict[int, tuple[list[np.ndarray], TeamLabel]],
    min_sim: float = 0.65,
    min_margin: float = 0.12,
) -> dict[int, tuple[int, TeamLabel]]:
    """Return a fixed assignment for every track seen in Phase 1.

    Seeded tracks are locked to the user's choice. All other tracks are
    matched against seed_galleries using their full Phase 1 exemplar
    gallery — one definitive decision per track, never revisited during
    Phase 2 rendering. Tracks below min_sim or with insufficient margin
    stay unmapped and render grey.

    Returns {track_id: (identity_tid, team)}.
    """
    fixed: dict[int, tuple[int, TeamLabel]] = {}

    for track_id, label in seed_choices.items():
        if label is not None:
            fixed[track_id] = (track_id, label)

    for track_id, prof in profiles.items():
        if track_id in fixed:
            continue
        exemplars = _get_exemplars(prof)
        if not exemplars:
            continue

        best_seed_tid, best_team, best_sim, runner_up_sim = _best_seed_match(
            exemplars, seed_galleries,
        )
        if best_seed_tid is None:
            continue
        margin = best_sim - runner_up_sim
        if best_sim < min_sim or margin < min_margin:
            logger.debug(
                "Offline assignment SKIPPED — track %d: sim=%.3f margin=%.3f",
                track_id, best_sim, margin,
            )
            continue
        fixed[track_id] = (best_seed_tid, best_team)
        logger.info(
            "Offline assignment — track %d → identity #%d team=%s (sim=%.3f, margin=%.3f)",
            track_id, best_seed_tid, best_team, best_sim, margin,
        )

    # Pass 3a: spatial inheritance using seed-only centroids.
    # Assigns tracks that are spatially close to where a known identity was
    # last seen (using the seed track's Phase-1 profile bbox at this stage).
    centroid_pass1 = _build_latest_centroids(fixed, profiles)
    _run_spatial_inheritance_pass(fixed, profiles, seed_galleries, centroid_pass1, min_sim)

    # Pass 3b: rebuild centroids from ALL tracks now assigned (including those
    # added in 3a, which may have late-video positions near the basket). Then
    # run spatial inheritance again to catch tracks that were too far from seed
    # centroids but close to the updated centroids.
    # Example: track 173 (assigned in 3a, last seen at frame ~310 near basket)
    # updates identity 5's centroid. Track 108 (last seen ~252, also near basket)
    # is now within range and gets correctly assigned to identity 5 Team A.
    centroid_pass2 = _build_latest_centroids(fixed, profiles)
    _run_spatial_inheritance_pass(fixed, profiles, seed_galleries, centroid_pass2, min_sim)

    a_count = sum(1 for _, t in fixed.values() if t == "A")
    b_count = sum(1 for _, t in fixed.values() if t == "B")
    seed_count = sum(1 for v in seed_choices.values() if v is not None)
    logger.info(
        "Offline assignment complete — %d/%d tracks assigned (A=%d, B=%d, seed-locked=%d)",
        len(fixed), len(profiles), a_count, b_count, seed_count,
    )
    return fixed


def _best_seed_match(
    exemplars: list[np.ndarray],
    seed_galleries: dict[int, tuple[list[np.ndarray], TeamLabel]],
) -> tuple[int | None, TeamLabel | None, float, float]:
    """Find the seed gallery best matching the exemplar list.

    Returns (seed_tid, team, best_sim, runner_up_sim). Uses max cosine
    similarity across all exemplars vs each gallery (same primitive as
    the per-frame identify_with_margin path).
    """
    scores: dict[int, tuple[float, TeamLabel]] = {}
    for seed_tid, (gallery, team) in seed_galleries.items():
        sim = max(max_similarity_to_set(e, gallery) for e in exemplars)
        scores[seed_tid] = (sim, team)

    if not scores:
        return None, None, 0.0, 0.0

    ranked = sorted(scores.items(), key=lambda kv: kv[1][0], reverse=True)
    best_tid, (best_sim, best_team) = ranked[0]
    runner_up_sim = ranked[1][1][0] if len(ranked) > 1 else 0.0
    return best_tid, best_team, best_sim, runner_up_sim




def assign_teams(
    profiles: dict[int, TrackProfile],
    seed_choices: dict[int, TeamLabel | None],
) -> dict[int, TeamAssignment]:
    """Build the team roster from ONLY the user-seeded tracks."""
    assignments: dict[int, TeamAssignment] = {}
    for tid, label in seed_choices.items():
        if label is None:
            assignments[tid] = TeamAssignment(tid, None, "skip")
            continue
        prof = profiles.get(tid)
        confidence = 1.0 if (prof and prof.embedding is not None and prof.embedding.size > 0) else None
        assignments[tid] = TeamAssignment(tid, label, "seed", confidence=confidence)
    return assignments


# ── Jersey colour auto-assign ────────────────────────────────────────────────────

def _jersey_colour_feature(crop: np.ndarray) -> np.ndarray | None:
    """Extract a 3-D circular-HSV feature vector from the torso band of a player crop.

    Uses circular encoding for hue (cos/sin) to handle red jerseys that straddle
    hue=0 and hue=180, plus normalised saturation as the third dimension.
    Returns None if the torso region has too few coloured pixels to be reliable.
    """
    h = crop.shape[0]
    torso = crop[h // 4 : 3 * h // 4, :]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    # Exclude very dark (shadows) and very low-saturation (white/grey) pixels
    mask = (hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40)
    if int(mask.sum()) < 50:
        return None
    hue_rad = hsv[:, :, 0][mask].astype(float) * np.pi / 90.0  # [0,180] → [0, 2π]
    cos_h = float(np.mean(np.cos(hue_rad)))
    sin_h = float(np.mean(np.sin(hue_rad)))
    sat   = float(np.mean(hsv[:, :, 1][mask])) / 128.0          # normalised 0→~2
    return np.array([cos_h, sin_h, sat], dtype=np.float32)


def auto_assign_by_jersey_colour(
    profiles: dict[int, TrackProfile],
    min_confidence: float = 1.5,
    min_crops: int = 5,
) -> tuple[dict[int, TeamLabel | None] | None, float]:
    """Attempt to auto-assign tracks to teams A/B by jersey colour clustering.

    Returns ``(seed_choices, confidence)`` when confident, or
    ``(None, confidence)`` when colours are too similar to distinguish.
    ``seed_choices`` maps every track with enough data to "A", "B", or None
    (= skip, e.g. referee / spectator when only one track in a cluster).
    """
    track_features: dict[int, np.ndarray] = {}
    for tid, prof in profiles.items():
        feats = [_jersey_colour_feature(c) for c in prof.crops if c.size > 0]
        feats = [f for f in feats if f is not None]
        if len(feats) < min_crops:
            continue
        track_features[tid] = np.mean(np.stack(feats), axis=0)

    if len(track_features) < 2:
        logger.info("Auto-assign: only %d usable tracks — cannot cluster", len(track_features))
        return None, 0.0

    track_ids = list(track_features.keys())
    data = np.stack([track_features[t] for t in track_ids], axis=0)  # (N, 3)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        data, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS,
    )
    labels = labels.flatten()  # shape (N,)

    # Confidence = between-cluster distance / mean within-cluster distance
    between = float(np.linalg.norm(centers[0] - centers[1]))
    within_dists = [float(np.linalg.norm(data[i] - centers[labels[i]])) for i in range(len(data))]
    within = float(np.mean(within_dists)) if within_dists else 1e-6
    confidence = between / (within + 1e-6)

    logger.info(
        "Auto-assign: %d tracks clustered — between=%.3f within=%.3f confidence=%.2f (threshold %.1f)",
        len(track_ids), between, within, confidence, min_confidence,
    )

    if confidence < min_confidence:
        logger.info("Auto-assign: confidence %.2f < %.1f — falling back to manual", confidence, min_confidence)
        return None, confidence

    # Assign cluster 0 → "A", cluster 1 → "B".
    # Tracks are labelled None (skip) only if their cluster has just one member —
    # that track is likely a referee with a uniquely distinct jersey.
    cluster_counts = [int(np.sum(labels == k)) for k in range(2)]
    seed_choices: dict[int, TeamLabel | None] = {}
    team_map: dict[int, TeamLabel | None] = {0: "A", 1: "B"}
    for idx, tid in enumerate(track_ids):
        cluster = int(labels[idx])
        label: TeamLabel | None = team_map[cluster] if cluster_counts[cluster] > 1 else None
        seed_choices[tid] = label

    counts_a = sum(1 for v in seed_choices.values() if v == "A")
    counts_b = sum(1 for v in seed_choices.values() if v == "B")
    logger.info("Auto-assign: A=%d B=%d skip=%d confidence=%.2f",
                counts_a, counts_b,
                sum(1 for v in seed_choices.values() if v is None),
                confidence)
    return seed_choices, confidence
