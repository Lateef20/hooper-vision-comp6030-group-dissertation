"""Team-mode pipeline orchestrator.

Two phases, each callable from the video router:
  • `run_team_mode_phase_1`  — scan, build seed frame + per-track profiles
  • `run_team_mode_phase_2`  — propagate team assignments, render annotated MP4
"""
from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from app.services.jobs import open_video_writer

from .assignment import (
    annotate_seed_bboxes,
    assign_all_tracks_offline,
    assign_teams,
    build_seed_exemplars,
    pick_seed_frame,
)
from .bbox_interpolation import interpolate_player_bboxes
from .tracklet_linking import coalesce_tracklet_identities, link_orphan_tracklets
from .reid import aggregate_embeddings, aggregate_exemplars, compute_embedding
from .rendering import (
    _BALL_INTERP_MAX_GAP,
    _count_gaps,
    _draw_frame_team_overlay,
    _interpolate_ball_positions,
    _rewrite_with_scoreboard,
)
from .scoring import attribute_shots_and_makes, running_score_at
from .scoring_helpers import _iou, build_consensus_basket, _smooth_ball_detections
from .tracker import crop_bbox, iter_tracked_frames
from .types import (
    _BALL_CLS,
    _PLAYER_CLS,
    _SHOOT_CLS,
    GameType,
    ScoreEvent,
    TeamAssignment,
    TeamLabel,
    TrackDetection,
    TrackProfile,
    TrackStats,
    players_per_team,
)

logger = logging.getLogger(__name__)

# Scan the full video in Phase 1 (None = no limit).
PHASE_1_SCAN_FRAMES: int | None = None

# Crop sampling: collect one player crop every N frames *per track*.
_PHASE1_CROPS_SAMPLE_N = 10
# Max crops to keep per track before computing exemplars.
_PHASE1_MAX_CROPS_PER_TRACK = 64
# Minimum crop samples a track must have to appear in the seed frame.
# Crops are sampled every 10 frames for detections with bbox_height ≥60px.
# 2 crops ≈ player visible for ~20 frames (0.7 s at 30 fps).
# Kept low to reduce sensitivity to minor tracking differences between runs.
_MIN_SEED_CROPS = 2

# Module-level slot for the currently-attached per-job FileHandler.
_ACTIVE_LOG_HANDLER: logging.FileHandler | None = None


class _LogNoiseFilter(logging.Filter):
    """Per-job log file filter.

    Keeps ALL records from this project's own loggers (`app.*`) at any
    level (including DEBUG). Drops below-INFO records from chatty external
    libraries so the log file stays scannable.
    """
    _PROJECT_PREFIXES = ("app.", "__main__")
    _NOISY_PREFIXES = (
        "ultralytics", "PIL", "urllib3", "matplotlib",
        "torch", "torchvision", "torchreid",
        "uvicorn.access",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        name = record.name
        if any(name.startswith(p) for p in self._PROJECT_PREFIXES):
            return True
        if any(name.startswith(p) for p in self._NOISY_PREFIXES):
            return record.levelno >= logging.INFO
        return True


# IoU at which two seed-frame bboxes are considered duplicates.
_SEED_DEDUP_IOU = 0.5

# Minimum crop height (px) for Phase 1 crop collection.
_MIN_CROP_H = 60


# ── Phase 1 result ──────────────────────────────────────────────────────────────

@dataclass
class SeedPlayer:
    """One bbox the user can click on in the seed frame."""
    track_id: int
    bbox: tuple[float, float, float, float]
    crop_path: str   # filesystem path to the cropped JPEG written for the UI


@dataclass
class TeamModePhase1Result:
    seed_frame_path:   str
    seed_frame_index:  int
    seed_players:      list[SeedPlayer]
    profiles_blob:     bytes          # pickled profile dict carried via the job dict
    detections_blob:   bytes          # pickled per-frame detections for Phase 2 reuse


@dataclass
class TeamModePhase2Result:
    output_path:   str
    events:        list[ScoreEvent]
    stats:         dict[int, TrackStats]
    assignments:   dict[int, TeamAssignment]
    final_score:   tuple[int, int]
    fps:           float
    width:         int
    height:        int
    # Path to the per-job log file written under
    # `replays/team_tracking_logs/{job_id}.log`.
    log_file:      str | None = None
    # Maps sequential player number (1, 2, 3…) → original BoT-SORT seed track_id.
    # Used by the router to look up `player_{original_tid}.jpg` crop files while
    # displaying the clean sequential label to the user.
    crop_id_map:   dict[int, int] = field(default_factory=dict)
    # All accepted PS shot attempt events — each has {frame, team, identity}.
    # Includes both makes and misses; the router combines with ScoreEvents to
    # produce a unified shot log with MAKE/MISS outcomes.
    shot_attempts: list[dict] = field(default_factory=list)


# ── Ball refinement ──────────────────────────────────────────────────────────────

def _run_ball_refinement(
    detections_by_frame: dict[int, list[TrackDetection]],
    video_path: str,
    frame_height: int,
    on_cancel_check: Callable[[], bool] | None = None,
) -> bool:
    """Replace Phase-1 ball detections with v2-model results, smoothed with
    BallKalmanFilter. Returns True if the v2 model was found and ran.

    The v2 detector (YOLOv11l, 3-class, mAP 0.982) is purpose-built for
    ball/player/basket and outperforms the 5-class model's ball class. It runs
    as model.predict() (no tracker state) on every frame after Phase 1 completes,
    so Phase 1 team assignment is unaffected.
    """
    v2_path = (
        Path(__file__).resolve().parent.parent.parent.parent
        / "models" / "player_and_ball_detector_v2.pt"
    )
    if not v2_path.exists():
        logger.warning(
            "Ball refinement: %s not found — keeping 5-class ball detections",
            v2_path.name,
        )
        return False

    logger.info("Ball refinement — loading %s", v2_path.name)

    # Strip Phase-1 ball detections — the 5-class ball class is replaced entirely.
    for fi in detections_by_frame:
        detections_by_frame[fi] = [
            d for d in detections_by_frame[fi] if d.cls_id != _BALL_CLS
        ]

    # ── v2 detection scan ─────────────────────────────────────────────────────
    v2 = YOLO(str(v2_path))
    ball_cls_v2 = next((k for k, v in v2.names.items() if "ball" in v.lower()), 0)
    logger.info(
        "Ball refinement — v2 ball class index: %d (%s)",
        ball_cls_v2, v2.names.get(ball_cls_v2),
    )

    cap = cv2.VideoCapture(video_path)
    fi = 0
    ball_count = 0
    try:
        while True:
            if on_cancel_check and on_cancel_check():
                logger.info("Ball refinement scan cancelled at frame %d", fi)
                break
            ok, frame = cap.read()
            if not ok:
                break
            results = v2.predict(frame, verbose=False, conf=0.05, classes=[ball_cls_v2])
            if results and results[0].boxes is not None:
                for box in results[0].boxes:
                    conf = float(box.conf[0])
                    if conf < 0.05:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    detections_by_frame.setdefault(fi, []).append(TrackDetection(
                        frame=fi,
                        track_id=-1,
                        cls_id=_BALL_CLS,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        conf=conf,
                    ))
                    ball_count += 1
            fi += 1
    finally:
        cap.release()

    del v2
    gc.collect()
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass
    logger.info(
        "Ball refinement — v2 scan: %d ball detections across %d frames",
        ball_count, fi,
    )

    return True


# ── Phase 1 ─────────────────────────────────────────────────────────────────────

def run_team_mode_phase_1(
    video_path: str,
    seed_dir: Path,
    game_type: GameType,
    on_progress: Callable[[int, int], None] | None = None,
    on_cancel_check: Callable[[], bool] | None = None,
) -> TeamModePhase1Result:
    """Scan the full video, build per-track crop galleries inline, pick a seed
    frame, write the seed JPEG + per-player crops. Returns blobs Phase 2 needs."""
    import pickle

    seed_dir.mkdir(parents=True, exist_ok=True)
    expected = players_per_team(game_type)

    detections_by_frame: dict[int, list[TrackDetection]] = {}
    frame_w, frame_h = None, None

    profiles: dict[int, TrackProfile] = {}
    last_crop_frame: dict[int, int] = {}

    for fi, frame, dets in iter_tracked_frames(
        video_path,
        max_frames=PHASE_1_SCAN_FRAMES,
        on_progress=on_progress,
        on_cancel_check=on_cancel_check,
    ):
        if frame_w is None:
            frame_h, frame_w = frame.shape[:2]
        detections_by_frame[fi] = dets

        for det in dets:
            if det.cls_id != _PLAYER_CLS or det.track_id < 0:
                continue
            crop_h = det.bbox[3] - det.bbox[1]
            if crop_h < _MIN_CROP_H:
                continue
            last_fi = last_crop_frame.get(det.track_id, fi - _PHASE1_CROPS_SAMPLE_N)
            if fi - last_fi < _PHASE1_CROPS_SAMPLE_N:
                continue
            crop = crop_bbox(frame, det.bbox)
            if crop is None or crop.size == 0:
                continue
            prof = profiles.setdefault(det.track_id, TrackProfile(track_id=det.track_id))
            if len(prof.crops) >= _PHASE1_MAX_CROPS_PER_TRACK:
                continue
            prof.crops.append(crop)
            prof.bboxes.append(det.bbox)
            prof.frames.append(fi)
            last_crop_frame[det.track_id] = fi

    if not detections_by_frame:
        raise RuntimeError("No frames tracked during Phase 1 — video may be empty or invalid.")

    for prof in profiles.values():
        embs = [compute_embedding(c) for c in prof.crops]
        prof.embedding = aggregate_embeddings(embs)
        prof.exemplars = aggregate_exemplars(embs)

    total_frames = max(detections_by_frame) + 1
    total_crops = sum(len(p.crops) for p in profiles.values())
    logger.info(
        "Phase 1 — scanned %d frames, %d tracks, %d total crops collected",
        total_frames, len(profiles), total_crops,
    )

    valid_tids = {tid for tid, prof in profiles.items() if len(prof.crops) >= _MIN_SEED_CROPS}
    # Require one full team + at least one opponent (expected+1), not both full
    # teams simultaneously (expected*2). For 5v5 the old threshold was 10 players
    # visible in one frame — almost never achievable on amateur side-on footage.
    seed_frame_idx = pick_seed_frame(
        detections_by_frame,
        expected_players=expected,
        frame_width=frame_w,
        frame_height=frame_h,
        min_players=max(expected, expected + 1),
        valid_track_ids=valid_tids,
    )
    if seed_frame_idx is None:
        # fallback: drop min_players constraint but keep valid_track_ids
        seed_frame_idx = pick_seed_frame(
            detections_by_frame, expected_players=expected,
            frame_width=frame_w, frame_height=frame_h,
            valid_track_ids=valid_tids,
        )
    if seed_frame_idx is None:
        logger.warning(
            "Phase 1 — no suitable seed frame found; falling back to frame 0. "
            "Check that player detections exist in this video."
        )
        seed_frame_idx = 0

    cap_seed = cv2.VideoCapture(video_path)
    cap_seed.set(cv2.CAP_PROP_POS_FRAMES, seed_frame_idx)
    ret, seed_frame = cap_seed.read()
    cap_seed.release()
    if not ret or seed_frame is None:
        raise RuntimeError(f"Could not read seed frame {seed_frame_idx} from video")

    seed_path = seed_dir / "seed_frame.jpg"
    cv2.imwrite(str(seed_path), seed_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    logger.info("Phase 1 — picked seed frame %d, wrote %s", seed_frame_idx, seed_path.name)

    annotate_seed_bboxes(profiles, detections_by_frame.get(seed_frame_idx, []))

    seed_candidates: list[tuple[SeedPlayer, int]] = []
    for tid, prof in profiles.items():
        if not prof.visible_in_seed_frame or prof.seed_bbox is None:
            continue
        if len(prof.crops) < _MIN_SEED_CROPS:   # skip ghost / brief false-positive tracks
            continue
        x1, y1, x2, y2 = prof.seed_bbox
        h, w = seed_frame.shape[:2]
        x1i = max(0, int(x1)); y1i = max(0, int(y1))
        x2i = min(w, int(x2)); y2i = min(h, int(y2))
        if x2i <= x1i or y2i <= y1i:
            continue
        crop = seed_frame[y1i:y2i, x1i:x2i]
        crop_path = seed_dir / f"player_{tid}.jpg"
        cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        seed_candidates.append((
            SeedPlayer(track_id=tid, bbox=prof.seed_bbox, crop_path=str(crop_path)),
            len(prof.crops),
        ))

    seed_candidates.sort(key=lambda pq: pq[1], reverse=True)
    seed_players: list[SeedPlayer] = []
    suppressed: list[int] = []
    for cand, quality in seed_candidates:
        if any(_iou(cand.bbox, kept.bbox) >= _SEED_DEDUP_IOU for kept in seed_players):
            suppressed.append(cand.track_id)
            continue
        seed_players.append(cand)
    if suppressed:
        logger.info(
            "Seed dedup — suppressed %d duplicate seed bbox(es) by IoU >= %.2f: tracks %s",
            len(suppressed), _SEED_DEDUP_IOU, suppressed,
        )

    seed_players.sort(key=lambda p: p.bbox[0])

    for prof in profiles.values():
        prof.crops = []

    return TeamModePhase1Result(
        seed_frame_path=str(seed_path),
        seed_frame_index=seed_frame_idx,
        seed_players=seed_players,
        profiles_blob=pickle.dumps(profiles),
        detections_blob=pickle.dumps(detections_by_frame),
    )


# ── Phase 2 ─────────────────────────────────────────────────────────────────────

def run_team_mode_phase_2(
    video_path: str,
    output_path: str,
    profiles_blob: bytes,
    phase1_detections_blob: bytes,
    seed_choices: dict[int, TeamLabel | None],
    game_type: GameType,
    on_progress: Callable[[int, int], None] | None = None,
    on_cancel_check: Callable[[], bool] | None = None,
    frame_callback: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> TeamModePhase2Result:
    """Resume tracking from the start, propagate teams, write annotated MP4."""
    import pickle

    global _ACTIVE_LOG_HANDLER
    root_logger = logging.getLogger()
    if _ACTIVE_LOG_HANDLER is not None:
        try:
            root_logger.removeHandler(_ACTIVE_LOG_HANDLER)
            _ACTIVE_LOG_HANDLER.close()
        except Exception:
            pass
        _ACTIVE_LOG_HANDLER = None

    _existing_root_handlers = list(root_logger.handlers)
    for h in _existing_root_handlers:
        if not hasattr(h, "_hoops_prior_level"):
            h._hoops_prior_level = h.level     # type: ignore[attr-defined]
        if h.level == logging.NOTSET:
            h.setLevel(root_logger.level if root_logger.level != logging.NOTSET else logging.INFO)

    log_dir = Path(output_path).parent / "team_tracking_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / f"{Path(output_path).stem}.log"
    file_handler = logging.FileHandler(str(log_file_path), mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    ))
    file_handler.addFilter(_LogNoiseFilter())
    _prior_root_level = root_logger.level
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    _ACTIVE_LOG_HANDLER = file_handler
    logger.info("Per-job log file: %s (level=DEBUG, scope=root)", log_file_path)

    profiles = pickle.loads(profiles_blob)
    phase1_dets: dict[int, list[TrackDetection]] = pickle.loads(phase1_detections_blob)

    assignments = assign_teams(profiles, seed_choices)
    seed_galleries: dict[int, tuple[list[np.ndarray], TeamLabel]] = {
        tid: (list(exemplars), team)
        for tid, (exemplars, team) in build_seed_exemplars(profiles, seed_choices).items()
    }
    fixed_assignments: dict[int, tuple[int, TeamLabel]] = assign_all_tracks_offline(
        profiles, seed_choices, seed_galleries,
    )

    logger.info(
        "Phase 2 — assignments: A=%d, B=%d, unassigned=%d, fixed_assignments=%d",
        sum(1 for a in assignments.values() if a.team == "A"),
        sum(1 for a in assignments.values() if a.team == "B"),
        sum(1 for a in assignments.values() if a.team is None),
        len(fixed_assignments),
    )

    cap_probe = cv2.VideoCapture(video_path)
    fps    = cap_probe.get(cv2.CAP_PROP_FPS) or 25.0
    width  = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_probe.release()

    # Build sequential player numbering: Team A players get the lowest numbers,
    # Team B next, within each team sorted by original seed track_id for stability.
    # identity_remap: original_seed_tid → sequential number (1, 2, 3…)
    # crop_id_map:    sequential number → original_seed_tid (for crop file lookup)
    _team_of: dict[int, str] = {}
    for track_id, (ident, team) in fixed_assignments.items():
        if ident not in _team_of:
            _team_of[ident] = team
    seed_identities = sorted(
        _team_of.keys(),
        key=lambda tid: (0 if _team_of.get(tid) == "A" else 1, tid),
    )
    identity_remap: dict[int, int] = {old: new for new, old in enumerate(seed_identities, start=1)}
    crop_id_map:    dict[int, int] = {new: old for old, new in identity_remap.items()}
    logger.info(
        "Player ID remap — %d identities → sequential #1..%d (%s)",
        len(identity_remap), len(identity_remap),
        ", ".join(f"#{old}→#{new}" for old, new in sorted(identity_remap.items())),
    )

    detections_by_frame: dict[int, list[TrackDetection]] = dict(phase1_dets)
    for _fi, _dets in detections_by_frame.items():
        for det in _dets:
            if det.cls_id in (_PLAYER_CLS, _SHOOT_CLS) and det.track_id >= 0:
                _result = fixed_assignments.get(det.track_id)
                if _result:
                    det.identity_tid, det.team = _result
                    det.identity_sim = 1.0
    logger.info("Phase 2 — team tagging complete from Phase 1 detections")

    # Run tracklet linking with original BoT-SORT IDs — coalesce_tracklet_identities
    # looks up identity_tid in seed_to_team which is keyed by original track_ids.
    seed_to_team = {tid: lab for tid, lab in seed_choices.items() if lab is not None}
    coalesce_tracklet_identities(detections_by_frame, seed_to_team)
    link_orphan_tracklets(detections_by_frame)

    # Apply sequential remap AFTER linking so the lookup dicts above stay valid.
    for _fi, _dets in detections_by_frame.items():
        for det in _dets:
            if det.identity_tid is not None and det.identity_tid in identity_remap:
                det.identity_tid = identity_remap[det.identity_tid]
    logger.info("Player ID remap applied to all detections")

    interpolated_players = interpolate_player_bboxes(detections_by_frame)
    if interpolated_players:
        logger.info(
            "GSI player interpolation — filled %d player frame(s) across the video",
            len(interpolated_players),
        )

    # Replace 5-class ball detections with the dedicated v2 ball detector, then
    # smooth with BallKalmanFilter. Falls back gracefully if v2 model is absent.
    _run_ball_refinement(
        detections_by_frame,
        video_path,
        frame_height=height,
        on_cancel_check=on_cancel_check,
    )

    interpolated_balls = _interpolate_ball_positions(detections_by_frame)
    if interpolated_balls:
        logger.info(
            "Ball interpolation — filled %d frames across %d gaps (max gap %d)",
            len(interpolated_balls),
            _count_gaps(interpolated_balls),
            _BALL_INTERP_MAX_GAP,
        )

    _smooth_ball_detections(detections_by_frame)
    logger.info("Ball smoothing applied (EWM alpha=0.45)")

    # Remap assignments keys from original BoT-SORT IDs → sequential IDs so that
    # stats pre-population in scoring.py uses the same keys that det.identity_tid
    # holds after the identity remap above. Without this, stats are initialised
    # under {52, 61…} but shot/make events accumulate under {1, 2, 3…}, leaving
    # all 6 pre-populated entries at shots=0, makes=0 and invisible to the router.
    seq_assignments: dict[int, TeamAssignment] = {}
    for orig_track_id, ta in assignments.items():
        orig_ident = fixed_assignments.get(orig_track_id, (orig_track_id, None))[0]
        seq_id = identity_remap.get(orig_ident, orig_ident)
        if seq_id not in seq_assignments:
            seq_assignments[seq_id] = TeamAssignment(
                track_id=seq_id, team=ta.team, source=ta.source, confidence=ta.confidence,
            )

    events, stats, possession_by_frame, static_ball_centres, shot_attempts = attribute_shots_and_makes(
        detections_by_frame, seq_assignments,
    )

    final_score = running_score_at(events, frame=max(detections_by_frame, default=0))
    logger.info(
        "Scoring complete — %d events, final %s. Attribution breakdown: %s",
        len(events), final_score,
        {a: sum(1 for e in events if e.attribution == a)
         for a in {e.attribution for e in events}},
    )
    consensus_basket = build_consensus_basket(detections_by_frame)

    # First-pass rendering — draw Phase 1 detections with team colours.
    writer = open_video_writer(output_path, fps, width, height)
    cap_render = cv2.VideoCapture(video_path)
    fi_render = 0
    try:
        while True:
            if on_cancel_check and on_cancel_check():
                raise RuntimeError("Cancelled during Phase 2 rendering")
            ret, frame = cap_render.read()
            if not ret:
                break
            if on_progress:
                on_progress(fi_render, total)
            dets = detections_by_frame.get(fi_render, [])
            out = frame.copy()
            _draw_frame_team_overlay(
                out, fi_render, dets, assignments, width, height, static_ball_centres,
                expected_per_team=players_per_team(game_type),
            )
            if frame_callback is not None:
                out = frame_callback(frame, out)
            writer.write(out)
            fi_render += 1
    finally:
        cap_render.release()
        writer.release()

    # Second-pass scoreboard — bake in running score, MAKE pulses, possession.
    _rewrite_with_scoreboard(
        in_path=output_path,
        events=events,
        fps=fps,
        width=width,
        height=height,
        interpolated_balls=interpolated_balls,
        possession_by_frame=possession_by_frame,
        static_ball_centres=static_ball_centres,
        on_progress=on_progress,
        on_cancel_check=on_cancel_check,
    )

    try:
        root_logger.removeHandler(file_handler)
        file_handler.close()
        root_logger.setLevel(_prior_root_level)
        for h in _existing_root_handlers:
            prior = getattr(h, "_hoops_prior_level", None)
            if prior is not None:
                try:
                    h.setLevel(prior)
                except Exception:
                    pass
                try:
                    delattr(h, "_hoops_prior_level")
                except Exception:
                    pass
    except Exception:
        pass
    _ACTIVE_LOG_HANDLER = None

    return TeamModePhase2Result(
        output_path=output_path,
        events=events,
        stats=stats,
        assignments=assignments,
        final_score=final_score,
        fps=fps,
        width=width,
        height=height,
        log_file=str(log_file_path),
        crop_id_map=crop_id_map,
        shot_attempts=shot_attempts,
    )


# ── Seed frame extraction helper (used by refresh endpoint) ────────────────────

def render_seed_frame(
    profiles: dict,           # kept for API compatibility, not used for filtering
    detections_by_frame: dict,
    video_path: str,
    seed_dir: Path,
    frame_idx: int,
) -> tuple[Path, list[SeedPlayer]]:
    """Render a seed frame for a user-selected frame using direct detections.

    Bypasses profile/crop filtering — when the user picks a frame from thumbnails
    they can see what's in it and assign/skip as needed.
    """
    # Collect all unique player detections in this frame (no conf or crop filter)
    seen_tids: set[int] = set()
    unique_dets: list = []
    for d in detections_by_frame.get(frame_idx, []):
        if d.cls_id not in (_PLAYER_CLS, _SHOOT_CLS):
            continue
        if d.track_id < 0 or d.track_id in seen_tids:
            continue
        seen_tids.add(d.track_id)
        unique_dets.append(d)

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Could not read frame {frame_idx} from {video_path}")

    seed_path = seed_dir / "seed_frame.jpg"
    cv2.imwrite(str(seed_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    h, w = frame.shape[:2]
    seed_players: list[SeedPlayer] = []
    for d in unique_dets:
        x1, y1, x2, y2 = d.bbox
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(w, int(x2)), min(h, int(y2))
        if x2i <= x1i or y2i <= y1i:
            continue
        crop = frame[y1i:y2i, x1i:x2i]
        crop_path = seed_dir / f"player_{d.track_id}.jpg"
        cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        seed_players.append(SeedPlayer(
            track_id=d.track_id, bbox=d.bbox, crop_path=str(crop_path),
        ))

    seed_players.sort(key=lambda p: p.bbox[0])
    logger.info("render_seed_frame: frame=%d → %d players", frame_idx, len(seed_players))
    return seed_path, seed_players
