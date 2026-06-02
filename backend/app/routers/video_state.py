from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from app.services import storage
from app.services.jobs import REPLAYS_DIR, cleanup_expired_jobs, cleanup_files, load_jobs

logger = logging.getLogger(__name__)

# ── Path constants ─────────────────────────────────────────────────────────────
_JOBS_FILE      = REPLAYS_DIR / "jobs.json"
_TEAM_SEED_DIR  = REPLAYS_DIR / "team_seeds"
_TRAVEL_LOG_DIR = REPLAYS_DIR / "travel_detection_logs"
_LOG_FILE       = REPLAYS_DIR / "processing_log.jsonl"

# ── Processing constants ───────────────────────────────────────────────────────
_INFER_EVERY_N      = 3       # run YOLO every Nth frame; reuse detections between
_INFER_WIDTH        = 640     # downscale to this width before inference
_LOG_EVERY_N_FRAMES = 100
_STREAM_CHUNK_BYTES = 65536
_PLAYER_CROP_PREFIX = "/video/player-crop"
_DEFAULT_VIDEO_FPS  = 25.0    # fallback when OpenCV can't read FPS from container

_ALLOWED_GAME_TYPES: set[str] = {"1v1", "2v2", "3v3", "4v4", "5v5"}

# ── Shared mutable state ───────────────────────────────────────────────────────
# Persisted job metadata (survives worker restarts via jobs.json).
_jobs: dict[str, dict] = load_jobs(_JOBS_FILE)

# In-memory only: pickled per-track profiles + Phase-1 detection map.
# Too heavy / non-serialisable for JSON — server restart between seeding and
# processing forces re-upload.
_team_state: dict[str, dict] = {}

_executor = ThreadPoolExecutor(max_workers=2)


def _evict_job(job_id: str) -> None:
    """Remove a job and delete its associated video from R2 or local disk."""
    job = _jobs.pop(job_id, None)
    if not job:
        return
    if job.get("storage") == "r2":
        storage.delete(f"{job_id}.mp4")
    elif job.get("output_path"):
        cleanup_files(job["output_path"])
    seed_dir = _TEAM_SEED_DIR / job_id
    if seed_dir.exists():
        for p in seed_dir.glob("*"):
            cleanup_files(str(p))
        try:
            seed_dir.rmdir()
        except OSError:
            pass


def _cleanup_expired() -> None:
    cleanup_expired_jobs(_jobs, _JOBS_FILE, _evict_job)


_cleanup_expired()
