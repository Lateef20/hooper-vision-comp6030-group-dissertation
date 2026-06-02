"""Shared upload + job-persistence helpers used by `video.py` and `shot.py`.

Both routers run the same pattern: accept a video upload, stream it to disk
in chunks (with a hard cap), spawn a worker, persist a job dict to JSON, and
serve / clean up the results with a TTL. This module owns those mechanics so
both routers stay thin.

Per-router state (the actual `_jobs` dict, eviction logic, `_run_*` worker)
stays in each router.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import cv2
from fastapi import HTTPException, UploadFile

logger = logging.getLogger(__name__)

# ── Shared constants ────────────────────────────────────────────────────────────
ALLOWED_VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".webm"})
MAX_UPLOAD_BYTES: int = 500 * 1024 * 1024  # 500 MB hard cap
CHUNK_SIZE: int       = 1024 * 1024        # 1 MB streaming chunks

# Persistent storage shared by both pipelines
REPLAYS_DIR: Path = Path(__file__).resolve().parents[2] / "replays"


def ensure_replays_dir() -> None:
    REPLAYS_DIR.mkdir(parents=True, exist_ok=True)


# ── Video writer + faststart ────────────────────────────────────────────────────

def open_video_writer(
    path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """Return an opened VideoWriter. Tries avc1 (H.264) first; falls back to
    mp4v when avc1 fails — common on Windows without the OpenH264 plugin.
    mp4v output is re-encoded to H.264 by faststart_video() afterwards.
    """
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        if writer.isOpened():
            if codec != "avc1":
                logger.info("VideoWriter: avc1 unavailable, using %s for %s", codec, path)
            return writer
        writer.release()
    raise RuntimeError(
        f"Could not open VideoWriter for {path} with avc1 or mp4v. "
        "Check that OpenCV was built with video encoding support."
    )


def _find_ffmpeg() -> str | None:
    """Locate the ffmpeg binary: system PATH first, then imageio-ffmpeg bundle."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def faststart_video(path: str) -> None:
    """Re-encode to H.264 + faststart for browser playback, with fallback.

    Primary: re-encodes to H.264 (libx264) via ffmpeg so Chrome/Firefox/Safari
    can play the video — OpenCV falls back to mp4v on Windows which browsers
    do not support for inline playback.

    Fallback: if libx264 is unavailable, applies faststart-only (-c copy) which
    at least moves the moov atom to the front.

    Uses os.replace for an atomic rename on Windows — no pre-delete window where
    both files can vanish simultaneously. The original is preserved if ffmpeg fails.
    """
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        logger.debug("ffmpeg not found — skipping faststart for %s", path)
        return

    tmp = path + ".h264.mp4"
    try:
        # Primary: H.264 re-encode for browser compatibility
        result = subprocess.run(
            [ffmpeg, "-y", "-i", path,
             "-c:v", "libx264", "-preset", "fast", "-crf", "23",
             "-pix_fmt", "yuv420p", "-profile:v", "main", "-level:v", "4.0",
             "-c:a", "copy", "-movflags", "faststart", tmp],
            capture_output=True,
            timeout=600,
        )
        if result.returncode != 0:
            # libx264 not available — fall back to faststart-only (keeps mp4v)
            logger.debug(
                "libx264 unavailable for %s — falling back to faststart copy", Path(path).name
            )
            Path(tmp).unlink(missing_ok=True)
            tmp = path + ".faststart.mp4"
            result = subprocess.run(
                [ffmpeg, "-y", "-i", path, "-c", "copy", "-movflags", "faststart", tmp],
                capture_output=True,
                timeout=300,
            )

        if result.returncode == 0 and Path(tmp).exists():
            os.replace(tmp, path)   # atomic on Windows — no pre-delete needed
            logger.info("faststart/encode applied to %s", Path(path).name)
        else:
            logger.warning(
                "ffmpeg failed for %s (rc=%d): %s",
                path, result.returncode, result.stderr.decode(errors="replace")[-300:],
            )
    except Exception as exc:
        logger.warning("faststart_video error for %s: %s", path, exc)
    finally:
        try:
            Path(tmp).unlink(missing_ok=True)
        except OSError:
            pass


# ── Validation + cleanup ────────────────────────────────────────────────────────

def validate_upload(file: UploadFile,
                    allowed: frozenset[str] = ALLOWED_VIDEO_SUFFIXES) -> None:
    """Reject uploads whose extension isn't in `allowed`. Raises HTTPException(415)."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(allowed))}",
        )


def cleanup_files(*paths: str | None) -> None:
    """Best-effort delete. Ignores OSError so cleanup never masks a real failure."""
    for p in paths:
        if not p:
            continue
        try:
            os.unlink(p)
        except OSError:
            pass


# ── Streaming upload ────────────────────────────────────────────────────────────

async def stream_upload_to_tempfile(file: UploadFile, suffix: str) -> tuple[str, int]:
    """Stream an UploadFile to a named tempfile in CHUNK_SIZE chunks.

    Returns `(path, bytes_written)`. Raises HTTPException(413) if the upload
    exceeds MAX_UPLOAD_BYTES (cleans up the partial tempfile first).
    """
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    path = tmp.name
    try:
        bytes_written = 0
        while True:
            chunk = await file.read(CHUNK_SIZE)
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="File exceeds the 500 MB limit.")
            tmp.write(chunk)
        tmp.flush()
        tmp.close()
        return path, bytes_written
    except Exception:
        tmp.close()
        cleanup_files(path)
        raise


# ── Job persistence ─────────────────────────────────────────────────────────────

def load_jobs(jobs_file: Path) -> dict[str, dict]:
    """Read the JSON job store. Drops jobs that were in-flight at last shutdown —
    those cannot finish and would leave the UI hanging.

    Returns `{}` if the file is missing, unreadable, or corrupt.
    """
    ensure_replays_dir()
    if not jobs_file.exists():
        return {}
    try:
        with open(jobs_file) as f:
            data = json.load(f)
        return {
            jid: job for jid, job in data.items()
            if job.get("status") in ("done", "error")
        }
    except (json.JSONDecodeError, OSError):
        return {}


def _json_default(o):
    """Make numpy scalars/arrays JSON-serialisable. Job dicts can pick up
    numpy values from the shot pipeline; without this, json.dump raises
    `Object of type float32 is not JSON serializable`."""
    import numpy as np
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def save_jobs(jobs: dict[str, dict], jobs_file: Path) -> None:
    """Atomically-ish persist the job store. Failures are logged, not raised."""
    try:
        with open(jobs_file, "w") as f:
            json.dump(jobs, f, default=_json_default)
    except OSError:
        logger.warning("Failed to persist jobs to %s", jobs_file.name)


def is_expired(job: dict) -> bool:
    """True if the job has an `expires_at` field that's in the past."""
    expires_at = job.get("expires_at")
    if not expires_at:
        return False
    try:
        return datetime.fromisoformat(expires_at) <= datetime.now(timezone.utc)
    except ValueError:
        return False


def cleanup_expired_jobs(
    jobs: dict,
    jobs_file: Path,
    evict_fn: Callable[[str], None],
) -> None:
    """Evict all jobs whose TTL has passed. Typically called at startup."""
    expired = [jid for jid, job in list(jobs.items()) if is_expired(job)]
    for jid in expired:
        evict_fn(jid)
        logger.info("Evicted expired job %s", jid)
    if expired:
        save_jobs(jobs, jobs_file)
