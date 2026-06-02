from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse

from app.services import storage
from app.services.jobs import (
    REPLAYS_DIR,
    cleanup_expired_jobs,
    cleanup_files,
    is_expired,
    load_jobs,
    save_jobs,
    stream_upload_to_tempfile,
    validate_upload,
)
from app.services.shot_analysis import (
    analyse_shot,
    AnalysisCancelled,
    AnalysisResult,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_FRAMES_ROOT = REPLAYS_DIR / "shot_frames"
_JOBS_FILE          = REPLAYS_DIR / "shot_jobs.json"
_SHOT_FRAMES_PREFIX = "shot_frames"   # R2 key prefix for per-metric breakdown JPEGs


def _ensure_frames_root() -> None:
    _FRAMES_ROOT.mkdir(parents=True, exist_ok=True)


def _evict_job(job_id: str) -> None:
    """Remove a job and delete its associated files (video + breakdown JPEGs)."""
    job = _jobs.pop(job_id, None)
    if not job:
        return

    if job.get("storage") == "r2":
        storage.delete(f"{job_id}.mp4")
    elif job.get("output_path"):
        cleanup_files(job["output_path"])

    for entry in (job.get("frame_lookup") or {}).values():
        if entry.get("r2_url"):
            local = entry.get("local_path") or ""
            if local:
                key = f"{_SHOT_FRAMES_PREFIX}/{job_id}/{Path(local).name}"
                storage.delete(key)
    frames_dir = _FRAMES_ROOT / job_id
    if frames_dir.exists():
        shutil.rmtree(frames_dir, ignore_errors=True)


def _cleanup_expired() -> None:
    cleanup_expired_jobs(_jobs, _JOBS_FILE, _evict_job)


_ensure_frames_root()
_jobs: dict[str, dict[str, Any]] = load_jobs(_JOBS_FILE)
_executor = ThreadPoolExecutor(max_workers=2)
_cleanup_expired()


def _inject_image_urls(
    result: AnalysisResult,
    frame_index: dict[tuple[int, str], str],
    job_id: str,
) -> None:
    """Attach `image_url` to each metric that has a breakdown JPEG."""
    for shot in result["shots"]:
        idx = shot["shot_index"]
        for metric_name, metric in shot["metrics"].items():
            if (idx, metric_name) in frame_index:
                metric["image_url"] = f"/shot/frame/{job_id}/{idx}/{metric_name}"


def _upload_frames_to_r2(
    frame_paths: dict[tuple[int, str], str],
    job_id: str,
) -> dict[tuple[int, str], str]:
    """Upload each JPEG to R2 and return {(shot, metric): r2_url}. Failures fall back to local."""
    urls: dict[tuple[int, str], str] = {}
    if not storage.is_configured():
        return urls
    for (shot_idx, metric_name), local_path in frame_paths.items():
        key = f"{_SHOT_FRAMES_PREFIX}/{job_id}/shot_{shot_idx}_{metric_name}.jpg"
        url = storage.upload(local_path, key, content_type="image/jpeg")
        if url:
            urls[(shot_idx, metric_name)] = url
    return urls


def _run_analysis(job_id: str, tmp_in: str, tmp_out: str, filename: str) -> None:
    job = _jobs[job_id]
    if job.get("cancelled"):
        job["status"] = "cancelled"
        cleanup_files(tmp_in, tmp_out)
        save_jobs(_jobs, _JOBS_FILE)
        return

    job["status"] = "processing"
    job["frame"]  = 0
    job["total"]  = 0
    job["phase"]  = "scanning"
    logger.info("Shot job %s — starting analysis for '%s'", job_id, filename)

    def _on_progress(frame: int, total: int) -> None:
        job["frame"] = frame
        job["total"] = total

    def _on_phase(phase: str) -> None:
        job["phase"] = phase
        logger.info("Shot job %s — phase: %s", job_id, phase)

    def _on_cancel_check() -> bool:
        return bool(job.get("cancelled"))

    frames_dir = _FRAMES_ROOT / job_id
    try:
        result, frame_paths = analyse_shot(
            tmp_in, tmp_out,
            frames_dir=frames_dir,
            on_progress=_on_progress,
            on_phase=_on_phase,
            on_cancel_check=_on_cancel_check,
        )

        r2_urls = _upload_frames_to_r2(frame_paths, job_id)

        frame_lookup: dict[str, dict[str, Any]] = {}
        for (shot_idx, metric_name), local_path in frame_paths.items():
            frame_lookup[f"{shot_idx}/{metric_name}"] = {
                "local_path": local_path,
                "r2_url":     r2_urls.get((shot_idx, metric_name)),
            }
        job["frame_lookup"] = frame_lookup

        _inject_image_urls(result, frame_paths, job_id)

        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=storage.VIDEO_TTL_DAYS)
        ).isoformat()
        r2_url = storage.upload(tmp_out, f"{job_id}.mp4", content_type="video/mp4")
        if r2_url:
            logger.info("Shot job %s — uploaded MP4 to R2: %s", job_id, r2_url)
            job["output_url"]  = r2_url
            job["output_path"] = None
            job["storage"]     = "r2"
            cleanup_files(tmp_out)
        else:
            job["output_url"]  = None
            job["output_path"] = tmp_out
            job["storage"]     = "local"

        job["expires_at"] = expires_at
        job["filename"]   = filename
        job["shots"]      = result["shots"]
        job["summary"]    = result["summary"]
        job["status"]     = "done"
        s = result["summary"]
        logger.info(
            "Shot job %s — done | %d shot(s) | %d/%d (%s%% FG) | %d breakdown frames (%d on R2)",
            job_id, s["total_shots"], s["makes"], s["total_shots"], s["make_pct"],
            len(frame_paths), len(r2_urls),
        )
        cleanup_files(tmp_in)
        save_jobs(_jobs, _JOBS_FILE)

    except AnalysisCancelled:
        logger.info("Shot job %s — cancelled by user", job_id)
        job["status"] = "cancelled"
        cleanup_files(tmp_in, tmp_out)
        shutil.rmtree(frames_dir, ignore_errors=True)
        save_jobs(_jobs, _JOBS_FILE)
    except Exception as exc:
        logger.exception("Shot job %s — failed", job_id)
        job["status"] = "error"
        job["error"]  = str(exc)
        cleanup_files(tmp_in, tmp_out)
        shutil.rmtree(frames_dir, ignore_errors=True)
        save_jobs(_jobs, _JOBS_FILE)


@router.post("/upload")
async def upload_shot(file: UploadFile = File(...)):
    validate_upload(file)

    job_id = str(uuid.uuid4())
    suffix = Path(file.filename or "").suffix.lower() or ".mp4"
    tmp_in_path, bytes_written = await stream_upload_to_tempfile(file, suffix=suffix)

    size_mb = bytes_written / 1024 / 1024
    logger.info("Shot upload received: '%s' (%.2f MB, format=%s)", file.filename, size_mb, suffix)

    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()

    _jobs[job_id] = {
        "status":       "queued",
        "output_path":  None,
        "output_url":   None,
        "storage":      None,
        "expires_at":   None,
        "filename":     file.filename or "shot",
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "shots":        [],
        "summary":      None,
        "frame":        0,
        "total":        0,
        "phase":        "scanning",
        "error":        None,
        "frame_lookup": {},
    }
    logger.info("Shot job %s queued for '%s'", job_id, file.filename)

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor, _run_analysis,
        job_id, tmp_in_path, tmp_out.name, file.filename or "shot",
    )

    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "status":     job["status"],
        "error":      job["error"],
        "shots":      job.get("shots", []),
        "summary":    job.get("summary"),
        "frame":      job.get("frame", 0),
        "total":      job.get("total", 0),
        "phase":      job.get("phase", "scanning"),
        "expires_at": job.get("expires_at"),
        "filename":   job.get("filename", "shot"),
    }


@router.delete("/cancel/{job_id}")
async def cancel_shot(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] not in ("queued", "processing"):
        raise HTTPException(status_code=400, detail="Job is not running.")
    job["cancelled"] = True
    return {"ok": True}


@router.get("/stream/{job_id}")
async def stream_shot(job_id: str):
    """Serve the annotated shot video. R2 redirect when available, else local."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")

    if is_expired(job):
        _evict_job(job_id)
        save_jobs(_jobs, _JOBS_FILE)
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    if job.get("storage") == "r2" and job.get("output_url"):
        return RedirectResponse(url=job["output_url"], status_code=302)

    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found on server.")
    return FileResponse(path=output_path, media_type="video/mp4")


@router.get("/result/{job_id}")
async def download_shot(job_id: str):
    """Download the annotated video. Does NOT delete so replay still works."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] in ("queued", "processing"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Analysis failed.")
    if job["status"] == "cancelled":
        raise HTTPException(status_code=410, detail="Analysis was cancelled.")

    if is_expired(job):
        _evict_job(job_id)
        save_jobs(_jobs, _JOBS_FILE)
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    if job.get("storage") == "r2" and job.get("output_url"):
        return RedirectResponse(url=job["output_url"], status_code=302)

    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found on server.")
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="shot_analysis.mp4",
        headers={"Content-Disposition": 'attachment; filename="shot_analysis.mp4"'},
    )


@router.get("/frame/{job_id}/{shot_idx}/{metric}")
async def get_metric_frame(job_id: str, shot_idx: int, metric: str):
    """Serve a per-metric breakdown JPEG. Redirects to R2 if available, else local."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")

    if is_expired(job):
        _evict_job(job_id)
        save_jobs(_jobs, _JOBS_FILE)
        raise HTTPException(status_code=410, detail="Frames have expired and been deleted.")

    lookup: dict[str, dict[str, Any]] = job.get("frame_lookup") or {}
    entry = lookup.get(f"{shot_idx}/{metric}")
    if entry is None:
        raise HTTPException(status_code=404, detail="Frame not found for this metric.")

    if entry.get("r2_url"):
        return RedirectResponse(url=entry["r2_url"], status_code=302)

    local = entry.get("local_path")
    if not local or not Path(local).exists():
        raise HTTPException(status_code=404, detail="Frame file missing from server.")
    return FileResponse(path=local, media_type="image/jpeg")
