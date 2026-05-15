from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.services.shot_analysis import analyse_shot, AnalysisResult

logger = logging.getLogger(__name__)

router = APIRouter()

_ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".webm"}
_OUTPUT_FOURCC    = cv2.VideoWriter_fourcc(*"avc1")
_OUTPUT_BACKEND   = cv2.CAP_MSMF

_jobs: dict[str, dict[str, Any]] = {}
_executor = ThreadPoolExecutor(max_workers=2)


def _validate_upload(file: UploadFile) -> None:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in _ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Allowed: {', '.join(_ALLOWED_SUFFIXES)}",
        )


def _cleanup_files(*paths: str) -> None:
    for p in paths:
        try:
            os.unlink(p)
            logger.debug("Deleted temp file: %s", p)
        except OSError as e:
            logger.debug("Could not delete temp file %s: %s", p, e)


class _Cleanup:
    def __init__(self, *paths: str) -> None:
        self._paths = paths

    async def __call__(self) -> None:
        _cleanup_files(*self._paths)


def _run_analysis(job_id: str, tmp_in: str, tmp_out: str, filename: str) -> None:
    job = _jobs[job_id]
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

    try:
        result: AnalysisResult = analyse_shot(
            tmp_in, tmp_out, on_progress=_on_progress, on_phase=_on_phase,
        )
        job["shots"]       = result["shots"]
        job["summary"]     = result["summary"]
        job["output_path"] = tmp_out
        job["status"]      = "done"
        s = result["summary"]
        logger.info(
            "Shot job %s — done for '%s' | %d shot(s) | %d makes / %d misses | %.1f%% FG",
            job_id, filename,
            s["total_shots"], s["makes"], s["misses"], s["make_pct"] or 0,
        )
        _cleanup_files(tmp_in)
    except Exception as exc:
        logger.exception("Shot job %s — failed", job_id)
        job["status"] = "error"
        job["error"]  = str(exc)
        _cleanup_files(tmp_in, tmp_out)


@router.post("/upload")
async def upload_shot(file: UploadFile = File(...)):
    _validate_upload(file)

    job_id = str(uuid.uuid4())
    suffix = Path(file.filename or "").suffix.lower() or ".mp4"

    content = await file.read()
    size_mb = len(content) / 1024 / 1024
    logger.info("Shot upload received: '%s' (%.2f MB, format=%s)", file.filename, size_mb, suffix)

    tmp_in = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_in.write(content)
    tmp_in.flush()
    tmp_in.close()
    logger.debug("Saved shot upload to: %s", tmp_in.name)

    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()
    logger.debug("Shot output will be written to: %s", tmp_out.name)

    _jobs[job_id] = {
        "status":      "queued",
        "output_path": None,
        "shots":       [],
        "summary":     None,
        "frame":       0,
        "total":       0,
        "phase":       "scanning",
        "error":       None,
    }
    logger.info("Shot job %s queued for '%s'", job_id, file.filename)

    loop = asyncio.get_running_loop()
    loop.run_in_executor(_executor, _run_analysis, job_id, tmp_in.name, tmp_out.name, file.filename or "shot")

    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "status":  job["status"],
        "error":   job["error"],
        "shots":   job.get("shots", []),
        "summary": job.get("summary"),
        "frame":   job.get("frame", 0),
        "total":   job.get("total", 0),
        "phase":   job.get("phase", "scanning"),
    }


@router.get("/stream/{job_id}")
async def stream_shot(job_id: str):
    """Serve the annotated shot video for in-browser playback."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    logger.info("Serving shot video stream for job %s", job_id)
    return FileResponse(path=job["output_path"], media_type="video/mp4")


@router.get("/result/{job_id}")
async def download_shot(job_id: str):
    """Download the annotated video and clean up server files."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] in ("queued", "processing"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Analysis failed.")

    output_path = job["output_path"]
    logger.info("Shot download requested for job %s — file kept for continued streaming", job_id)
    # Do NOT pop the job or delete the output file here.
    # The stream endpoint must remain usable after a download so the user
    # can still watch the annotated video in the browser player.
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="shot_analysis.mp4",
        headers={"Content-Disposition": 'attachment; filename="shot_analysis.mp4"'},
    )
