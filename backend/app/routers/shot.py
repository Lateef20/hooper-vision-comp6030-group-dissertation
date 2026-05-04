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

from app.services.shot_analysis import analyse_shot

logger = logging.getLogger(__name__)

router = APIRouter()

_ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi"}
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
        except OSError:
            pass


class _Cleanup:
    def __init__(self, *paths: str) -> None:
        self._paths = paths

    async def __call__(self) -> None:
        _cleanup_files(*self._paths)


def _run_analysis(job_id: str, tmp_in: str, tmp_out: str, filename: str) -> None:
    job = _jobs[job_id]
    job["status"] = "processing"
    try:
        stats = analyse_shot(tmp_in, tmp_out)
        job["stats"]       = stats
        job["output_path"] = tmp_out
        job["status"]      = "done"
        logger.info("Shot job %s — done for '%s'", job_id, filename)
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

    tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_in.write(await file.read())
    tmp_in.flush()
    tmp_in.close()

    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()

    _jobs[job_id] = {
        "status":      "queued",
        "output_path": None,
        "stats":       None,
        "error":       None,
    }

    loop = asyncio.get_running_loop()
    loop.run_in_executor(_executor, _run_analysis, job_id, tmp_in.name, tmp_out.name, file.filename or "shot")

    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "status": job["status"],
        "error":  job["error"],
        "stats":  job.get("stats"),
    }


@router.get("/stream/{job_id}")
async def stream_shot(job_id: str):
    """Serve the annotated shot video for in-browser playback."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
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
    _jobs.pop(job_id, None)
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="shot_analysis.mp4",
        headers={"Content-Disposition": 'attachment; filename="shot_analysis.mp4"'},
        background=_Cleanup(output_path),
    )
