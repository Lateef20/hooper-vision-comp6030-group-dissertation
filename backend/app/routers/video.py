from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.services.inference import draw_annotations, get_model, run_inference

logger = logging.getLogger(__name__)

router = APIRouter()

_ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".webm"}
# H.264 via Windows Media Foundation — produces browser-compatible MP4
_OUTPUT_FOURCC = cv2.VideoWriter_fourcc(*"avc1")
_OUTPUT_BACKEND = cv2.CAP_MSMF

_jobs: dict[str, dict] = {}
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


def _process_video(job_id: str, tmp_in_path: str, tmp_out_path: str, filename: str) -> None:
    job = _jobs[job_id]
    job["status"] = "processing"

    try:
        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open the uploaded video file.")

        fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        job["total"] = total_frames
        logger.info(
            "Job %s — processing '%s': %dx%d @ %.2f fps, ~%d frames",
            job_id, filename, width, height, fps, total_frames,
        )

        writer = cv2.VideoWriter(tmp_out_path, _OUTPUT_BACKEND, _OUTPUT_FOURCC, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialise video writer.")

        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                try:
                    detections = run_inference(frame)
                    annotated = draw_annotations(frame, detections)
                    logger.debug(
                        "Job %s — frame %d: %d detection(s)",
                        job_id, frame_index, len(detections),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Job %s — inference failed on frame %d, skipping. Reason: %s",
                        job_id, frame_index, exc,
                    )
                    annotated = frame

                writer.write(annotated)
                frame_index += 1
                job["frame"] = frame_index
                logger.debug("Job %s — %d/%d frames", job_id, frame_index, total_frames)
        finally:
            cap.release()
            writer.release()

        logger.info("Job %s — finished %d frames for '%s'", job_id, frame_index, filename)
        job["output_path"] = tmp_out_path
        job["status"] = "done"
        _cleanup_files(tmp_in_path)

    except Exception as exc:
        logger.exception("Job %s — unexpected error", job_id)
        job["status"] = "error"
        job["error"] = str(exc)
        _cleanup_files(tmp_in_path, tmp_out_path)


@router.get("/model-status")
async def model_status():
    try:
        model = get_model()
        return {"status": "loaded", "model_type": type(model).__name__}
    except RuntimeError as exc:
        return {"status": "not loaded", "error": str(exc)}


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    _validate_upload(file)

    job_id = str(uuid.uuid4())

    content = await file.read()
    size_mb = len(content) / 1024 / 1024
    logger.info("Upload received: '%s' (%.2f MB)", file.filename, size_mb)

    tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_in.write(content)
    tmp_in.flush()
    tmp_in.close()
    logger.debug("Saved upload to: %s", tmp_in.name)

    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()
    logger.debug("Output will be written to: %s", tmp_out.name)

    _jobs[job_id] = {
        "status": "queued",
        "frame": 0,
        "total": 0,
        "output_path": None,
        "error": None,
    }
    logger.info("Job %s queued for '%s'", job_id, file.filename)

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor,
        _process_video,
        job_id,
        tmp_in.name,
        tmp_out.name,
        file.filename or "video",
    )

    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "status": job["status"],
        "frame": job["frame"],
        "total": job["total"],
        "error": job["error"],
    }


@router.get("/stream/{job_id}")
async def stream_video(job_id: str):
    """Serve the annotated video for in-browser playback. Supports range requests."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    logger.info("Serving video stream for job %s", job_id)
    return FileResponse(
        path=job["output_path"],
        media_type="video/mp4",
    )


@router.get("/result/{job_id}")
async def get_result(job_id: str):
    """Download the annotated video. Cleans up server-side files after the response."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    status = job["status"]
    if status in ("queued", "processing"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if status == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Processing failed.")

    output_path = job["output_path"]
    logger.info("Download requested for job %s — file kept for continued streaming", job_id)
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="annotated_output.mp4",
        headers={"Content-Disposition": 'attachment; filename="annotated_output.mp4"'},
    )
