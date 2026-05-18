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
from app.services.travel_detection_service import travel_detection

logger = logging.getLogger(__name__)

router = APIRouter()

_ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi"}
# cv2.VideoWriter fourcc that produces a broadly compatible MP4 output.
_OUTPUT_FOURCC = cv2.VideoWriter_fourcc(*"mp4v")

# ---------------------------------------------------------------------------
# Job store
# ---------------------------------------------------------------------------

_jobs: dict[str, dict] = {}
_executor = ThreadPoolExecutor(max_workers=2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
    """Starlette background task that deletes temp files after the response is sent."""

    def __init__(self, *paths: str) -> None:
        self._paths = paths

    async def __call__(self) -> None:
        _cleanup_files(*self._paths)


# ---------------------------------------------------------------------------
# Background processing (runs in a thread-pool thread, NOT the event loop)
# ---------------------------------------------------------------------------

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

        writer = cv2.VideoWriter(tmp_out_path, _OUTPUT_FOURCC, fps, (width, height))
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
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Job %s — inference failed on frame %d, skipping. Reason: %s",
                        job_id, frame_index, exc,
                    )
                    annotated = frame

                writer.write(annotated)
                frame_index += 1
                job["frame"] = frame_index

                if frame_index % 100 == 0:
                    logger.info("Job %s — %d/%d frames", job_id, frame_index, total_frames)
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


def _process_video_travel(job_id: str, tmp_in_path: str, tmp_out_path: str, filename: str) -> None:
    job = _jobs[job_id]
    job["status"] = "processing"

    try:
        travel_detection(tmp_in_path, tmp_out_path, job_id, filename, job, logger, False, True)
        job["output_path"] = tmp_out_path
        job["status"] = "done"
        _cleanup_files(tmp_in_path)

    except Exception as exc:
        logger.exception("Job %s — unexpected error", job_id)
        job["status"] = "error"
        job["error"] = str(exc)
        _cleanup_files(tmp_in_path, tmp_out_path)

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/model-status")
async def model_status():
    """Temporary endpoint to verify the YOLOv8 model loaded correctly."""
    try:
        model = get_model()
        return {"status": "loaded", "model_type": type(model).__name__}
    except RuntimeError as exc:
        return {"status": "not loaded", "error": str(exc)}


@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Accept a video upload, start background processing, and return a job_id immediately.

    Poll GET /video/progress/{job_id} for frame-level progress.
    Download the result via GET /video/result/{job_id} once status is 'done'.
    """
    _validate_upload(file)

    job_id = str(uuid.uuid4())

    # Save the upload to a temp file synchronously (we need the path for the thread).
    tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_in.write(await file.read())
    tmp_in.flush()
    tmp_in.close()

    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_out.close()  # VideoWriter will open it by path

    _jobs[job_id] = {
        "status": "queued",
        "frame": 0,
        "total": 0,
        "output_path": None,
        "error": None,
    }

    # Dispatch to the thread-pool so the event loop stays free.
    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        _executor,
        _process_video_travel,
        job_id,
        tmp_in.name,
        tmp_out.name,
        file.filename or "video",
    )

    return {"job_id": job_id}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    """Return frame-level progress for a processing job.

    Response shape:
        {"status": "queued"|"processing"|"done"|"error", "frame": int, "total": int, "error": str|null}
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "status": job["status"],
        "frame": job["frame"],
        "total": job["total"],
        "error": job["error"],
    }


@router.get("/result/{job_id}")
async def get_result(job_id: str):
    """Download the annotated video once processing is complete.

    Returns 202 if still processing, 500 if an error occurred, 404 if unknown.
    Cleans up the server-side temp file after the response is sent.
    """
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    status = job["status"]
    if status in ("queued", "processing"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if status == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Processing failed.")

    output_path = job["output_path"]
    # Remove the job from the store so memory doesn't grow unbounded.
    _jobs.pop(job_id, None)

    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename="annotated_output.mp4",
        headers={"Content-Disposition": 'attachment; filename="annotated_output.mp4"'},
        background=_Cleanup(output_path),
    )
