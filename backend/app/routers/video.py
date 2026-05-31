from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from app.services import storage
from app.services.inference import draw_annotations, get_model, run_inference
from app.services.travel_detection_service import travel_detection

logger = logging.getLogger(__name__)

router = APIRouter()

_ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi"}
_OUTPUT_FOURCC = cv2.VideoWriter_fourcc(*"avc1")
_OUTPUT_BACKEND = cv2.CAP_FFMPEG

# Persistent storage — lives at backend/replays/
_REPLAYS_DIR = Path(__file__).resolve().parents[3] / "replays"
_JOBS_FILE = _REPLAYS_DIR / "jobs.json"

_INFER_EVERY_N = 3               # run YOLO on every Nth frame; reuse detections for the rest
_INFER_WIDTH = 640               # resize to this width before inference (downscale only)
_MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB hard cap
_CHUNK_SIZE = 1024 * 1024        # 1 MB streaming chunks
_LOG_FILE = _REPLAYS_DIR / "processing_log.jsonl"


def _ensure_dirs() -> None:
    _REPLAYS_DIR.mkdir(parents=True, exist_ok=True)


def _load_jobs() -> dict[str, dict]:
    _ensure_dirs()
    if not _JOBS_FILE.exists():
        return {}
    try:
        with open(_JOBS_FILE) as f:
            data = json.load(f)
        # Drop jobs that were in-flight when the server last stopped — they'll never finish
        return {
            jid: job for jid, job in data.items()
            if job.get("status") in ("done", "error")
        }
    except (json.JSONDecodeError, OSError):
        return {}


def _save_jobs() -> None:
    try:
        with open(_JOBS_FILE, "w") as f:
            json.dump(_jobs, f)
    except OSError:
        logger.warning("Failed to persist jobs to disk")


def _is_expired(job: dict) -> bool:
    expires_at = job.get("expires_at")
    if not expires_at:
        return False
    try:
        return datetime.fromisoformat(expires_at) <= datetime.now(timezone.utc)
    except ValueError:
        return False


def _evict_job(job_id: str) -> None:
    """Remove a job and delete its associated video from R2 or local disk."""
    job = _jobs.pop(job_id, None)
    if not job:
        return
    if job.get("storage") == "r2":
        storage.delete(f"{job_id}.mp4")
    elif job.get("output_path"):
        _cleanup_files(job["output_path"])


def _cleanup_expired() -> None:
    """Evict all jobs whose TTL has passed. Called at server startup."""
    expired = [jid for jid, job in list(_jobs.items()) if _is_expired(job)]
    for jid in expired:
        _evict_job(jid)
        logger.info("Evicted expired job %s", jid)
    if expired:
        _save_jobs()


_jobs: dict[str, dict] = _load_jobs()
_executor = ThreadPoolExecutor(max_workers=2)
_cleanup_expired()  # Remove videos that expired while the server was offline


def _validate_upload(file) -> None:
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


def _write_log_entry(job_id: str, job: dict, settings: dict) -> None:
    """Append a structured debug entry to the processing log (JSONL format)."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "filename": job.get("filename"),
        "status": job.get("status"),
        "duration_seconds": job.get("processing_duration_seconds"),
        "total_frames": job.get("total"),
        "video_fps": job.get("video_fps"),
        "resolution": job.get("resolution"),
        "throughput_fps": job.get("throughput_fps"),
        "avg_detections_per_frame": job.get("avg_detections"),
        "storage": job.get("storage"),
        "settings": settings,
        "error": job.get("error"),
    }
    _ensure_dirs()
    try:
        with open(_LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        logger.warning("Failed to write processing log entry for job %s", job_id)


def _scale_detections(detections: list, scale_x: float, scale_y: float) -> list:
    return [
        {**det, "bbox": [
            det["bbox"][0] * scale_x,
            det["bbox"][1] * scale_y,
            det["bbox"][2] * scale_x,
            det["bbox"][3] * scale_y,
        ]}
        for det in detections
    ]


def _process_video(job_id: str, tmp_in_path: str, out_path: str, filename: str, settings_dict: dict) -> None:
    job = _jobs[job_id]

    if job.get("cancelled"):
        job["status"] = "cancelled"
        _cleanup_files(tmp_in_path)
        _save_jobs()
        return

    job["status"] = "processing"
    started_at = datetime.now(timezone.utc)
    job["started_at"] = started_at.isoformat()
    inference_runs = 0
    total_detections = 0

    try:
        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open the uploaded video file.")

        fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width: int = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height: int = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        job["total"] = total_frames
        job["video_fps"] = round(fps, 2)
        job["resolution"] = f"{width}x{height}"
        logger.info(
            "Job %s — processing '%s': %dx%d @ %.2f fps, ~%d frames",
            job_id, filename, width, height, fps, total_frames,
        )

        writer = cv2.VideoWriter(out_path, _OUTPUT_BACKEND, _OUTPUT_FOURCC, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialise video writer.")

        # Precompute resize parameters — downscale only, never upscale small videos
        if width > _INFER_WIDTH:
            infer_h = int(height * _INFER_WIDTH / width)
            scale_x = width / _INFER_WIDTH
            scale_y = height / infer_h
            do_resize = True
        else:
            scale_x = scale_y = 1.0
            do_resize = False

        infer_stride = 1 if settings_dict.get("inferEveryFrame") else _INFER_EVERY_N
        last_detections: list = []
        frame_index = 0
        cancelled = False
        try:
            while True:
                if job.get("cancelled"):
                    cancelled = True
                    break

                ok, frame = cap.read()
                if not ok:
                    break

                if frame_index % infer_stride == 0:
                    try:
                        infer_frame = cv2.resize(frame, (_INFER_WIDTH, infer_h)) if do_resize else frame
                        raw = run_inference(infer_frame)
                        last_detections = _scale_detections(raw, scale_x, scale_y) if do_resize else raw
                        inference_runs += 1
                        total_detections += len(raw)
                    except Exception as exc:
                        logger.warning(
                            "Job %s — inference failed on frame %d: %s",
                            job_id, frame_index, exc,
                        )

                writer.write(draw_annotations(frame, last_detections, settings_dict))
                frame_index += 1
                job["frame"] = frame_index

                if frame_index % 100 == 0:
                    logger.info("Job %s — %d/%d frames", job_id, frame_index, total_frames)
        finally:
            cap.release()
            writer.release()

        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()

        if cancelled:
            logger.info("Job %s — cancelled after %d frames (%.1fs)", job_id, frame_index, duration)
            job["status"] = "cancelled"
            _cleanup_files(tmp_in_path, out_path)
            _save_jobs()
            return

        throughput = frame_index / duration if duration > 0 else 0
        logger.info(
            "Job %s — finished %d frames for '%s' in %.1fs (%.1f fps throughput)",
            job_id, frame_index, filename, duration, throughput,
        )

        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=storage.VIDEO_TTL_DAYS)
        ).isoformat()

        # Try R2 first; fall back to local disk if R2 is not configured or upload fails
        r2_url = storage.upload(out_path, f"{job_id}.mp4")
        if r2_url:
            logger.info("Job %s — uploaded to R2: %s", job_id, r2_url)
            job["output_url"] = r2_url
            job["output_path"] = None
            job["storage"] = "r2"
            _cleanup_files(out_path)  # local copy no longer needed
        else:
            logger.info("Job %s — R2 not available, keeping on local disk", job_id)
            job["output_url"] = None
            job["output_path"] = out_path
            job["storage"] = "local"

        job["expires_at"] = expires_at
        job["filename"] = filename
        job["processing_duration_seconds"] = round(duration, 2)
        job["throughput_fps"] = round(throughput, 1)
        job["avg_detections"] = round(total_detections / inference_runs, 1) if inference_runs > 0 else 0
        job["status"] = "done"
        _cleanup_files(tmp_in_path)
        _write_log_entry(job_id, job, settings_dict)
        _save_jobs()

    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()
        logger.exception("Job %s — unexpected error after %.1fs", job_id, duration)
        job["status"] = "error"
        job["error"] = str(exc)
        job["processing_duration_seconds"] = round(duration, 2)
        _cleanup_files(tmp_in_path, out_path)
        _write_log_entry(job_id, job, settings_dict)
        _save_jobs()


def _process_video_travel(job_id: str, tmp_in_path: str, out_path: str, filename: str, settings_dict: dict) -> None:
    job = _jobs[job_id]
    job["status"] = "processing"
    started_at = datetime.now(timezone.utc)
    job["started_at"] = started_at.isoformat()

    if job.get("cancelled"):
        job["status"] = "cancelled"
        _cleanup_files(tmp_in_path)
        _save_jobs()
        return


    inference_runs = 0
    total_detections = 0

    try:
        clean_output_path = travel_detection(tmp_in_path, out_path, job_id, filename, job, logger, False, True)
        job["output_path"] = out_path
        job["status"] = "done"
        if clean_output_path:
            _cleanup_files(tmp_in_path, out_path)
        else:
            _cleanup_files(tmp_in_path)
        _write_log_entry(job_id, job, settings_dict)
        _save_jobs()


    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()
        logger.exception("Job %s — unexpected error after %.1fs", job_id, duration)
        job["status"] = "error"
        job["error"] = str(exc)
        job["processing_duration_seconds"] = round(duration, 2)
        _cleanup_files(tmp_in_path, out_path)
        _write_log_entry(job_id, job, settings_dict)
        _save_jobs()


@router.get("/model-status")
async def model_status():
    try:
        model = get_model()
        return {"status": "loaded", "model_type": type(model).__name__}
    except RuntimeError as exc:
        return {"status": "not loaded", "error": str(exc)}


@router.get("/sessions")
async def list_sessions():
    """Return all completed jobs, newest first, for the Replay page."""
    done = [
        {
            "jobId": job_id,
            "filename": job["filename"],
            "timestamp": job.get("timestamp", ""),
            "expiresAt": job.get("expires_at"),
        }
        for job_id, job in _jobs.items()
        if job["status"] == "done"
    ]
    done.sort(key=lambda s: s["timestamp"], reverse=True)
    return done


@router.post("/upload")
async def upload_video(request: Request, file=File(...), settings: str = Form("{}")):
    _validate_upload(file)

#    content_length = request.headers.get("content-length")
#    if content_length and int(content_length) > _MAX_UPLOAD_BYTES:
#        raise HTTPException(status_code=413, detail="File exceeds the 500 MB limit.")

    try:
        parsed_settings = json.loads(settings)
    except (json.JSONDecodeError, ValueError):
        parsed_settings = {}

    job_id = str(uuid.uuid4())

    tmp_in = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_in_path = tmp_in.name
    try:
        bytes_written = 0
        while True:
            chunk = await file.read(_CHUNK_SIZE)
            if not chunk:
                break
            bytes_written += len(chunk)
            if bytes_written > _MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="File exceeds the 500 MB limit.")
            tmp_in.write(chunk)
        tmp_in.flush()
        tmp_in.close()
    except Exception:
        tmp_in.close()
        _cleanup_files(tmp_in_path)
        raise

    _ensure_dirs()
    out_path = str(_REPLAYS_DIR / f"{job_id}.mp4")

    _jobs[job_id] = {
        "status": "queued",
        "frame": 0,
        "total": 0,
        "output_path": None,
        "output_url": None,
        "storage": None,
        "expires_at": None,
        "filename": file.filename or "video",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "error": None,
        "started_at": None,
        "processing_duration_seconds": None,
        "throughput_fps": None,
        "avg_detections": None,
        "video_fps": None,
        "resolution": None,
    }

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor,
        _process_video_travel,
        job_id,
        tmp_in_path,
        out_path,
        file.filename or "video",
        parsed_settings,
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
        "expires_at": job.get("expires_at"),
        "processing_duration_seconds": job.get("processing_duration_seconds"),
        "throughput_fps": job.get("throughput_fps"),
        "avg_detections": job.get("avg_detections"),
        "video_fps": job.get("video_fps"),
    }


@router.delete("/cancel/{job_id}")
async def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] not in ("queued", "processing"):
        raise HTTPException(status_code=400, detail="Job is not running.")
    job["cancelled"] = True
    return {"ok": True}


@router.get("/stream/{job_id}")
async def stream_video(job_id: str, request: Request):
    """Serve the annotated video. Redirects to R2 when available, else streams local file with range request support."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")

    if _is_expired(job):
        _evict_job(job_id)
        _save_jobs()
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    # R2 path — redirect; browser follows and streams directly from R2 (free egress)
    if job.get("storage") == "r2":
        url = job.get("output_url")
        if not url:
            raise HTTPException(status_code=404, detail="Video URL not found.")
        return RedirectResponse(url=url, status_code=302)

    # Local fallback — stream with HTTP range support for in-browser scrubbing
    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found on server.")

    file_size = Path(output_path).stat().st_size
    range_header = request.headers.get("Range")

    # No range header — serve the full file
    if not range_header:
        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    # Parse the Range header e.g. "bytes=0-1023"
    try:
        range_val = range_header.strip().replace("bytes=", "")
        start_str, end_str = range_val.split("-")
        start = int(start_str)
        end = int(end_str) if end_str else file_size - 1
    except (ValueError, AttributeError):
        raise HTTPException(status_code=416, detail="Invalid Range header.")

    if start >= file_size or end >= file_size or start > end:
        raise HTTPException(
            status_code=416,
            detail="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    chunk_size = end - start + 1

    def iter_file():
        with open(output_path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        iter_file(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_size),
        },
    )


@router.get("/result/{job_id}")
async def get_result(job_id: str):
    """Download the annotated video. Does NOT delete the job so replay still works."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")

    status = job["status"]
    if status in ("queued", "processing"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if status == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Processing failed.")

    if _is_expired(job):
        _evict_job(job_id)
        _save_jobs()
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    # R2 path — redirect to R2 URL for download
    if job.get("storage") == "r2":
        url = job.get("output_url")
        if not url:
            raise HTTPException(status_code=404, detail="Video URL not found.")
        return RedirectResponse(url=url, status_code=302)

    # Local fallback
    output_path = job.get("output_path")
    if not output_path or not Path(output_path).exists():
        raise HTTPException(status_code=404, detail="Video file not found on server.")

    download_name = job.get("filename", "annotated_output.mp4")
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=download_name,
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )
