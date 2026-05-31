from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from app.services import storage
from app.services.inference import draw_annotations, get_model, run_inference
from app.services.jobs import (
    REPLAYS_DIR,
    cleanup_expired_jobs,
    cleanup_files,
    ensure_replays_dir,
    faststart_video,
    is_expired,
    load_jobs,
    open_video_writer,
    save_jobs,
    stream_upload_to_tempfile,
    validate_upload,
)
from app.services.team_tracking import (
    GameType,
    TeamLabel,
    run_team_mode_phase_1,
    run_team_mode_phase_2,
)
logger = logging.getLogger(__name__)

router = APIRouter()

_JOBS_FILE = REPLAYS_DIR / "jobs.json"
_TEAM_SEED_DIR = REPLAYS_DIR / "team_seeds"
_TRAVEL_LOG_DIR = REPLAYS_DIR / "travel_detection_logs"

_INFER_EVERY_N = 3       # run YOLO every Nth frame; reuse detections for the rest
_INFER_WIDTH   = 640     # downscale to this width before inference
_LOG_FILE = REPLAYS_DIR / "processing_log.jsonl"

_ALLOWED_GAME_TYPES: set[GameType] = {"1v1", "2v2", "3v3", "4v4", "5v5"}

_LOG_EVERY_N_FRAMES   = 100      # progress log interval during video processing
_STREAM_CHUNK_BYTES   = 65536    # chunk size for HTTP Range streaming
_PLAYER_CROP_PREFIX   = "/video/player-crop"  # URL prefix for seed-frame crop images
_DEFAULT_VIDEO_FPS    = 25.0     # fallback when OpenCV can't read FPS from container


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


_jobs: dict[str, dict] = load_jobs(_JOBS_FILE)
# In-memory only: pickled per-track profiles + Phase-1 detection map. Too
# heavy / non-serialisable to persist to JSON, so a server restart between
# seeding and processing forces re-upload.
_team_state: dict[str, dict] = {}
_executor = ThreadPoolExecutor(max_workers=2)
_cleanup_expired()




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
    ensure_replays_dir()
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


def _process_video(job_id: str, tmp_in_path: str, out_path: str,
                   filename: str, settings_dict: dict,
                   travel_mode: bool = False) -> None:
    job = _jobs[job_id]
    if job.get("cancelled"):
        job["status"] = "cancelled"
        cleanup_files(tmp_in_path)
        save_jobs(_jobs, _JOBS_FILE)
        return

    job["status"] = "processing"
    started_at = datetime.now(timezone.utc)
    job["started_at"] = started_at.isoformat()
    inference_runs = 0
    total_detections = 0
    _travel_log_handler: logging.FileHandler | None = None

    try:
        cap = cv2.VideoCapture(tmp_in_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open the uploaded video file.")

        fps: float = cap.get(cv2.CAP_PROP_FPS) or _DEFAULT_VIDEO_FPS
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

        writer = open_video_writer(out_path, fps, width, height)

        detector = None
        if travel_mode:
            from app.services.travel_detection_service import TravelDetector
            detector = TravelDetector(width, height)
            _TRAVEL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            _travel_log_path = _TRAVEL_LOG_DIR / f"{job_id}.log"
            _travel_log_handler = logging.FileHandler(str(_travel_log_path), mode="w", encoding="utf-8")
            _travel_log_handler.setLevel(logging.DEBUG)
            _travel_log_handler.setFormatter(logging.Formatter(
                fmt="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
                datefmt="%H:%M:%S",
            ))
            logging.getLogger().addHandler(_travel_log_handler)
            logger.info("Job %s — travel detection log: %s", job_id, _travel_log_path)

        # Downscale-only resize parameters
        if width > _INFER_WIDTH:
            infer_h = int(height * _INFER_WIDTH / width)
            scale_x = width / _INFER_WIDTH
            scale_y = height / infer_h
            do_resize = True
        else:
            infer_h = height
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
                        infer_frame = (cv2.resize(frame, (_INFER_WIDTH, infer_h))
                                       if do_resize else frame)
                        raw = run_inference(infer_frame)
                        last_detections = (_scale_detections(raw, scale_x, scale_y)
                                           if do_resize else raw)
                        inference_runs += 1
                        total_detections += len(raw)
                    except Exception as exc:
                        logger.warning(
                            "Job %s — inference failed on frame %d: %s",
                            job_id, frame_index, exc,
                        )

                yolo_annotated = draw_annotations(frame, last_detections, settings_dict)
                if detector is not None:
                    writer.write(detector.process_frame(frame, yolo_annotated))
                else:
                    writer.write(yolo_annotated)
                frame_index += 1
                job["frame"] = frame_index

                if frame_index % _LOG_EVERY_N_FRAMES == 0:
                    logger.debug("Job %s — %d/%d frames", job_id, frame_index, total_frames)
        finally:
            cap.release()
            writer.release()

        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()

        if cancelled:
            logger.info("Job %s — cancelled after %d frames (%.1fs)", job_id, frame_index, duration)
            job["status"] = "cancelled"
            cleanup_files(tmp_in_path, out_path)
            save_jobs(_jobs, _JOBS_FILE)
            return

        throughput = frame_index / duration if duration > 0 else 0
        logger.info(
            "Job %s — finished %d frames for '%s' in %.1fs (%.1f fps throughput)",
            job_id, frame_index, filename, duration, throughput,
        )
        if detector is not None:
            detector.log_summary()
        faststart_video(out_path)

        job["processing_duration_seconds"] = round(duration, 2)
        job["throughput_fps"] = round(throughput, 1)
        job["avg_detections"] = round(total_detections / inference_runs, 1) if inference_runs > 0 else 0
        _finalise_job_storage(job, job_id, out_path, filename)
        cleanup_files(tmp_in_path)
        _write_log_entry(job_id, job, settings_dict)
        save_jobs(_jobs, _JOBS_FILE)

    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        duration = (completed_at - started_at).total_seconds()
        logger.exception("Job %s — unexpected error after %.1fs", job_id, duration)
        job["status"] = "error"
        job["error"]  = str(exc)
        job["processing_duration_seconds"] = round(duration, 2)
        cleanup_files(tmp_in_path, out_path)
        _write_log_entry(job_id, job, settings_dict)
        save_jobs(_jobs, _JOBS_FILE)
    finally:
        if _travel_log_handler is not None:
            try:
                logging.getLogger().removeHandler(_travel_log_handler)
                _travel_log_handler.close()
            except Exception:
                pass


def _finalise_job_storage(job: dict, job_id: str, out_path: str, filename: str) -> None:
    """Upload to R2 if available; otherwise keep locally. Sets job.status='done'."""
    expires_at = (
        datetime.now(timezone.utc) + timedelta(days=storage.VIDEO_TTL_DAYS)
    ).isoformat()
    r2_url = storage.upload(out_path, f"{job_id}.mp4")
    if r2_url:
        logger.info("Job %s — uploaded to R2: %s", job_id, r2_url)
        job["output_url"]  = r2_url
        job["output_path"] = None
        job["storage"]     = "r2"
        cleanup_files(out_path)
    else:
        logger.info("Job %s — R2 not available, keeping on local disk", job_id)
        job["output_url"]  = None
        job["output_path"] = out_path
        job["storage"]     = "local"
    job["expires_at"] = expires_at
    job["filename"]   = filename
    job["status"]     = "done"


# ── Team-mode workers ───────────────────────────────────────────────────────────

def _process_team_mode_phase_1(
    job_id: str,
    tmp_in_path: str,
    out_path: str,
    filename: str,
    game_type: GameType,
    jersey_colour_mode: bool = False,
) -> None:
    """Phase 1 worker: tracks the first N frames and produces seed data, then
    parks the job in `awaiting_seeds`. The video file is kept on disk until
    Phase 2 resumes (or the job is cancelled / evicted).

    When `jersey_colour_mode=True`, attempts auto-assignment by jersey colour
    after Phase 1. If confident, skips `awaiting_seeds` and kicks Phase 2 directly.
    """
    job = _jobs[job_id]
    if job.get("cancelled"):
        job["status"] = "cancelled"
        cleanup_files(tmp_in_path)
        save_jobs(_jobs, _JOBS_FILE)
        return

    job["status"] = "scanning"
    job["phase"]  = "scanning"

    def _progress(done: int, total: int) -> None:
        job["frame"] = done
        job["total"] = total or 0

    def _cancel() -> bool:
        return bool(job.get("cancelled"))

    try:
        seed_dir = _TEAM_SEED_DIR / job_id
        result = run_team_mode_phase_1(
            video_path=tmp_in_path,
            seed_dir=seed_dir,
            game_type=game_type,
            jersey_colour_mode=jersey_colour_mode,
            on_progress=_progress,
            on_cancel_check=_cancel,
        )

        if job.get("cancelled"):
            job["status"] = "cancelled"
            cleanup_files(tmp_in_path, out_path)
            save_jobs(_jobs, _JOBS_FILE)
            return

        _team_state[job_id] = {
            "tmp_in_path":     tmp_in_path,
            "out_path":        out_path,
            "filename":        filename,
            "game_type":       game_type,
            "profiles_blob":   result.profiles_blob,
            "detections_blob": result.detections_blob,
            "seed_frame_path": result.seed_frame_path,
        }

        job["seed_frame_path"]  = result.seed_frame_path
        job["seed_frame_index"] = result.seed_frame_index
        job["seed_players"]     = [
            {"track_id": p.track_id, "bbox": list(p.bbox),
             "crop_path": p.crop_path}
            for p in result.seed_players
        ]

        # Auto-assign path: confidence was sufficient → skip manual seeding
        if jersey_colour_mode and result.auto_seed_choices is not None:
            job["auto_assign_confidence"] = round(result.auto_confidence, 2)
            job["auto_assign_fallback"]   = False
            save_jobs(_jobs, _JOBS_FILE)
            logger.info(
                "Job %s — auto-assign confident (%.2f), kicking Phase 2 directly",
                job_id, result.auto_confidence,
            )
            _process_team_mode_phase_2(job_id, result.auto_seed_choices)
            return

        # Manual seeding path (or auto-assign fell back)
        if jersey_colour_mode:
            job["auto_assign_confidence"] = round(result.auto_confidence, 2)
            job["auto_assign_fallback"]   = True
        job["status"] = "awaiting_seeds"
        job["phase"]  = "awaiting_seeds"
        save_jobs(_jobs, _JOBS_FILE)
        logger.info("Job %s — Phase 1 done, awaiting seeds (%d players)",
                    job_id, len(result.seed_players))

    except Exception as exc:
        logger.exception("Job %s — Phase 1 error", job_id)
        job["status"] = "error"
        job["error"]  = str(exc)
        cleanup_files(tmp_in_path, out_path)
        save_jobs(_jobs, _JOBS_FILE)


def _process_team_mode_phase_2(job_id: str, seed_choices: dict[int, TeamLabel | None]) -> None:
    """Phase 2 worker: resumes once the user has assigned teams."""
    job = _jobs[job_id]
    state = _team_state.get(job_id)
    if state is None:
        job["status"] = "error"
        job["error"]  = "Team-mode state was lost (server may have restarted). Re-upload to retry."
        save_jobs(_jobs, _JOBS_FILE)
        return

    tmp_in_path = state["tmp_in_path"]
    out_path    = state["out_path"]
    filename    = state["filename"]

    job["status"] = "processing"
    job["phase"]  = "processing"
    job["frame"]  = 0

    def _progress(done: int, total: int) -> None:
        job["frame"] = done
        job["total"] = total or 0

    def _cancel() -> bool:
        return bool(job.get("cancelled"))

    detector = None
    if job.get("travel_detection"):
        cap_tmp = cv2.VideoCapture(tmp_in_path)
        w = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_tmp.release()
        from app.services.travel_detection_service import TravelDetector
        detector = TravelDetector(w, h, draw_possession_box=False)

    try:
        result = run_team_mode_phase_2(
            video_path=tmp_in_path,
            output_path=out_path,
            profiles_blob=state["profiles_blob"],
            phase1_detections_blob=state["detections_blob"],
            seed_choices=seed_choices,
            game_type=state["game_type"],
            on_progress=_progress,
            on_cancel_check=_cancel,
            frame_callback=detector.process_frame if detector else None,
        )

        if detector is not None:
            detector.log_summary()

        if job.get("cancelled"):
            job["status"] = "cancelled"
            cleanup_files(tmp_in_path, out_path)
            save_jobs(_jobs, _JOBS_FILE)
            return

        job["team_mode"] = True
        job["video_fps"]  = round(result.fps, 2)
        job["team_final_score"] = {"A": result.final_score[0], "B": result.final_score[1]}
        job["team_assignments"] = [
            {"track_id": a.track_id, "team": a.team, "source": a.source,
             "confidence": a.confidence}
            for a in result.assignments.values()
        ]
        # Populate crop_url for each stat. Player IDs are now sequential (1, 2, 3…);
        # crop_id_map translates them back to the original seed track_id used as the
        # crop filename. Also filter out phantom entries (unidentified tracks or
        # zero-activity rows that were never real players).
        seed_dir = _TEAM_SEED_DIR / job_id
        team_stats_out: list[dict] = []
        for s in result.stats.values():
            if s.team not in ("A", "B"):
                continue

            original_tid = result.crop_id_map.get(s.track_id, s.track_id)
            crop_file = seed_dir / f"player_{original_tid}.jpg"
            if crop_file.exists():
                s.crop_url = f"{_PLAYER_CROP_PREFIX}/{job_id}/{original_tid}"
            team_stats_out.append(s.to_dict())
        job["team_stats"] = team_stats_out
        job["team_events"] = [
            {
                "frame":            e.frame,
                "timestamp_s":      round(e.frame / result.fps, 1),
                "team":             e.team,
                "shooter_track":    e.shooter_track,
                "shooter_identity": e.shooter_identity,
                "attribution":      e.attribution,
            }
            for e in result.events
        ]

        # Build unified shot log combining all PS attempts with MAKE/MISS outcomes.
        fps = result.fps
        used_event_indices: set[int] = set()
        shot_log: list[dict] = []
        # Pre-index events by shooter identity so the inner look-up is O(1) not O(M).
        events_by_shooter: dict = {}
        for ei, e in enumerate(result.events):
            events_by_shooter.setdefault(e.shooter_identity, []).append((ei, e))
        for attempt in result.shot_attempts:
            if attempt["team"] is None:
                continue
            outcome = "miss"
            matched_frame = attempt["frame"]
            for ei, e in events_by_shooter.get(attempt["identity"], []):
                if ei in used_event_indices:
                    continue
                if 0 <= e.frame - attempt["frame"] <= 5 * fps:
                    outcome = "make"
                    matched_frame = e.frame
                    used_event_indices.add(ei)
                    break
            original_tid = result.crop_id_map.get(attempt["identity"], attempt["identity"])
            crop_file = seed_dir / f"player_{original_tid}.jpg"
            crop_url = (
                f"{_PLAYER_CROP_PREFIX}/{job_id}/{original_tid}"
                if crop_file.exists() else None
            )
            shot_log.append({
                "frame":       matched_frame,
                "timestamp_s": round(matched_frame / fps, 1),
                "team":        attempt["team"],
                "identity":    attempt["identity"],
                "outcome":     outcome,
                "crop_url":    crop_url,
            })
        # Add any MAKE events not matched to a shot attempt.
        # ball_in_hand attribution fires when no PS passed the basket-zone gate,
        # so those makes would otherwise be invisible in the shot breakdown.
        for ei, e in enumerate(result.events):
            if ei in used_event_indices:
                continue
            original_tid = result.crop_id_map.get(e.shooter_identity, e.shooter_identity)
            crop_file = seed_dir / f"player_{original_tid}.jpg"
            crop_url = (
                f"{_PLAYER_CROP_PREFIX}/{job_id}/{original_tid}"
                if crop_file.exists() else None
            )
            shot_log.append({
                "frame":       e.frame,
                "timestamp_s": round(e.frame / fps, 1),
                "team":        e.team,
                "identity":    e.shooter_identity,
                "outcome":     "make",
                "crop_url":    crop_url,
            })
        shot_log.sort(key=lambda x: x["frame"])
        job["team_shot_log"] = shot_log

        _finalise_job_storage(job, job_id, out_path, filename)
        cleanup_files(tmp_in_path)
        _team_state.pop(job_id, None)
        save_jobs(_jobs, _JOBS_FILE)

    except Exception as exc:
        logger.exception("Job %s — Phase 2 error", job_id)
        job["status"] = "error"
        job["error"]  = str(exc)
        cleanup_files(tmp_in_path, out_path)
        save_jobs(_jobs, _JOBS_FILE)



@router.get("/model-status")
async def model_status() -> dict[str, str]:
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
async def upload_video(
    request: Request,
    file=File(...),
    settings: str = Form("{}"),
    team_mode: bool = Form(False),
    game_type: str = Form("3v3"),
    jersey_colour_mode: bool = Form(False),
    travel_detection_enabled: bool = Form(False),
):
    validate_upload(file)

    try:
        parsed_settings = json.loads(settings)
    except (json.JSONDecodeError, ValueError):
        parsed_settings = {}

    if team_mode and game_type not in _ALLOWED_GAME_TYPES:
        raise HTTPException(status_code=422,
                            detail=f"game_type must be one of {sorted(_ALLOWED_GAME_TYPES)}")

    job_id = str(uuid.uuid4())
    tmp_in_path, _ = await stream_upload_to_tempfile(file, suffix=".mp4")

    ensure_replays_dir()
    out_path = str(REPLAYS_DIR / f"{job_id}.mp4")

    _jobs[job_id] = {
        "status":              "queued",
        "frame":               0,
        "total":               0,
        "output_path":         None,
        "output_url":          None,
        "storage":             None,
        "expires_at":          None,
        "filename":            file.filename or "video",
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "error":               None,
        "team_mode":           bool(team_mode),
        "game_type":           game_type if team_mode else None,
        "jersey_colour_mode":  bool(jersey_colour_mode) if team_mode else False,
        "phase":               None,
        "travel_detection":    bool(travel_detection_enabled),
        "started_at":          None,
        "processing_duration_seconds": None,
        "throughput_fps":      None,
        "avg_detections":      None,
        "video_fps":           None,
        "resolution":          None,
    }
    logger.info(
        "Job %s queued for '%s' (team_mode=%s game_type=%s jersey_colour_mode=%s travel_detection=%s)",
        job_id, file.filename, team_mode,
        game_type if team_mode else "-",
        jersey_colour_mode if team_mode else "-",
        bool(travel_detection_enabled),
    )

    loop = asyncio.get_running_loop()
    if team_mode:
        loop.run_in_executor(
            _executor, _process_team_mode_phase_1,
            job_id, tmp_in_path, out_path,
            file.filename or "video", game_type,
            bool(jersey_colour_mode),
        )
    else:
        loop.run_in_executor(
            _executor, _process_video,
            job_id, tmp_in_path, out_path,
            file.filename or "video", parsed_settings,
            bool(travel_detection_enabled),
        )

    return {"job_id": job_id, "team_mode": bool(team_mode)}


@router.get("/progress/{job_id}")
async def get_progress(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    response = {
        "status":     job["status"],
        "frame":      job["frame"],
        "total":      job["total"],
        "error":      job["error"],
        "expires_at": job.get("expires_at"),
        "team_mode":        bool(job.get("team_mode")),
        "phase":            job.get("phase"),
        "travel_detection": bool(job.get("travel_detection")),
        "processing_duration_seconds": job.get("processing_duration_seconds"),
        "throughput_fps": job.get("throughput_fps"),
        "avg_detections": job.get("avg_detections"),
        "video_fps": job.get("video_fps"),
    }
    if job["status"] == "awaiting_seeds":
        response["seed_players_count"] = len(job.get("seed_players", []) or [])
        response["seed_frame_index"]   = job.get("seed_frame_index")
    if job.get("team_mode") and job.get("jersey_colour_mode"):
        response["auto_assign_confidence"] = job.get("auto_assign_confidence")
        response["auto_assign_fallback"]   = job.get("auto_assign_fallback")
    if job["status"] == "done" and job.get("team_mode"):
        response["team_final_score"] = job.get("team_final_score")
        response["team_stats"]       = job.get("team_stats")
        response["team_events"]      = job.get("team_events")
        response["team_shot_log"]    = job.get("team_shot_log")
    return response


@router.delete("/cancel/{job_id}")
async def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] not in ("queued", "processing", "scanning", "awaiting_seeds"):
        raise HTTPException(status_code=400, detail="Job is not running.")
    job["cancelled"] = True
    # awaiting_seeds parks indefinitely — flip status now so the UI doesn't hang
    if job["status"] == "awaiting_seeds":
        job["status"] = "cancelled"
        state = _team_state.pop(job_id, None)
        if state:
            cleanup_files(state.get("tmp_in_path"), state.get("out_path"))
        save_jobs(_jobs, _JOBS_FILE)
    return {"ok": True}


# ── Team-mode endpoints ────────────────────────────────────────────────────────

@router.get("/player-crop/{job_id}/{seed_tid}")
async def get_player_crop(job_id: str, seed_tid: int):
    """Serve the per-player seed-frame crop JPEG.

    Used by the Upload page stats table to render a small avatar next to
    each player ID so users can match the on-screen identity numbers to
    actual people. The crops are written during Phase 1 (see
    `run_team_mode_phase_1`) at `<seed_dir>/player_<seed_tid>.jpg`.
    """
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    crop_path = _TEAM_SEED_DIR / job_id / f"player_{seed_tid}.jpg"
    if not crop_path.exists():
        raise HTTPException(status_code=404, detail="Player crop not found.")
    return FileResponse(str(crop_path), media_type="image/jpeg")


@router.get("/seed-frame/{job_id}")
async def get_seed_frame(job_id: str):
    """Return the seed-frame JPEG plus the clickable player bboxes."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "awaiting_seeds":
        raise HTTPException(status_code=409, detail=f"Job is not in awaiting_seeds (status={job['status']})")
    seed_path = job.get("seed_frame_path")
    if not seed_path or not Path(seed_path).exists():
        raise HTTPException(status_code=404, detail="Seed frame not found on server.")
    img = cv2.imread(seed_path)
    h, w = (img.shape[0], img.shape[1]) if img is not None else (0, 0)
    # Inline-base64 the JPEG so the frontend doesn't need a separate fetch
    with open(seed_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return {
        "image_b64":  b64,
        "width":      w,
        "height":     h,
        "players":    job.get("seed_players", []),
        "game_type":  job.get("game_type"),
    }


class SeedTeamsBody(BaseModel):
    # Maps str(track_id) → "A" | "B" | null. JSON ints can be flaky as keys.
    assignments: dict[str, str | None]


@router.post("/seed-teams/{job_id}")
async def seed_teams(job_id: str, body: SeedTeamsBody):
    """Accept the user's team assignments and kick off Phase 2."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "awaiting_seeds":
        raise HTTPException(status_code=409, detail=f"Job is not in awaiting_seeds (status={job['status']})")

    seed_choices: dict[int, TeamLabel | None] = {}
    for k, v in body.assignments.items():
        try:
            tid = int(k)
        except ValueError:
            continue
        if v in ("A", "B"):
            seed_choices[tid] = v   # type: ignore[assignment]
        else:
            seed_choices[tid] = None

    has_a = any(v == "A" for v in seed_choices.values())
    has_b = any(v == "B" for v in seed_choices.values())
    if not (has_a and has_b):
        raise HTTPException(
            status_code=422,
            detail="At least one player must be assigned to Team A and one to Team B.",
        )

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor, _process_team_mode_phase_2,
        job_id, seed_choices,
    )
    return {"ok": True}


@router.get("/stream/{job_id}")
async def stream_video(job_id: str, request: Request):
    """Serve the annotated video. Redirects to R2 when available, else streams local file with range request support."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=202, detail="Processing not complete yet.")

    if is_expired(job):
        _evict_job(job_id)
        save_jobs(_jobs, _JOBS_FILE)
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    if job.get("storage") == "r2":
        url = job.get("output_url")
        if not url:
            raise HTTPException(status_code=404, detail="Video URL not found.")
        return RedirectResponse(url=url, status_code=302)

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
    except ValueError:
        raise HTTPException(status_code=416, detail="Invalid Range header.")

    if start >= file_size or end >= file_size or start > end:
        raise HTTPException(
            status_code=416, detail="Range Not Satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    chunk_size = end - start + 1

    def iter_file():
        with open(output_path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(_STREAM_CHUNK_BYTES, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        iter_file(), status_code=206, media_type="video/mp4",
        headers={
            "Content-Range":  f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges":  "bytes",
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
    if status in ("queued", "processing", "scanning", "awaiting_seeds"):
        raise HTTPException(status_code=202, detail="Processing not complete yet.")
    if status == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Processing failed.")

    if is_expired(job):
        _evict_job(job_id)
        save_jobs(_jobs, _JOBS_FILE)
        raise HTTPException(status_code=410, detail="Video has expired and been deleted.")

    if job.get("storage") == "r2":
        url = job.get("output_url")
        if not url:
            raise HTTPException(status_code=404, detail="Video URL not found.")
        return RedirectResponse(url=url, status_code=302)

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
