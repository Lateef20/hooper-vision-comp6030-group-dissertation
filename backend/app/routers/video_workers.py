from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

import cv2

from app.services import storage
from app.services.inference import draw_annotations, run_inference
from app.services.jobs import (
    cleanup_files,
    ensure_replays_dir,
    faststart_video,
    open_video_writer,
    save_jobs,
)
from app.services.team_tracking import GameType, TeamLabel, run_team_mode_phase_1, run_team_mode_phase_2
from app.routers.video_state import (
    _DEFAULT_VIDEO_FPS,
    _INFER_EVERY_N,
    _INFER_WIDTH,
    _JOBS_FILE,
    _LOG_EVERY_N_FRAMES,
    _LOG_FILE,
    _PLAYER_CROP_PREFIX,
    _TEAM_SEED_DIR,
    _TRAVEL_LOG_DIR,
    _jobs,
    _team_state,
)

logger = logging.getLogger(__name__)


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


def _process_team_mode_phase_1(
    job_id: str,
    tmp_in_path: str,
    out_path: str,
    filename: str,
    game_type: GameType,
) -> None:
    """Phase 1 worker: scans the full video, builds track profiles, parks at awaiting_seeds."""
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

        fps = result.fps
        used_event_indices: set[int] = set()
        shot_log: list[dict] = []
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
        # Add MAKE events not matched to a shot attempt (ball_in_hand attribution).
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

        faststart_video(out_path)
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
