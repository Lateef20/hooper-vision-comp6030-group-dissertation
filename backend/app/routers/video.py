from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from app.services.inference import get_model
from app.services.jobs import (
    ensure_replays_dir,
    is_expired,
    save_jobs,
    stream_upload_to_tempfile,
    validate_upload,
)
from app.services.team_tracking import GameType, TeamLabel
from app.routers.video_state import (
    _ALLOWED_GAME_TYPES,
    _JOBS_FILE,
    _PLAYER_CROP_PREFIX,
    _STREAM_CHUNK_BYTES,
    _TEAM_SEED_DIR,
    _cleanup_expired,
    _evict_job,
    _executor,
    _jobs,
    _team_state,
)
from app.routers.video_workers import (
    _process_team_mode_phase_1,
    _process_team_mode_phase_2,
    _process_video,
)
from app.services.jobs import REPLAYS_DIR

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Utility endpoints ──────────────────────────────────────────────────────────

@router.get("/model-status")
async def model_status() -> dict[str, str]:
    try:
        model = get_model()
        return {"status": "loaded", "model_type": type(model).__name__}
    except RuntimeError as exc:
        return {"status": "not loaded", "error": str(exc)}


@router.get("/sessions")
async def list_sessions():
    """Return all completed jobs (video + shot), newest first, for the Replay page."""
    from app.routers.shot import _jobs as shot_jobs

    video_done = [
        {
            "jobId":           job_id,
            "filename":        job["filename"],
            "timestamp":       job.get("timestamp", ""),
            "expiresAt":       job.get("expires_at"),
            "type":            "video",
            "teamMode":        job.get("team_mode", False),
            "gameType":        job.get("game_type"),
            "travelDetection": job.get("travel_detection", False),
        }
        for job_id, job in _jobs.items()
        if job["status"] == "done"
    ]

    shot_done = [
        {
            "jobId":     job_id,
            "filename":  job.get("filename", "shot"),
            "timestamp": job.get("timestamp", ""),
            "expiresAt": job.get("expires_at"),
            "type":      "shot",
        }
        for job_id, job in shot_jobs.items()
        if job["status"] == "done"
    ]

    done = video_done + shot_done
    done.sort(key=lambda s: s["timestamp"], reverse=True)
    return done


# ── Upload ─────────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_video(
    request: Request,
    file=File(...),
    settings: str = Form("{}"),
    team_mode: bool = Form(False),
    game_type: str = Form("3v3"),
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
        "Job %s queued for '%s' (team_mode=%s game_type=%s travel_detection=%s)",
        job_id, file.filename, team_mode,
        game_type if team_mode else "-",
        bool(travel_detection_enabled),
    )

    loop = asyncio.get_running_loop()
    if team_mode:
        loop.run_in_executor(
            _executor, _process_team_mode_phase_1,
            job_id, tmp_in_path, out_path,
            file.filename or "video", game_type,
        )
    else:
        loop.run_in_executor(
            _executor, _process_video,
            job_id, tmp_in_path, out_path,
            file.filename or "video", parsed_settings,
            bool(travel_detection_enabled),
        )

    return {"job_id": job_id, "team_mode": bool(team_mode)}


# ── Progress / cancel ──────────────────────────────────────────────────────────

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
    if job["status"] == "awaiting_seeds":
        job["status"] = "cancelled"
        state = _team_state.pop(job_id, None)
        if state:
            from app.services.jobs import cleanup_files
            cleanup_files(state.get("tmp_in_path"), state.get("out_path"))
        save_jobs(_jobs, _JOBS_FILE)
    return {"ok": True}


# ── Video streaming / download ─────────────────────────────────────────────────

@router.get("/stream/{job_id}")
async def stream_video(job_id: str, request: Request):
    """Serve the annotated video. Redirects to R2 when available, else streams locally with range support."""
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

    if not range_header:
        return FileResponse(
            path=output_path,
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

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
    """Download the annotated video."""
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


# ── Team-mode endpoints ────────────────────────────────────────────────────────

@router.get("/player-crop/{job_id}/{seed_tid}")
async def get_player_crop(job_id: str, seed_tid: int):
    """Serve the per-player seed-frame crop JPEG."""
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
    with open(seed_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    raw_players = job.get("seed_players", [])
    players_out = [{**p, "display_id": i} for i, p in enumerate(raw_players, start=1)]
    return {
        "image_b64":  b64,
        "width":      w,
        "height":     h,
        "players":    players_out,
        "game_type":  job.get("game_type"),
        "frame_idx":  job.get("seed_frame_index", 0),
    }


@router.get("/seed-frame/{job_id}/candidates")
async def get_seed_frame_candidates(job_id: str, n: int = 10):
    """Return up to N thumbnail candidates for the user to pick from."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "awaiting_seeds":
        raise HTTPException(status_code=409, detail="Job is not in awaiting_seeds state.")
    state = _team_state.get(job_id)
    if state is None:
        logger.warning("candidates: team state not found for job %s (server restart?)", job_id)
        return []

    import pickle as _pkl
    from app.services.team_tracking.assignment import pick_top_n_seed_frames
    from app.services.team_tracking.pipeline import _MIN_SEED_CROPS
    from app.services.team_tracking.types import players_per_team as _ppt, _PLAYER_CLS

    try:
        profiles = _pkl.loads(state["profiles_blob"])
        dets     = _pkl.loads(state["detections_blob"])
        expected = _ppt(state["game_type"])
        valid_tids = {tid for tid, prof in profiles.items() if len(prof.crops) >= _MIN_SEED_CROPS}
        logger.info("candidates: %d profiles, %d valid_tids, game=%s, video=%s",
                    len(profiles), len(valid_tids), state["game_type"], state["tmp_in_path"])

        cap_probe = cv2.VideoCapture(state["tmp_in_path"])
        fw = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_probe.release()

        if not valid_tids:
            logger.warning("candidates: valid_tids empty — falling back to all profiles")
            valid_tids = set(profiles.keys())

        candidate_idxs = pick_top_n_seed_frames(
            dets, expected_players=expected, n=n,
            frame_width=fw, frame_height=fh,
            valid_track_ids=valid_tids,
        )
        logger.info("candidates: picked %d candidate frames: %s", len(candidate_idxs), candidate_idxs)

        thumbnails = []
        cap = cv2.VideoCapture(state["tmp_in_path"])
        for fi in candidate_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                logger.warning("candidates: could not read frame %d", fi)
                continue
            th_w = 320
            th_h = int(frame.shape[0] * th_w / frame.shape[1])
            thumb = cv2.resize(frame, (th_w, th_h))
            _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64 = base64.b64encode(buf).decode("ascii")
            n_valid = len({
                d.track_id for d in dets.get(fi, [])
                if d.cls_id == _PLAYER_CLS and d.track_id in valid_tids
            })
            thumbnails.append({"frame_idx": fi, "image_b64": b64, "player_count": n_valid})
        cap.release()
        logger.info("candidates: returning %d thumbnails for job %s", len(thumbnails), job_id)
        return thumbnails
    except Exception:
        logger.exception("candidates endpoint failed for job %s", job_id)
        return []


class SelectFrameBody(BaseModel):
    frame_idx: int


@router.post("/seed-frame/{job_id}/select")
async def select_seed_frame(job_id: str, body: SelectFrameBody):
    """Render a user-chosen frame for team assignment."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "awaiting_seeds":
        raise HTTPException(status_code=409, detail="Job is not in awaiting_seeds state.")
    state = _team_state.get(job_id)
    if state is None:
        raise HTTPException(status_code=400, detail="Team state not found.")

    import pickle as _pkl2
    from app.services.team_tracking.pipeline import render_seed_frame as _render2

    profiles = _pkl2.loads(state["profiles_blob"])
    dets2    = _pkl2.loads(state["detections_blob"])
    seed_dir = _TEAM_SEED_DIR / job_id
    game_type = state["game_type"]

    seed_path, seed_players = _render2(
        profiles, dets2, state["tmp_in_path"], seed_dir, body.frame_idx,
    )

    job["seed_frame_index"] = body.frame_idx
    job["seed_frame_path"]  = str(seed_path)
    job["seed_players"] = [
        {"track_id": p.track_id, "bbox": list(p.bbox), "crop_path": p.crop_path}
        for p in seed_players
    ]

    img = cv2.imread(str(seed_path))
    h, w = img.shape[:2]
    with open(seed_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")

    raw_players = job["seed_players"]
    players_out = [{**p, "display_id": i} for i, p in enumerate(raw_players, start=1)]
    logger.info("Seed frame selected for job %s — frame %d, %d players",
                job_id, body.frame_idx, len(seed_players))
    return {"image_b64": b64, "width": w, "height": h,
            "players": players_out, "game_type": game_type,
            "frame_idx": body.frame_idx}


@router.post("/seed-frame/{job_id}/refresh")
async def refresh_seed_frame(job_id: str):
    """Find the next best seed frame, skipping previously shown ones."""
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "awaiting_seeds":
        raise HTTPException(status_code=409, detail="Job is not in awaiting_seeds state.")
    state = _team_state.get(job_id)
    if state is None:
        raise HTTPException(status_code=400, detail="Team state not found — cannot refresh.")

    import pickle as _pickle
    from app.services.team_tracking.assignment import pick_seed_frame as _pick
    from app.services.team_tracking.pipeline import render_seed_frame as _render, _MIN_SEED_CROPS as _MSC
    from app.services.team_tracking.types import players_per_team as _ppt

    profiles = _pickle.loads(state["profiles_blob"])
    dets     = _pickle.loads(state["detections_blob"])
    game_type = state["game_type"]
    expected  = _ppt(game_type)
    seen      = set(job.get("seen_seed_frames") or [])

    cap_p = cv2.VideoCapture(state["tmp_in_path"])
    fw = int(cap_p.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap_p.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_p.release()

    valid_tids = {tid for tid, prof in profiles.items() if len(prof.crops) >= _MSC}

    new_idx = _pick(dets, expected, fw, fh, exclude_frames=seen,
                    min_players=max(expected, expected + 1), valid_track_ids=valid_tids)
    if new_idx is None:
        new_idx = _pick(dets, expected, fw, fh, exclude_frames=seen,
                        valid_track_ids=valid_tids)
    if new_idx is None:
        raise HTTPException(status_code=404, detail="No more alternative seed frames available.")

    seed_dir = _TEAM_SEED_DIR / job_id
    seed_path, seed_players = _render(profiles, dets, state["tmp_in_path"], seed_dir, new_idx)

    job["seen_seed_frames"] = list(seen | {new_idx})
    job["seed_frame_index"] = new_idx
    job["seed_frame_path"]  = str(seed_path)
    job["seed_players"] = [
        {"track_id": p.track_id, "bbox": list(p.bbox), "crop_path": p.crop_path}
        for p in seed_players
    ]

    img = cv2.imread(str(seed_path))
    h, w = img.shape[:2]
    with open(seed_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    logger.info("Seed frame refreshed for job %s — new frame %d, %d players",
                job_id, new_idx, len(seed_players))
    players_out = [{**p, "display_id": i} for i, p in enumerate(job["seed_players"], start=1)]
    return {"image_b64": b64, "width": w, "height": h,
            "players": players_out, "game_type": game_type,
            "frame_idx": new_idx}


class SeedTeamsBody(BaseModel):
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

    from app.services.team_tracking.types import players_per_team as _ppt
    _expected = _ppt(job["game_type"])
    _count_a  = sum(1 for v in seed_choices.values() if v == "A")
    _count_b  = sum(1 for v in seed_choices.values() if v == "B")
    if _count_a > _expected or _count_b > _expected:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{job['game_type']} expects exactly {_expected} seed(s) per team, "
                f"got A={_count_a}, B={_count_b}."
            ),
        )

    loop = asyncio.get_running_loop()
    loop.run_in_executor(
        _executor, _process_team_mode_phase_2,
        job_id, seed_choices,
    )
    return {"ok": True}
