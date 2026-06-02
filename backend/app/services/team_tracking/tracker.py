"""BoT-SORT-backed player tracker. Thin wrapper around `model.track()`
that yields per-frame track detections plus a callback for cancellation /
progress."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import cv2
import numpy as np

from app.core.detection_thresholds import (
    CONF as _CONF,
    SAHI_BALL_CONF,
    SAHI_BALL_OVERLAP,
    SAHI_BALL_SLICE_HEIGHT,
    SAHI_BALL_SLICE_WIDTH,
)
from app.services.inference import MODEL_PATH, get_model

from .types import (
    _BALL_CLS,
    _BASKET_CLS,
    _BIB_CLS,
    _PLAYER_CLS,
    _SHOOT_CLS,
    TrackDetection,
)

logger = logging.getLogger(__name__)

_TRACKER_CFG_PATH = Path(__file__).resolve().parents[3] / "cfg" / "botsort_basketball.yaml"

# Lazy-loaded SAHI detection model. None until first use; False if SAHI
# isn't installed (graceful degradation — pipeline still works, just no
# SAHI fallback). The SAHI wrapper holds a separate YOLO instance because
# SAHI's AutoDetectionModel takes ownership of the model.
_SAHI_MODEL = None
_SAHI_AVAILABLE: bool | None = None


def _try_load_sahi_model():
    """Load the SAHI-wrapped YOLO model for ball-only sliced inference.

    Falls back gracefully if SAHI isn't installed — the function returns
    None and `_SAHI_AVAILABLE` is set to False so future calls skip without
    re-attempting the import.
    """
    global _SAHI_MODEL, _SAHI_AVAILABLE
    if _SAHI_AVAILABLE is not None:
        return _SAHI_MODEL
    try:
        from sahi import AutoDetectionModel
        _SAHI_MODEL = AutoDetectionModel.from_pretrained(
            model_type="yolov8",   # ultralytics format covers YOLO26 too
            model_path=str(MODEL_PATH),
            confidence_threshold=SAHI_BALL_CONF,
            device="cuda" if _cuda_available() else "cpu",
        )
        _SAHI_AVAILABLE = True
        logger.info("SAHI sliced-inference model loaded for ball-only fallback")
    except ImportError:
        logger.info(
            "SAHI not installed — ball-only sliced fallback disabled. "
            "`pip install sahi` to enable. Pipeline continues without it."
        )
        _SAHI_AVAILABLE = False
    except Exception:
        logger.exception("Failed to load SAHI model — disabling sliced fallback")
        _SAHI_AVAILABLE = False
    return _SAHI_MODEL


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _sahi_ball_detect(
    frame: np.ndarray,
    frame_idx: int,
) -> list[TrackDetection]:
    """Run SAHI sliced inference on the frame, return ONLY ball detections
    (cls_id == _BALL_CLS) above SAHI_BALL_CONF as `TrackDetection`s with
    `track_id = -1` (no tracker on this path).
    """
    model = _try_load_sahi_model()
    if model is None:
        return []
    try:
        from sahi.predict import get_sliced_prediction
        result = get_sliced_prediction(
            frame,
            model,
            slice_height=SAHI_BALL_SLICE_HEIGHT,
            slice_width=SAHI_BALL_SLICE_WIDTH,
            overlap_height_ratio=SAHI_BALL_OVERLAP,
            overlap_width_ratio=SAHI_BALL_OVERLAP,
            verbose=0,
        )
    except Exception:
        logger.exception("SAHI sliced inference failed at frame %d — skipping", frame_idx)
        return []
    out: list[TrackDetection] = []
    for pred in result.object_prediction_list:
        if pred.category.id != _BALL_CLS:
            continue
        if pred.score.value < SAHI_BALL_CONF:
            continue
        b = pred.bbox
        out.append(TrackDetection(
            frame=frame_idx,
            track_id=-1,
            cls_id=_BALL_CLS,
            bbox=(float(b.minx), float(b.miny), float(b.maxx), float(b.maxy)),
            conf=float(pred.score.value),
        ))
    if out:
        logger.info(
            "SAHI ball fallback — frame %d: recovered %d ball detection(s) the main pass missed",
            frame_idx, len(out),
        )
    return out


def _tracker_cfg() -> str:
    """Use the project's BoT-SORT yaml when present; otherwise fall back to
    the ultralytics built-in 'bytetrack.yaml' (BoT-SORT and ByteTrack are
    both supported by `model.track`)."""
    if _TRACKER_CFG_PATH.exists():
        return str(_TRACKER_CFG_PATH)
    return "bytetrack.yaml"


def iter_tracked_frames(
    video_path: str,
    max_frames: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_cancel_check: Callable[[], bool] | None = None,
) -> Iterable[tuple[int, np.ndarray, list[TrackDetection]]]:
    """Yield `(frame_index, frame_bgr, detections)` for every frame of the
    video — up to `max_frames` if provided.

    Detections include the track id when ultralytics returned one (Player
    and PlayerShooting tracks always do; balls and baskets may not).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None:
        total = min(total, max_frames)

    model = get_model()
    if hasattr(model, "predictor") and model.predictor is not None:
        model.predictor = None

    # Set deterministic seeds so ReID embedding computation produces identical
    # results across runs. Without this, GPU floating-point non-determinism in
    # the ReID model causes different track assignments on successive uploads of
    # the same video, leading to some players disappearing between runs.
    try:
        import torch as _torch
        _torch.manual_seed(0)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(0)
        _torch.backends.cudnn.deterministic = True
        _torch.backends.cudnn.benchmark = False
    except Exception:
        pass

    cfg = _tracker_cfg()
    fi = 0
    try:
        while True:
            if on_cancel_check and on_cancel_check():
                logger.info("Tracking cancelled at frame %d/%d", fi, total)
                break
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and fi >= max_frames:
                break

            # Pre-filter at the LOWEST per-class threshold (0.05 for Ball/Player).
            # The per-class filter below does the real cls-specific filtering.
            # Previously this was 0.10, which silently dropped Player and PS
            # detections at conf 0.05-0.10 — exactly the weak detections we
            # need to keep tracks alive through partial occlusion.
            results = model.track(frame, persist=True, verbose=False, tracker=cfg, conf=0.05)
            dets: list[TrackDetection] = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if conf < _CONF.get(cls_id, 0.10):
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    tid = ids[i] if i < len(ids) else None
                    # Tracks are only reliably maintained for Player + Shooting;
                    # treat untracked detections as track_id = -1 so the caller
                    # can still attribute by spatial proximity.
                    dets.append(TrackDetection(
                        frame=fi,
                        track_id=int(tid) if tid is not None else -1,
                        cls_id=cls_id,
                        bbox=(float(x1), float(y1), float(x2), float(y2)),
                        conf=conf,
                    ))

            yield fi, frame, dets
            fi += 1
            if on_progress:
                on_progress(fi, total)
    finally:
        cap.release()


def crop_bbox(frame: np.ndarray, bbox: tuple[float, float, float, float],
              pad: int = 2) -> np.ndarray:
    """Slice a bbox out of the frame with a small pad. Always returns an
    H×W×3 array (possibly empty if the bbox is degenerate)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1i = max(0, int(x1) - pad)
    y1i = max(0, int(y1) - pad)
    x2i = min(w, int(x2) + pad)
    y2i = min(h, int(y2) + pad)
    if x2i <= x1i or y2i <= y1i:
        return np.zeros((0, 0, 3), dtype=frame.dtype)
    return frame[y1i:y2i, x1i:x2i].copy()
