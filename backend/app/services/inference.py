from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from ultralytics import YOLO

from app.core.config import settings

logger = logging.getLogger(__name__)

_MODELS_DIR: Path = Path(__file__).resolve().parents[2] / "models"


def _resolve_model_path() -> Path:
    """Honour `settings.model_filename`. Absolute paths pass through;
    bare filenames are looked up in `backend/models/`."""
    p = Path(settings.model_filename)
    return p if p.is_absolute() else _MODELS_DIR / p


MODEL_PATH: Path = _resolve_model_path()

_model: YOLO | None = None

_PALETTE = [
    (0, 255, 0),    # green
    (255, 0, 0),    # blue
    (0, 0, 255),    # red
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
    (255, 165, 0),  # orange
    (128, 0, 128),  # purple
    (0, 128, 255),  # sky-blue
]


class Detection(TypedDict):
    bbox: list[float]
    confidence: float
    class_id: int
    class_name: str


def load_model() -> None:
    global _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLOv8 weights not found at expected path: {MODEL_PATH}"
        )

    import torch as _torch
    _device = "cuda" if _torch.cuda.is_available() else "cpu"
    size_mb = MODEL_PATH.stat().st_size / 1024 / 1024
    logger.info(
        "Loading model: %s (%.1f MB) on device=%s (CUDA available: %s) …",
        MODEL_PATH.name, size_mb, _device, _torch.cuda.is_available(),
    )
    _model = YOLO(str(MODEL_PATH))
    class_names = list(_model.names.values()) if hasattr(_model, "names") else []
    logger.info(
        "Model loaded: %s — %d classes: %s",
        MODEL_PATH.name, len(class_names), ", ".join(class_names),
    )


def get_model() -> YOLO:
    if _model is None:
        raise RuntimeError(
            "YOLOv8 model has not been loaded. "
            "Ensure load_model() is called during application startup."
        )
    return _model


def run_inference(frame: np.ndarray) -> list[Detection]:
    model = get_model()
    results = model(frame, verbose=False)

    detections: list[Detection] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        names: dict[int, str] = result.names
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf: float = float(box.conf[0])
            cls_id: int = int(box.cls[0])
            cls_name = names.get(cls_id, str(cls_id))
            detections.append(
                Detection(
                    bbox=[x1, y1, x2, y2],
                    confidence=round(conf, 4),
                    class_id=cls_id,
                    class_name=cls_name,
                )
            )
            logger.debug(
                "Detection: %s conf=%.2f bbox=[%.0f,%.0f,%.0f,%.0f]",
                cls_name, conf, x1, y1, x2, y2,
            )

    if detections:
        counts: dict[str, int] = {}
        for d in detections:
            counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
        logger.debug("Inference result: %s", ", ".join(f"{v} {k}" for k, v in counts.items()))
    else:
        logger.debug("Inference result: no detections")

    return detections


def draw_annotations(
    frame: np.ndarray,
    detections: list[Detection],
    draw_settings: dict | None = None,
) -> np.ndarray:
    if draw_settings is None:
        draw_settings = {}

    draw_boxes  = draw_settings.get("boundingBoxes", True)
    draw_labels = draw_settings.get("labels", True)
    # skeleton / playerId / ballTrail require pose estimation and tracking — not yet implemented

    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        cls_id = det["class_id"]
        colour = _PALETTE[cls_id % len(_PALETTE)]

        if draw_boxes:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thickness=2)

        if draw_labels:
            label = f"{det['class_name']} {det['confidence']:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, thickness=1
            )
            label_y = max(y1, text_h + baseline)
            cv2.rectangle(
                annotated,
                (x1, label_y - text_h - baseline),
                (x1 + text_w, label_y),
                colour,
                thickness=cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label,
                (x1, label_y - baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.5,
                color=(0, 0, 0),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    return annotated
