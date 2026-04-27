from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model path — resolved relative to this file so it works regardless of cwd.
# __file__ = backend/app/services/inference.py
# parents[2]  = backend/
# ---------------------------------------------------------------------------
MODEL_PATH: Path = Path(__file__).resolve().parents[2] / "models" / "player_and_ball_detector_v2.pt"

# Module-level singleton — populated by load_model() at startup.
_model: YOLO | None = None

# One colour per class index (BGR).  Cycles automatically for large class sets.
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


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class Detection(TypedDict):
    bbox: list[float]        # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str


# ---------------------------------------------------------------------------
# Model lifecycle
# ---------------------------------------------------------------------------

def load_model() -> None:
    """Load the YOLOv8 weights into the module-level singleton.

    Raises:
        FileNotFoundError: if ``models/best.pt`` does not exist.
    """
    global _model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLOv8 weights not found at expected path: {MODEL_PATH}"
        )

    logger.info("Loading YOLOv8 model from %s …", MODEL_PATH)
    _model = YOLO(str(MODEL_PATH))
    logger.info("Model loaded successfully from %s", MODEL_PATH)


def get_model() -> YOLO:
    """Return the loaded model singleton.

    Raises:
        RuntimeError: if :func:`load_model` has not been called yet.
    """
    if _model is None:
        raise RuntimeError(
            "YOLOv8 model has not been loaded. "
            "Ensure load_model() is called during application startup."
        )
    return _model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(frame: np.ndarray) -> list[Detection]:
    """Run YOLOv8 detection on a single OpenCV frame.

    Args:
        frame: BGR numpy array as returned by ``cv2.VideoCapture.read()``.

    Returns:
        List of :class:`Detection` dicts, one per detected object.
    """
    model = get_model()
    results = model(frame, verbose=False)

    detections: list[Detection] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        names: dict[int, str] = result.names  # {class_id: class_name}
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf: float = float(box.conf[0])
            cls_id: int = int(box.cls[0])
            detections.append(
                Detection(
                    bbox=[x1, y1, x2, y2],
                    confidence=round(conf, 4),
                    class_id=cls_id,
                    class_name=names.get(cls_id, str(cls_id)),
                )
            )

    return detections


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------

def draw_annotations(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels onto *frame*.

    Each class gets a consistent colour chosen from the internal palette.
    The label format is ``"<class_name> <confidence>"`` e.g. ``"player 0.94"``.

    Args:
        frame:      BGR numpy array (will not be modified in-place — a copy is made).
        detections: List produced by :func:`run_inference`.

    Returns:
        Annotated BGR numpy array.
    """
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        cls_id = det["class_id"]
        colour = _PALETTE[cls_id % len(_PALETTE)]
        label = f"{det['class_name']} {det['confidence']:.2f}"

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thickness=2)

        # Label background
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
