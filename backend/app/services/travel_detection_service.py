from __future__ import annotations

import logging
import threading

import cv2
import numpy as np
import tensorflow as tf
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

_ACTION_CLASSES = {0: "dribble", 1: "ball in hand"}

# ── Lazy model loading ────────────────────────────────────────────────────────
# Models are loaded once on first TravelDetector instantiation, not at server
# startup, so the heavy weights don't consume VRAM on jobs that don't use them.

_models_lock = threading.Lock()
_models_loaded = False
_posemodel: YOLO | None = None
_action_model = None
_action_model_mean: np.ndarray | None = None
_action_model_std: np.ndarray | None = None


def _ensure_models() -> None:
    global _models_loaded, _posemodel, _action_model, _action_model_mean, _action_model_std
    with _models_lock:
        if _models_loaded:
            return
        logger.info("Travel detection — loading pose model …")
        _posemodel = YOLO("app/services/Travel-Detection-Resources/Pose-Model/yolo26n-pose.pt")
        logger.info("Travel detection — loading action classifier …")
        _action_model = tf.keras.models.load_model(
            "app/services/Travel-Detection-Resources/best_neural_net_no_walk.keras"
        )
        _action_model_mean = np.load("app/services/Travel-Detection-Resources/mean-no-walk.npy")
        _action_model_std = np.load("app/services/Travel-Detection-Resources/std-no-walk.npy")
        _models_loaded = True
        logger.info("Travel detection — all shared models loaded")


# ── Helpers ───────────────────────────────────────────────────────────────────

def ball_in_bounds(box_coordinates: tuple, ball_position: torch.Tensor) -> bool:
    """Return True if the ball is within or close enough to the player's bbox."""
    x1, y1, x2, y2 = box_coordinates
    ball_x = ball_position[0].item()
    ball_y = ball_position[1].item()
    if x1 <= ball_x <= x2 and y1 <= ball_y <= y2:
        return True
    y_threshold = (y2 - y1) / 5
    x_threshold = x2 - x1
    return (x1 - x_threshold <= ball_x <= x2 + x_threshold
            and ball_y >= y1 - y_threshold)


# ── TravelDetector ────────────────────────────────────────────────────────────

class TravelDetector:
    """
    Stateful per-video travel (double-dribble) detector.

    Instantiate once before the frame loop; call process_frame() for each frame.
    The Hydra tracking model is instantiated per-detector so that concurrent
    jobs do not corrupt each other's tracker state (persist=True is per-model).
    The pose and action models are shared (loaded once, stateless at inference).
    """

    def __init__(self, width: int, height: int) -> None:
        _ensure_models()
        self._width = width
        self._height = height
        logger.info("TravelDetector — loading Hydra tracking model …")
        self._tracker = YOLO(
            "app/services/Travel-Detection-Resources/Hydra-Model/best_repacked.pt"
        )
        logger.info("TravelDetector — ready (%dx%d)", width, height)
        # Per-video state
        self._possession_id_last_frame: int | None = None
        self._keypoints: list[float] = []   # 16 frames × 17 joints × 2 coords = 544 values
        self._actions: list[str] = []
        self._travel_persistence: int = 0
        self._frames_processed: int = 0
        self._possession_frames: int = 0

    def process_frame(
        self,
        raw_frame: np.ndarray,
        annotated_frame: np.ndarray,
    ) -> np.ndarray:
        """
        Run Hydra tracking on raw_frame, then draw travel overlays on
        annotated_frame (which already has YOLO detections drawn on it).

        Always returns annotated_frame — even when Hydra finds nothing —
        so the caller never drops frames.
        """
        travel_label_drawn = False
        self._frames_processed += 1

        results = self._tracker.track(raw_frame, save=False, persist=True, conf=0.7)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            self._travel_persistence = max(self._travel_persistence - 1, 0)
            if self._travel_persistence > 0:
                cv2.putText(
                    annotated_frame, "DOUBLE DRIBBLE!",
                    (self._width // 2, self._height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2,
                )
            return annotated_frame

        prediction = results[0]
        class_dict = prediction.names

        # ── Find ball with highest confidence ─────────────────────────────────
        main_ball_position: torch.Tensor | None = None
        main_ball_confidence: float | None = None
        for box in prediction.boxes:
            if class_dict[int(box.cls)] == "ball":
                conf = float(box.conf)
                if main_ball_position is None or conf > main_ball_confidence:
                    main_ball_position = box.xywh[0, :2]
                    main_ball_confidence = conf

        # ── Find player closest to ball that contains it ───────────────────────
        player_in_possession_id: int | None = None
        possession_bbox: tuple | None = None
        min_dist: torch.Tensor | None = None

        if main_ball_position is not None:
            for box in prediction.boxes:
                if class_dict[int(box.cls)] != "human" or box.id is None:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if not ball_in_bounds((x1, y1, x2, y2), main_ball_position):
                    continue
                dist = torch.dist(box.xywh[0, :2], main_ball_position)
                if min_dist is None or dist < min_dist:
                    player_in_possession_id = int(box.id)
                    possession_bbox = (x1, y1, x2, y2)
                    min_dist = dist

        # ── Possession overlay + pose + action classification ──────────────────
        if player_in_possession_id is not None and possession_bbox is not None:
            self._possession_frames += 1
            if player_in_possession_id != self._possession_id_last_frame:
                logger.debug(
                    "TravelDetector — possession changed to track %d (frame %d)",
                    player_in_possession_id, self._frames_processed,
                )
            x1, y1, x2, y2 = possession_bbox
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + 130, y1), (0, 0, 255), -1)
            cv2.putText(
                annotated_frame, "in possession", (x1 + 2, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
            )

            pose_results = _posemodel(annotated_frame)
            if pose_results:
                for person in pose_results[0].keypoints.data:
                    # Only use the person whose keypoints all fall inside the
                    # possession player's bounding box.
                    if not all(
                        x1 <= float(kp[0]) <= x2 and y1 <= float(kp[1]) <= y2
                        for kp in person
                    ):
                        continue

                    for kp in person:
                        kx, ky, _ = kp
                        cv2.circle(
                            annotated_frame,
                            (int(kx.item()), int(ky.item())),
                            5, (0, 255, 0), -1,
                        )
                        nx = kx.item() / self._width
                        ny = ky.item() / self._height
                        if player_in_possession_id == self._possession_id_last_frame:
                            self._keypoints.extend([nx, ny])
                        else:
                            # New player in possession — reset all state
                            logger.debug(
                                "TravelDetector — possession buffer reset (track %s → %s, frame %d)",
                                self._possession_id_last_frame, player_in_possession_id,
                                self._frames_processed,
                            )
                            self._keypoints = [nx, ny]
                            self._actions = []
                            self._possession_id_last_frame = player_in_possession_id
                    break  # only process the first matching person

            # Clamp buffer to prevent unbounded growth
            if len(self._keypoints) > 544:
                self._keypoints = self._keypoints[-544:]

            if len(self._keypoints) == 544:
                kp_array = np.array(self._keypoints).reshape(1, 16, 34)
                kp_array = (kp_array - _action_model_mean) / (_action_model_std + 1e-8)
                prediction_result = _action_model.predict(kp_array, verbose=False)
                confidence = float(np.max(prediction_result))
                action_class = _ACTION_CLASSES[int(np.argmax(prediction_result))]
                self._actions.append(action_class)
                self._keypoints = []
                logger.info(
                    "TravelDetector — action classified: '%s' (conf=%.2f, track=%d, frame=%d, history=%s)",
                    action_class, confidence, player_in_possession_id,
                    self._frames_processed, self._actions[-5:],
                )

                cv2.putText(
                    annotated_frame, action_class,
                    (self._width // 2, self._height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2,
                )
                if self._actions[-3:] == ["dribble", "ball in hand", "dribble"]:
                    logger.warning(
                        "TravelDetector — DOUBLE DRIBBLE detected! track=%d frame=%d action_history=%s",
                        player_in_possession_id, self._frames_processed, self._actions,
                    )
                    cv2.putText(
                        annotated_frame, "DOUBLE DRIBBLE!",
                        (self._width // 2, self._height - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2,
                    )
                    self._travel_persistence = 30
                    travel_label_drawn = True

            elif self._actions and player_in_possession_id == self._possession_id_last_frame:
                cv2.putText(
                    annotated_frame, self._actions[-1],
                    (self._width // 2, self._height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2,
                )

        # ── Persist banner for 30 frames after detection ───────────────────────
        if self._travel_persistence > 0 and not travel_label_drawn:
            cv2.putText(
                annotated_frame, "DOUBLE DRIBBLE!",
                (self._width // 2, self._height - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 0, 20), 2,
            )

        self._travel_persistence = max(self._travel_persistence - 1, 0)
        return annotated_frame

    def log_summary(self) -> None:
        """Log a one-line summary of what the detector observed across the whole video."""
        double_dribbles = sum(
            1 for i in range(2, len(self._actions))
            if self._actions[i-2:i+1] == ["dribble", "ball in hand", "dribble"]
        )
        logger.info(
            "TravelDetector — summary: %d frames processed, %d with possession, "
            "%d action windows classified, %d double dribble(s) detected",
            self._frames_processed, self._possession_frames,
            len(self._actions), double_dribbles,
        )
