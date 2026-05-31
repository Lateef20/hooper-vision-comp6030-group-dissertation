from __future__ import annotations

import logging
import math
import threading
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)

_ACTION_CLASSES = {0: "dribble", 1: "ball in hand"}

# Frames a new track ID must hold possession consecutively before we commit
# to it and reset the keypoint buffer. Absorbs brief Hydra tracker flickers.
_KP_STABILITY_FRAMES = 5

# ── Lazy model loading ────────────────────────────────────────────────────────
# Models are loaded once on first TravelDetector instantiation, not at server
# startup, so the heavy weights don't consume VRAM on jobs that don't use them.

_models_lock = threading.Lock()
_models_loaded = False
_posemodel: YOLO | None = None
_action_model = None
_action_model_mean: np.ndarray | None = None
_action_model_std: np.ndarray | None = None
_v2_model: YOLO | None = None
_v2_ball_cls: int = 0


def _ensure_models() -> None:
    global _models_loaded, _posemodel, _action_model, _action_model_mean, _action_model_std, _v2_model, _v2_ball_cls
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
        logger.info("Travel detection — loading v2 ball detector …")
        _v2_path = Path(__file__).resolve().parent.parent.parent / "models" / "player_and_ball_detector_v2.pt"
        _v2_model = YOLO(str(_v2_path))
        _v2_ball_cls = next(
            (k for k, v in _v2_model.names.items() if "ball" in v.lower()), 0
        )
        logger.info(
            "Travel detection — v2 ball class: %d (%s)",
            _v2_ball_cls, _v2_model.names.get(_v2_ball_cls),
        )
        _models_loaded = True
        logger.info("Travel detection — all shared models loaded")


# ── Helpers ───────────────────────────────────────────────────────────────────

def ball_in_bounds(box_coordinates: tuple, ball_xy: tuple[float, float]) -> bool:
    """Return True if the ball centre is within or close enough to the player's bbox."""
    x1, y1, x2, y2 = box_coordinates
    ball_x, ball_y = ball_xy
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

    def __init__(self, width: int, height: int, draw_possession_box: bool = True) -> None:
        _ensure_models()
        self._width = width
        self._height = height
        self._draw_possession_box = draw_possession_box
        logger.info("TravelDetector — loading Hydra tracking model …")
        self._tracker = YOLO(
            "app/services/Travel-Detection-Resources/Hydra-Model/best_repacked.pt"
        )
        logger.info("TravelDetector — Hydra class names: %s", self._tracker.names)
        logger.info("TravelDetector — ready (%dx%d)", width, height)
        # Per-video state
        self._possession_id_last_frame: int | None = None  # for debug logging only
        self._kp_track_id: int | None = None      # committed track for keypoint accumulation
        self._kp_candidate_id: int | None = None  # candidate track waiting for confirmation
        self._kp_candidate_frames: int = 0        # consecutive frames the candidate has held
        self._keypoints: list[float] = []   # 16 frames × 17 joints × 2 coords = 544 values
        self._actions: list[str] = []
        self._travel_persistence: int = 0
        self._frames_processed: int = 0
        self._possession_frames: int = 0
        self._last_action_frame: int = 0       # frame of most recent action window
        self._total_windows_classified: int = 0
        # Diagnostic counters
        self._frames_no_detections: int = 0
        self._frames_no_ball: int = 0
        self._frames_no_possession: int = 0
        self._frames_pose_no_match: int = 0
        self._keypoint_match_attempts: int = 0
        self._keypoint_match_successes: int = 0
        self._double_dribble_frames: list[int] = []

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
            self._frames_no_detections += 1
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

        # ── Find ball with v2 detector (much more reliable than Hydra ball class) ──
        main_ball_xy: tuple[float, float] | None = None
        main_ball_confidence: float | None = None
        v2_results = _v2_model.predict(raw_frame, conf=0.05, classes=[_v2_ball_cls], verbose=False)
        if v2_results and v2_results[0].boxes is not None:
            for box in v2_results[0].boxes:
                conf = float(box.conf)
                if main_ball_xy is None or conf > main_ball_confidence:
                    main_ball_xy = (float(box.xywh[0, 0]), float(box.xywh[0, 1]))
                    main_ball_confidence = conf

        if main_ball_xy is None:
            self._frames_no_ball += 1

        # ── Find player closest to ball that contains it ───────────────────────
        player_in_possession_id: int | None = None
        possession_bbox: tuple | None = None
        min_dist: float | None = None

        if main_ball_xy is not None:
            for box in prediction.boxes:
                if class_dict[int(box.cls)] != "human" or box.id is None:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if not ball_in_bounds((x1, y1, x2, y2), main_ball_xy):
                    continue
                hx = float(box.xywh[0, 0])
                hy = float(box.xywh[0, 1])
                dist = math.sqrt((hx - main_ball_xy[0]) ** 2 + (hy - main_ball_xy[1]) ** 2)
                if min_dist is None or dist < min_dist:
                    player_in_possession_id = int(box.id)
                    possession_bbox = (x1, y1, x2, y2)
                    min_dist = dist

        if main_ball_xy is not None and player_in_possession_id is None:
            self._frames_no_possession += 1

        # ── Possession overlay + pose + action classification ──────────────────
        if player_in_possession_id is not None and possession_bbox is not None:
            self._possession_frames += 1
            if player_in_possession_id != self._possession_id_last_frame:
                logger.debug(
                    "TravelDetector — possession changed to track %d (frame %d)",
                    player_in_possession_id, self._frames_processed,
                )
            x1, y1, x2, y2 = possession_bbox
            if self._draw_possession_box:
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.rectangle(annotated_frame, (x1, y1 - 20), (x1 + 130, y1), (0, 0, 255), -1)
                cv2.putText(
                    annotated_frame, "in possession", (x1 + 2, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2,
                )

            self._keypoint_match_attempts += 1
            pose_results = _posemodel(raw_frame)
            _matched_person = False
            if pose_results:
                n_persons = len(pose_results[0].keypoints.data)
                for person in pose_results[0].keypoints.data:
                    # Only use the person whose skeleton is mostly inside the
                    # possession player's bounding box (≥ 10 of 17 keypoints).
                    kps_inside = sum(
                        1 for kp in person
                        if x1 <= float(kp[0]) <= x2 and y1 <= float(kp[1]) <= y2
                    )
                    if kps_inside < 10:
                        continue

                    _matched_person = True
                    self._keypoint_match_successes += 1

                    # Collect normalised keypoint coords for this person
                    kp_coords: list[float] = []
                    for kp in person:
                        kx, ky, _ = kp
                        cv2.circle(
                            annotated_frame,
                            (int(kx.item()), int(ky.item())),
                            5, (0, 255, 0), -1,
                        )
                        kp_coords.extend([kx.item() / self._width, ky.item() / self._height])

                    # Stability check: only commit to a new track ID after
                    # _KP_STABILITY_FRAMES consecutive frames, absorbing brief flickers.
                    if self._kp_track_id is None or player_in_possession_id == self._kp_track_id:
                        # Stable (or first) possession — accumulate
                        self._kp_track_id = player_in_possession_id
                        self._kp_candidate_id = None
                        self._kp_candidate_frames = 0
                        self._keypoints.extend(kp_coords)
                    elif player_in_possession_id == self._kp_candidate_id:
                        # Same candidate as last frame
                        self._kp_candidate_frames += 1
                        if self._kp_candidate_frames >= _KP_STABILITY_FRAMES:
                            # Carry action history if we're still in the same play
                            # (< 60 frames since last classification ≈ 2 s at 30 fps)
                            frames_since_last = self._frames_processed - self._last_action_frame
                            carried = frames_since_last < 60 and bool(self._actions)
                            old_track = self._kp_track_id
                            self._kp_track_id = player_in_possession_id
                            self._kp_candidate_id = None
                            self._kp_candidate_frames = 0
                            self._keypoints = list(kp_coords)
                            if not carried:
                                self._actions = []
                            logger.debug(
                                "TravelDetector — kp track committed: %s → %d (frame %d, history %s)",
                                old_track, player_in_possession_id, self._frames_processed,
                                "carried" if carried else "reset",
                            )
                        # else: candidate not confirmed yet — don't accumulate
                    else:
                        # New candidate — start counting, don't accumulate yet
                        self._kp_candidate_id = player_in_possession_id
                        self._kp_candidate_frames = 1

                    break  # only process the first matching person
            if not _matched_person:
                self._frames_pose_no_match += 1
                logger.debug(
                    "TravelDetector frame %d — pose found %d person(s) but none matched "
                    "possession bbox (track=%s, bbox=[%d,%d,%d,%d])",
                    self._frames_processed,
                    len(pose_results[0].keypoints.data) if pose_results else 0,
                    player_in_possession_id, x1, y1, x2, y2,
                )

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
                self._total_windows_classified += 1
                self._last_action_frame = self._frames_processed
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
                    self._double_dribble_frames.append(self._frames_processed)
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

            elif self._actions and player_in_possession_id == self._kp_track_id:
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
        """Log a diagnostic summary of what the detector observed across the whole video."""
        double_dribbles = sum(
            1 for i in range(2, len(self._actions))
            if self._actions[i-2:i+1] == ["dribble", "ball in hand", "dribble"]
        )
        kp_pct = (
            100 * self._keypoint_match_successes / self._keypoint_match_attempts
            if self._keypoint_match_attempts else 0.0
        )
        logger.info(
            "TravelDetector — summary: %d frames processed, %d with possession, "
            "%d action windows classified, %d double dribble(s) detected",
            self._frames_processed, self._possession_frames,
            self._total_windows_classified, double_dribbles,
        )
        logger.info(
            "TravelDetector — frame breakdown: %d no Hydra detections, "
            "%d Hydra fired but no ball, %d ball found but no possession player",
            self._frames_no_detections, self._frames_no_ball, self._frames_no_possession,
        )
        logger.info(
            "TravelDetector — keypoint matching: %d/%d attempts succeeded (%.0f%%) — "
            "%d frames pose ran but no person matched bbox",
            self._keypoint_match_successes, self._keypoint_match_attempts, kp_pct,
            self._frames_pose_no_match,
        )
        logger.info(
            "TravelDetector — full action sequence (%d windows): %s",
            len(self._actions), self._actions,
        )
        if self._double_dribble_frames:
            logger.info("TravelDetector — DD fired at frames: %s", self._double_dribble_frames)
        else:
            logger.info("TravelDetector — no double dribble detected")
