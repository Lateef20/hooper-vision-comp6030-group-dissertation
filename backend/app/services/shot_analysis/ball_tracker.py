"""Kalman filter for ball position smoothing and gap-filling.

State vector: [x, y, vx, vy] — position and velocity in pixels/frame.
dt = 1 frame (velocities are in pixels/frame, not pixels/second).
Gravity is applied as a per-frame increment to vy so predicted trajectories
follow a parabolic arc during frames where YOLO misses the ball.
"""
from __future__ import annotations

import cv2
import numpy as np


class BallKalmanFilter:
    """Kalman filter for a single ball track.

    Args:
        gravity_px: pixels added to vy each frame (downward acceleration).
                    Compute from pipeline: 9.8 * (height / metres_in_frame) / fps².
        process_noise: Q diagonal — higher = trust measurements more than model.
        measure_noise: R diagonal — higher = smooth more aggressively.
        max_predict_frames: stop predicting after this many consecutive missed frames.
    """

    def __init__(
        self,
        gravity_px: float = 1.0,
        process_noise: float = 1e-2,
        measure_noise: float = 5.0,
        max_predict_frames: int = 15,
    ):
        self._kf = cv2.KalmanFilter(4, 2)

        # dt = 1 frame; x += vx, y += vy each step
        self._kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=np.float32,
        )
        # Observe x, y only
        self._kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]],
            dtype=np.float32,
        )
        self._kf.processNoiseCov  = np.eye(4, dtype=np.float32) * process_noise
        self._kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measure_noise
        self._kf.errorCovPost     = np.eye(4, dtype=np.float32)

        self._g              = float(gravity_px)
        self._max_predict    = max_predict_frames
        self._since_update   = 0
        self._initialised    = False

    # ── public API ──────────────────────────────────────────────────────────────

    def gate(self, cx: float, cy: float, threshold_px: float = 120.0) -> bool:
        """Return True if the detection is within `threshold_px` of the prediction.

        Detections that fail the gate are likely false positives or teleports and
        should be rejected — call predict_only() instead of update() for that frame.
        Always passes when the filter is uninitialised (first detection).
        """
        if not self._initialised:
            return True
        pred = self._kf.statePost
        dist = float(np.hypot(cx - float(pred[0, 0]), cy - float(pred[1, 0])))
        return dist < threshold_px

    def update(self, cx: float, cy: float) -> tuple[float, float]:
        """Feed a real YOLO detection. Returns the Kalman-corrected position."""
        if not self._initialised:
            self._kf.statePost = np.array(
                [[cx], [cy], [0.0], [0.0]], dtype=np.float32
            )
            self._initialised = True

        self._kf.predict()
        self._kf.statePost[3] += self._g   # gravity: vy += g each frame
        corrected = self._kf.correct(
            np.array([[cx], [cy]], dtype=np.float32)
        )
        self._since_update = 0
        return float(corrected[0, 0]), float(corrected[1, 0])

    def predict_only(self) -> tuple[tuple[float, float], bool]:
        """Advance the model without a measurement (ball not detected this frame).

        Returns ``(predicted_pos, is_stale)``.
        ``is_stale=True`` means too many consecutive frames without a detection;
        the caller should not add a _BallPos entry for this frame.
        """
        if not self._initialised:
            return (0.0, 0.0), True

        self._kf.predict()
        self._kf.statePost[3] += self._g   # gravity
        self._since_update += 1
        stale = self._since_update > self._max_predict
        state = self._kf.statePost
        return (float(state[0, 0]), float(state[1, 0])), stale
