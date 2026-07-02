"""Motion-aware single-ball tracker.

A constant-velocity Kalman filter keeps a prediction of the ball position so
the track survives the frames where detection fails (motion blur, occlusion
behind a player or the net). Detections are associated to the prediction by
gated nearest-neighbour; when no detection is available the predicted state is
coasted forward for a bounded number of frames before the track is dropped.

This is the core idea behind ByteTrack/SORT-style trackers, implemented
directly so the repo runs with no heavy tracking dependency.
"""
from __future__ import annotations

import numpy as np

from detector import Detection


class KalmanBall:
    """Constant-velocity Kalman filter for a 2D point (cx, cy)."""

    def __init__(self, cx: float, cy: float):
        # State: [cx, cy, vx, vy]
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=float)
        self.P = np.eye(4) * 100.0
        self.F = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
        )
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
        self.Q = np.eye(4) * 0.01
        self.R = np.eye(2) * 4.0

    def predict(self) -> tuple[float, float]:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, cx: float, cy: float) -> None:
        z = np.array([cx, cy], dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P


class TrackPoint:
    __slots__ = ("frame", "cx", "cy", "measured")

    def __init__(self, frame: int, cx: float, cy: float, measured: bool):
        self.frame, self.cx, self.cy, self.measured = frame, cx, cy, measured


class BallTracker:
    """Track a single ball across frames.

    Parameters
    ----------
    max_gate:
        Max pixel distance for a detection to update the current track.
    max_coast:
        Frames the track may coast on prediction alone before being reset.
    """

    def __init__(self, max_gate: float = 80.0, max_coast: int = 12):
        self.max_gate = max_gate
        self.max_coast = max_coast
        self.kf: KalmanBall | None = None
        self.coast = 0
        self.trajectory: list[TrackPoint] = []

    def _start(self, frame_idx: int, det: Detection) -> None:
        cx, cy = det.cxcy
        self.kf = KalmanBall(cx, cy)
        self.coast = 0
        self.trajectory.append(TrackPoint(frame_idx, cx, cy, True))

    def step(self, frame_idx: int, dets: list[Detection]) -> TrackPoint | None:
        # No active track: start one on the strongest detection.
        if self.kf is None:
            if dets:
                self._start(frame_idx, max(dets, key=lambda d: d.score))
                return self.trajectory[-1]
            return None

        pcx, pcy = self.kf.predict()

        # Gate detections to the prediction.
        best, best_d = None, self.max_gate
        for d in dets:
            cx, cy = d.cxcy
            dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
            if dist < best_d:
                best, best_d = d, dist

        if best is not None:
            cx, cy = best.cxcy
            self.kf.update(cx, cy)
            self.coast = 0
            tp = TrackPoint(frame_idx, float(self.kf.x[0]), float(self.kf.x[1]), True)
        else:
            # Coast on prediction through the occlusion/blur gap.
            self.coast += 1
            if self.coast > self.max_coast:
                self.kf = None
                return None
            tp = TrackPoint(frame_idx, pcx, pcy, False)

        self.trajectory.append(tp)
        return tp
