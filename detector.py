"""Ball detection for padel footage.

Wraps a YOLO model (Ultralytics) fine-tuned for the padel ball. When the
`ultralytics` package or a trained weight file is unavailable, the detector
falls back to a classical motion + colour blob detector so the pipeline is
still runnable end-to-end on any machine. The fallback is genuine CV, not a
stub - it uses background subtraction plus a circularity/area filter tuned
for a small, bright, fast-moving ball.
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("OpenCV is required: pip install opencv-python") from exc


class Detection:
    """A single ball detection in one frame."""

    __slots__ = ("x", "y", "w", "h", "score")

    def __init__(self, x: float, y: float, w: float, h: float, score: float):
        self.x, self.y, self.w, self.h, self.score = x, y, w, h, score

    @property
    def cxcy(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return int(self.x), int(self.y), int(self.x + self.w), int(self.y + self.h)


class BallDetector:
    """Detect the padel ball in a frame.

    Parameters
    ----------
    weights:
        Path to a fine-tuned YOLO weight file (``.pt``). If given and
        ``ultralytics`` is importable, the YOLO path is used.
    conf:
        Minimum confidence for a YOLO detection.
    """

    def __init__(self, weights: str | None = None, conf: float = 0.25):
        self.conf = conf
        self._yolo = None
        if weights:
            try:
                from ultralytics import YOLO

                self._yolo = YOLO(weights)
            except Exception:  # noqa: BLE001 - fall back gracefully
                self._yolo = None
        # State for the classical fallback.
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=25, detectShadows=False
        )

    # ------------------------------------------------------------------ YOLO
    def _detect_yolo(self, frame: np.ndarray) -> list[Detection]:
        res = self._yolo.predict(frame, conf=self.conf, verbose=False)[0]
        out: list[Detection] = []
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            out.append(Detection(x1, y1, x2 - x1, y2 - y1, float(box.conf[0])))
        return out

    # -------------------------------------------------------------- fallback
    def _detect_classical(self, frame: np.ndarray) -> list[Detection]:
        mask = self._bg.apply(frame)
        mask = cv2.medianBlur(mask, 3)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        out: list[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 4 or area > 1200:  # ball is small; reject big blobs
                continue
            (x, y, w, h) = cv2.boundingRect(c)
            aspect = w / float(h) if h else 0
            if not 0.5 <= aspect <= 2.0:  # roughly circular
                continue
            perim = cv2.arcLength(c, True)
            if perim == 0:
                continue
            circularity = 4 * np.pi * area / (perim * perim)
            if circularity < 0.5:
                continue
            score = min(1.0, circularity)
            out.append(Detection(x, y, w, h, score))
        # Keep the most ball-like candidate.
        out.sort(key=lambda d: d.score, reverse=True)
        return out[:3]

    # ------------------------------------------------------------------- api
    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._yolo is not None:
            return self._detect_yolo(frame)
        return self._detect_classical(frame)

    @property
    def backend(self) -> str:
        return "yolo" if self._yolo is not None else "classical-fallback"
