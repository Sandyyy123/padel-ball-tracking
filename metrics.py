"""Performance metrics derived from a ball trajectory.

Given the tracked (frame, cx, cy) points and a pixels-per-metre calibration,
compute the coach-facing metrics: ball speed, bounce/hit events, rally
segmentation and coverage. All physical values require a homography or a
simple scale; without calibration, speed is reported in px/s and the pipeline
still produces every event-based metric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from tracker import TrackPoint


@dataclass
class Event:
    frame: int
    kind: str  # "bounce" | "hit"
    cx: float
    cy: float


@dataclass
class MatchMetrics:
    fps: float
    px_per_m: float | None
    total_frames: int = 0
    tracked_frames: int = 0
    events: list[Event] = field(default_factory=list)
    speeds_px_s: list[float] = field(default_factory=list)

    @property
    def coverage(self) -> float:
        if not self.total_frames:
            return 0.0
        return self.tracked_frames / self.total_frames

    @property
    def max_speed(self) -> float:
        return max(self.speeds_px_s, default=0.0)

    def speed_kmh(self, px_s: float) -> float | None:
        if not self.px_per_m:
            return None
        return (px_s / self.px_per_m) * 3.6

    def summary(self) -> dict:
        n_hits = sum(1 for e in self.events if e.kind == "hit")
        n_bounces = sum(1 for e in self.events if e.kind == "bounce")
        max_px = self.max_speed
        return {
            "total_frames": self.total_frames,
            "tracked_frames": self.tracked_frames,
            "coverage_pct": round(self.coverage * 100, 1),
            "hits": n_hits,
            "bounces": n_bounces,
            "avg_shots_per_rally": round(n_hits / max(1, n_bounces or 1), 2),
            "max_speed_px_s": round(max_px, 1),
            "max_speed_kmh": (
                round(self.speed_kmh(max_px), 1) if self.px_per_m else None
            ),
        }


def _velocity(a: TrackPoint, b: TrackPoint, fps: float) -> float:
    dt = (b.frame - a.frame) / fps
    if dt <= 0:
        return 0.0
    return math.hypot(b.cx - a.cx, b.cy - a.cy) / dt


def compute_metrics(
    trajectory: list[TrackPoint],
    total_frames: int,
    fps: float,
    px_per_m: float | None = None,
) -> MatchMetrics:
    m = MatchMetrics(fps=fps, px_per_m=px_per_m, total_frames=total_frames)
    m.tracked_frames = sum(1 for p in trajectory if p.measured)

    pts = [p for p in trajectory]
    for i in range(1, len(pts)):
        m.speeds_px_s.append(_velocity(pts[i - 1], pts[i], fps))

    # Event detection: a bounce is a vertical-velocity sign flip (down->up);
    # a hit is a sharp overall speed change (a struck ball reverses/accelerates).
    for i in range(2, len(pts)):
        vy_prev = pts[i - 1].cy - pts[i - 2].cy
        vy_now = pts[i].cy - pts[i - 1].cy
        if vy_prev > 1.5 and vy_now < -1.5:  # falling then rising = bounce
            m.events.append(Event(pts[i].frame, "bounce", pts[i].cx, pts[i].cy))
            continue
        if i >= 3:
            s_prev = m.speeds_px_s[i - 2] if i - 2 < len(m.speeds_px_s) else 0
            s_now = m.speeds_px_s[i - 1] if i - 1 < len(m.speeds_px_s) else 0
            if s_prev > 0 and abs(s_now - s_prev) / s_prev > 1.2:
                m.events.append(Event(pts[i].frame, "hit", pts[i].cx, pts[i].cy))

    return m
