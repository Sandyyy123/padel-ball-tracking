"""Padel ball tracking - end-to-end pipeline.

Run detection + tracking on a padel match clip, write an annotated video with
the ball trajectory and event markers, and export per-match metrics as JSON
and CSV.

Usage
-----
    python main.py --video match.mp4 --out out/ --weights ball_yolov8.pt
    python main.py --demo                 # generate a synthetic clip and run

If ``--weights`` is omitted (or ultralytics is unavailable) the classical
fallback detector is used, so the pipeline runs anywhere. ``--demo`` builds a
synthetic rally so you can see the full pipeline with zero input data.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    raise SystemExit("OpenCV is required: pip install opencv-python") from exc

from detector import BallDetector
from metrics import compute_metrics
from tracker import BallTracker


def make_demo_clip(path: str, n: int = 160, size=(720, 405)) -> None:
    """Render a synthetic padel rally: a ball bouncing across the court."""
    w, h = size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(path, fourcc, 30.0, (w, h))
    x, y = 60.0, 120.0
    vx, vy = 7.5, 2.0
    for _ in range(n):
        frame = np.full((h, w, 3), (40, 90, 40), np.uint8)  # court green
        cv2.rectangle(frame, (30, 30), (w - 30, h - 30), (200, 200, 200), 2)
        cv2.line(frame, (w // 2, 30), (w // 2, h - 30), (200, 200, 200), 1)
        x += vx
        y += vy
        vy += 0.55  # gravity
        if y > h - 45:  # bounce off floor
            y = h - 45
            vy = -vy * 0.78
        if x > w - 40 or x < 40:  # struck at the wall
            vx = -vx
        cv2.circle(frame, (int(x), int(y)), 6, (30, 230, 230), -1)  # yellow ball
        vw.write(frame)
    vw.release()


def run(video: str, out_dir: str, weights: str | None, px_per_m: float | None):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = BallDetector(weights=weights)
    tracker = BallTracker()
    print(f"[padel] detector backend: {detector.backend}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    annotated_path = os.path.join(out_dir, "annotated.mp4")
    writer = cv2.VideoWriter(annotated_path, fourcc, fps, (w, h))

    frame_idx, total = 0, 0
    trail: list[tuple[int, int]] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        total += 1
        dets = detector.detect(frame)
        tp = tracker.step(frame_idx, dets)
        if tp is not None:
            trail.append((int(tp.cx), int(tp.cy)))
            trail[:] = trail[-40:]
            colour = (0, 255, 0) if tp.measured else (0, 165, 255)
            cv2.circle(frame, (int(tp.cx), int(tp.cy)), 7, colour, 2)
        for i in range(1, len(trail)):
            cv2.line(frame, trail[i - 1], trail[i], (255, 200, 0), 1)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    m = compute_metrics(tracker.trajectory, total, fps, px_per_m)
    summary = m.summary()

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(out_dir, "trajectory.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "cx", "cy", "measured"])
        for p in tracker.trajectory:
            wr.writerow([p.frame, round(p.cx, 1), round(p.cy, 1), int(p.measured)])

    with open(os.path.join(out_dir, "events.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "kind", "cx", "cy"])
        for e in m.events:
            wr.writerow([e.frame, e.kind, round(e.cx, 1), round(e.cy, 1)])

    print(f"[padel] annotated video : {annotated_path}")
    print(f"[padel] metrics         : {json.dumps(summary)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Padel ball tracking pipeline")
    ap.add_argument("--video", help="input match clip (mp4)")
    ap.add_argument("--out", default="out", help="output directory")
    ap.add_argument("--weights", help="fine-tuned YOLO .pt (optional)")
    ap.add_argument(
        "--px-per-m", type=float, default=None, help="pixels per metre for km/h"
    )
    ap.add_argument("--demo", action="store_true", help="run on a synthetic clip")
    args = ap.parse_args()

    if args.demo or not args.video:
        os.makedirs(args.out, exist_ok=True)
        demo = os.path.join(args.out, "demo_clip.mp4")
        print("[padel] no --video given; generating synthetic demo clip")
        make_demo_clip(demo)
        run(demo, args.out, args.weights, args.px_per_m)
    else:
        run(args.video, args.out, args.weights, args.px_per_m)


if __name__ == "__main__":
    main()
