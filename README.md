> **⚠️ Proprietary — All Rights Reserved.** © 2026 Sandeep Grover. This repository is licensed to Sandeep Grover and may **not** be used, run, copied, modified, distributed, or used to train models without prior written permission. Public visibility does not grant a license. See [LICENSE](LICENSE).

---

# padel-ball-tracking

A runnable computer-vision pipeline for **padel performance analysis**: detect
and track the ball through a recorded match, then extract coach-facing metrics
(ball speed, bounce/hit events, rally coverage) with an annotated output video.

The hard problem in padel is that the ball is small, fast (100+ km/h on a
smash), motion-blurred, and constantly occluded by players, the net, and the
glass walls. A plain frame-by-frame detector loses the ball exactly during the
fast exchanges that matter. This pipeline pairs a fine-tunable YOLO detector
with a **motion-aware Kalman tracker** that coasts through the frames where
detection fails, so the track survives blur and occlusion.

## Pipeline

```
 video ─▶ BallDetector ─▶ BallTracker ─▶ compute_metrics ─▶ annotated.mp4
          (YOLO or         (Kalman +        (speed, bounces,   metrics.json
           classical        gated NN         hits, coverage)   trajectory.csv
           fallback)        + coasting)                         events.csv
```

| Module | Role |
|--------|------|
| `detector.py` | Ball detection. Uses a fine-tuned YOLOv8 model if weights + `ultralytics` are present; otherwise a classical background-subtraction + circularity fallback so it runs anywhere. |
| `tracker.py`  | Constant-velocity Kalman filter + gated nearest-neighbour association. Coasts on prediction through occlusion/blur for up to `max_coast` frames. |
| `metrics.py`  | Derives ball speed (px/s and km/h with calibration), bounce/hit events from velocity-sign flips and speed jumps, and rally coverage. |
| `main.py`     | End-to-end CLI: annotated video + JSON/CSV exports. |

## Quick start

```bash
pip install -r requirements.txt

# Run on a synthetic rally (no input data needed - see the whole pipeline):
python main.py --demo --out out

# Run on your own footage:
python main.py --video match.mp4 --out out --px-per-m 42

# With a fine-tuned ball model:
python main.py --video match.mp4 --weights ball_yolov8.pt --out out
```

Outputs in `out/`:

- `annotated.mp4` - ball marker (green = detected, orange = predicted through a
  gap) with a motion trail
- `metrics.json` - coverage %, hit/bounce counts, max speed (px/s and km/h)
- `trajectory.csv` - per-frame ball position, `measured` flag
- `events.csv` - detected bounce/hit frames

## Calibration for real-world speed

Pass `--px-per-m` (pixels per metre on the court plane) to get km/h. A padel
court service box is a fixed 5.0 m; measuring it in pixels gives the scale. A
full homography from the four service lines (planned) makes speed accurate
across the whole court, not just the near plane.

## Deployment

The detector exports to ONNX/TensorRT for **Edge AI** and can run as a batched
**AWS Lambda** job (decode → infer → write metrics to S3). Keeping the ball
model separate from any player/court model keeps small-object accuracy high
without slowing the pipeline.

## Roadmap

1. Court homography for accurate court-wide speed + placement heatmaps
2. Player detection + pose for shot attribution (who hit what)
3. Fine-tuned padel-ball weights trained on club footage
4. Rally segmentation + auto-highlights

---

Built by **Dr. Sandeep Grover** - deep-learning & Python object-detection pipelines.
