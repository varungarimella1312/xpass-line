# xpass-line

Broadcast-football video analysis for tracking possession, evaluating pass options, and producing analyst-ready video and reports.

`xpass-line` combines computer vision with a spatial pass-scoring baseline. It detects and tracks players and the ball, maps the action onto a calibrated pitch, estimates pass-completion probability, adds Expected Threat (xT) progression value, and exports an annotated video with a frame-level score log and post-run summary.

## What it does

- **Tracks players and the ball:** YOLOv8 detections are associated over time with ByteTrack.
- **Filters likely non-players:** Jersey-color clustering and locked team palettes help exclude referees and assistant referees in neutral kits. Green-turf checks and persistent touchline-track filtering suppress many crowd, advertising, and linesman false positives.
- **Maps broadcast pixels to the pitch:** A calibrated homography projects positions onto a standard `105m x 68m` pitch. Optional frame-indexed calibration keyframes and exponential smoothing support camera movement.
- **Scores candidate passes:** A `LogisticRegression` model estimates completion probability from pass distance, forward/lateral displacement, and nearby-defender pressure. A `16 x 12` Expected Threat grid values changes in attacking threat.
- **Adapts scores to tactical intent:** `attacking`, `balanced`, and `control` modes change the weighting of progression threat and retention probability.
- **Renders analyst overlays:** Tactical frames show team-colored player markers, a highlighted carrier, candidate passing lanes, score/completion badges, and a compact HUD. Non-tactical frames are left clean.
- **Creates post-run deliverables:** Each run writes an annotated MP4, a pass-score CSV, and a dark summary PNG with the score/xT timeline, clip metrics, and selected pass windows. Optional top-scoring clips can also be exported.

The current completion model is a baseline trained at runtime on generated synthetic pass examples. Its scores are useful for comparing options within this prototype, but should not be interpreted as a model calibrated on a particular competition or real historical pass outcomes.

## Pipeline

```text
                         pitch calibration JSON
                                  |
                                  v
Broadcast video --> Decode / sample frames --> YOLOv8 + ByteTrack
                                                |
                                                v
                                   Player, ball, and track IDs
                                                |
                     Tactical-shot, team, official, and turf filters
                                                |
                                                v
                            Smoothed pitch homography projection
                                                |
                                                v
                         Possession state and candidate pass features
                                                |
                            +-------------------+-------------------+
                            |                                       |
                            v                                       v
                 LogisticRegression p_complete              16 x 12 xT grid
                            |                                       |
                            +-------------------+-------------------+
                                                |
                                  Tactical-mode pass scores
                                                |
                                                v
                                    Analyst video overlay
                           +--------------------+--------------------+
                           |                    |                    |
                           v                    v                    v
                    Annotated MP4       pass_scores CSV       Summary PNG
```

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/varungarimella1312/xpass-line.git
cd xpass-line
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The project dependencies include OpenCV, scikit-learn, Matplotlib, and Ultralytics. On the first run, Ultralytics may download the default `yolov8n.pt` weights if they are not already available. Choose an inference device supported by the installed PyTorch environment: `cpu`, `mps`, or `cuda`.

## Quickstart

Create a calibration JSON with at least four matching pitch and image points. Coordinates must correspond in the same order. Pitch coordinates use meters, with the attacking direction normalized toward increasing `x` and the opponent's goal at `x = 105`.

```json
{
  "pitch_points": [[0, 0], [105, 0], [105, 68], [0, 68]],
  "image_points": [[320, 180], [1600, 180], [1800, 900], [120, 900]]
}
```

The sample pixel points above are placeholders; replace them with points that match your video frame. Optional `keyframes` can provide updated correspondences at selected source-video frame indices.

Run the video pipeline:

```bash
python -m xpass_line.pipelines.run_video_overlay \
  --input-video data/raw/build_up.mp4 \
  --output-video data/processed/build_up_overlay.mp4 \
  --calibration calibration.json \
  --mode balanced \
  --start-sec 0 \
  --duration-sec 30 \
  --stride 1 \
  --device cpu \
  --top-k 4
```

Available modes are `attacking`, `balanced`, and `control`. The `--stride` option runs detection and scoring on every Nth frame while still writing every video frame. Use `--device mps` or `--device cuda` where supported. Add `--export-top-clips` to export short clips around the highest-scoring pass moments. `--fallback-carrier` is available for testing the overlay and logging path when carrier detection is unavailable.

The run creates:

- `build_up_overlay.mp4` — annotated video; non-tactical shots remain unobstructed.
- `build_up_overlay_pass_scores.csv` — per-frame, per-candidate possession scores.
- `build_up_overlay_summary.png` — timeline, aggregate metrics, and top pass windows.
- Optionally, a `build_up_overlay_top_clips/` directory when top-clip export is enabled.

For the CLI options and defaults:

```bash
python -m xpass_line.pipelines.run_video_overlay --help
```

The baseline experiments can also be run independently:

```bash
python experiments/step3_baseline.py
python experiments/step4_xt_check.py
python experiments/step5_plot_check.py
```

## Sample clip results

Illustrative summaries from two build-up sequences:

| Sequence | Tactical frames | Possessions | Average pass score | Peak pass score | Peak xT gain |
|---|---:|---:|---:|---:|---:|
| Build-Up Sequence A | 245 | 11 | 28.3 | 57.0 | +0.0839 |
| Build-Up Sequence B | 239 | 11 | 13.7 | 49.6 | +0.0523 |

These are clip-level sample results, not held-out model accuracy or guarantees of pass completion. The bundled report below is the latest generated summary chart copied from `data/processed/`.

Tactical-frame counts include only frames eligible for tactical analysis. The generated report's “frames analyzed” metric counts sampled source frames, so it can be higher than the tactical-frame count.

![Post-Run Tactical Summary](assets/demo_summary.png)

## Repository layout

```text
xpass-line/
├── .gitignore
├── AGENTS.md
├── README.md
├── STATE.md
├── pyproject.toml
├── assets/
│   └── demo_summary.png
├── experiments/
│   ├── outputs/
│   │   ├── step5_attacking.png
│   │   └── step5_control.png
│   ├── step3_baseline.py
│   ├── step4_xt_check.py
│   └── step5_plot_check.py
└── src/
    └── xpass_line/
        ├── __init__.py
        ├── features/
        │   ├── __init__.py
        │   └── pass_features.py
        ├── models/
        │   ├── __init__.py
        │   └── pass_scorer.py
        ├── pipelines/
        │   ├── __init__.py
        │   └── run_video_overlay.py
        ├── pitch/
        │   ├── __init__.py
        │   └── expected_threat.py
        ├── vision/
        │   ├── __init__.py
        │   ├── detector_tracker.py
        │   └── homography.py
        └── viz/
            ├── __init__.py
            ├── clip_summary.py
            ├── pitch_2d.py
            └── video_overlay.py
```
