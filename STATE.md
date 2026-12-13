# STATE.md

## Current Milestone
**Milestone 1 — Baseline Forward-Pass Completion Pipeline** (`0.1.0`)

- Repository scaffolding (`pyproject.toml`, `src/xpass_line/`, `experiments/`).
- Core pass feature extraction (`dx`, `dy`, `pass_dist`, `defenders_within_6m`).
- Synthetic pass dataset generator and `LogisticRegression` completion probability baseline.
- End-to-end verification script (`experiments/step3_baseline.py`).

## Roadmap

### Step 1: Project Foundation (Done)
- Set up `src/xpass_line` package structure, `AGENTS.md`, `STATE.md`, and `README.md`.

### Step 2: Spatial Pass Features (Done)
- Implement `compute_pass_features` for a ball carrier, 10 candidate teammates, and 11 defenders on a 105m x 68m pitch.

### Step 3: Baseline Completion Model & Verification (Done)
- Generate synthetic pass events with realistic distance, forward-angle, and defender-pressure completion dynamics.
- Train and evaluate `LogisticRegression` with accuracy and Brier score.
- Verify end-to-end inference on a realistic attacking frame (`A1` at `(74.2, 58.8)`).

### Step 4: 16x12 Expected Threat (xT) Grid (Done)
- Implemented a smooth `16x12` Expected Threat surface over the `105.0m x 68.0m` pitch in `src/xpass_line/pitch/expected_threat.py`.
- Added `(col, row)` coordinate mapping, `xt(x, y)` lookup, `compute_delta_xt`, and `attach_xt_features` (`zone_xt_start`, `zone_xt_end`, `delta_xt`).
- Verified forward pass threat ranking with `experiments/step4_xt_check.py`.

### Step 5: Tactical Mode Scoring & 2D Pitch Visualization (Done)
- Updated `src/xpass_line/models/pass_scorer.py` with `score_candidate_passes` supporting `"attacking"`, `"balanced"`, and `"control"` modes to combine `p_complete` and `p_complete * max(0, delta_xt)` into a `0-100` `pass_score`.
- Created `src/xpass_line/viz/pitch_2d.py` using `matplotlib` to render a `105m x 68m` pitch with penalty boxes, center circle, defenders, teammates, highlighted ball carrier, colored pass arrows, and score labels.
- Verified `"attacking"` vs `"control"` score shifts and PNG generation via `experiments/step5_plot_check.py`.

### Step 6: Video Overlay Pipeline (Done)
- Created `src/xpass_line/vision/homography.py` for pitch-to-pixel homography estimation, keypoint loading, and coordinate projection.
- Created `src/xpass_line/viz/video_overlay.py` using OpenCV to draw pass arrows, target markers, and `0-100` score badges on video frames.
- Created `src/xpass_line/pipelines/run_video_overlay.py` with a modular `PossessionProvider` interface and CLI entrypoint (`--input-video`, `--output-video`, `--calibration`, `--mode`, `--top-k`).

### Step 7: Passing-Lane & Detector Integration (In Progress)
- Added YOLOv8 + ByteTrack player and ball detection, team clustering, carrier association, and tactical-frame filtering in `src/xpass_line/vision/detector_tracker.py`.
- Integrate detector outputs into `PossessionProvider`.
- Add passing-lane corridor defender counts between carrier and receiver.
