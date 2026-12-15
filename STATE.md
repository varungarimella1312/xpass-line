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
- Added exponential homography smoothing with tactical-frame resets and frame-indexed JSON keyframe calibration fallback.
- Created `src/xpass_line/viz/video_overlay.py` using OpenCV to draw pass arrows, target markers, and `0-100` score badges on video frames.
- Updated `src/xpass_line/pipelines/run_video_overlay.py` to stream video with bounded memory, score detected teammates, write per-possession CSV scores, skip non-tactical overlays, and optionally export top clips.
- Added CLI controls for start time, duration, processing stride, and inference device.

### Step 7: Passing-Lane & Detector Integration (In Progress)
- Added YOLOv8 + ByteTrack player and ball detection, team clustering, carrier association, and tactical-frame filtering in `src/xpass_line/vision/detector_tracker.py`.
- Locked LAB jersey-color centroids for each tactical shot and reset them on non-tactical frames.
- Added configurable low ball confidence (`0.08`) and inference image size (`1280`), with up to eight tactical-frame ball/carrier holdover.
- Connected detector outputs to possession state and the video scoring pipeline.
- Added `--fallback-carrier` for testing pass scoring when ball/carrier detection is unavailable.
- Added three-frame carrier-switch confirmation, up to ten tactical-frame possession holdover, and stable possession IDs in pass-score CSV rows and the HUD.
- Filtered referee/linesman-like outliers with a LAB jersey-color distance limit, rejected weak team clusters, and cached each track's team assignment to prevent tactical-frame flips.
- Added upper-body HSV saturation/value checks with stricter LAB palette matching for neutral white, grey, and black kits.
- Added a consecutive-frame touchline-track filter that removes edge-hugging tracks only after they remain away from the ball and have never contested or carried it; ball-involved players stay eligible.
- Added inverse-homography pitch-bound checks and local HSV green-turf support around feet/lower torso to suppress crowd, advertising, and off-pitch detections before possession scoring or rendering.
- Require three consecutive valid detections before a track enters possession features or receives a foot ring; existing tactical-frame EMA smoothing reduces pixel jitter.
- Increased nearest-ball carrier association radius and retained the active possession, defender distance, and pass lanes across brief tactical gaps and stride-skipped frames; a frame histogram cut check clears the carryover before rendering a new shot.
- Added tactical-frame EMA smoothing for player feet and projected pass endpoints, resetting coordinate history whenever the frame is non-tactical.
- Reworked tactical video rendering with clipped pixel projections, team-colored foot rings, a carrier/nearest-opponent tag, dark-backed one-decimal score pills, and a semi-transparent mode/possession/best-score HUD.
- Added a dark two-panel post-run report at `<output-stem>_summary.png`, with score/xT timelines, clip metrics, profiled top pass windows, and a matching terminal summary table.
- Added completion percentages to the top-two pass badges and extended tactical carrier holdover to 15 frames for brief ball occlusions.
- Tuned projected pixel-coordinate EMA smoothing to alpha `0.30` with three-frame coordinate history retention, and held top-K pass targets through up to three tactical score/rank flickers.
- Refined pass rays and score pills with consistent anti-aliased line weight, carrier-label and goal-line collision avoidance, and frame-clamped text boxes.
- Added raw plus three-sample EMA timeline series to the summary chart and separated selected top pass windows by at least one second.
- Increased projected player/carrier/teammate coordinate EMA strength to alpha `0.20`; applied a `2.5 px` deadband to non-carrier player feet and pill anchors.
- Stabilized the displayed top-K pass-target order when challenger scores are within `2.0` points, retaining selected targets for up to four tactical frames and releasing them when the score gap is larger.
- Reserved the top-right HUD bounds during carrier and pass-pill placement, smoothing badge anchors while keeping the fitted text and pill bounds within the video frame.
- Verified dark/white/grey official-color rejection, centroid/track team stability, pitch/turf rejection, three-frame track maturity, persistent touchline exclusion and ball-participation exemption, carrier debounce and holdover, EMA/reset behavior, active overlays across stride gaps, imports, CLI help, and synthetic CSV output.
- Verified coordinate EMA/deadband behavior, tied-score target retention and release, badge/HUD separation and frame bounds, imports, CLI help, and automatic MP4/CSV/PNG output with a short synthetic video.
- Finalized the portfolio README with project capabilities, pipeline architecture, installation and CLI quickstart, sample clip summaries, and the tracked source tree.
- Copied the latest processed summary chart to `assets/demo_summary.png` as a Git-trackable README showcase asset; kept local data, virtual environments, Python caches, and MP4/MOV media ignored.
- Add passing-lane corridor defender counts between carrier and receiver.
