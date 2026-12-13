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

### Step 4: Passing-Lane & Geometric Pressure Features (Next)
- Add corridor/cone defender counts between carrier and receiver.
- Incorporate receiver orientation and sideline/endline proximity.

### Step 5: Tactical Mode & Expected Threat Scoring (Planned)
- Combine completion probability with forward progression (`dx`) and zone value to score line-breaking passes under configurable tactical modes.
