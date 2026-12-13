# AGENTS.md

## Project Conventions
- Package source lives under `src/xpass_line/` using a `src/` layout.
- All runnable verification and baseline scripts live under `experiments/`.
- Dependencies are declared in `pyproject.toml` and installed in editable mode (`pip install -e .`).

## Coordinate System Rules
- Standard pitch dimensions: length `105.0` m (`x` in `[0.0, 105.0]`), width `68.0` m (`y` in `[0.0, 68.0]`).
- Attacking direction is always normalized left-to-right: higher `x` moves toward the opponent's goal (`x = 105.0`).
- `dx = target_x - carrier_x` (positive `dx` indicates a forward pass).
- `dy = target_y - carrier_y` (lateral displacement across the pitch width).
- `pass_dist = sqrt(dx^2 + dy^2)` in meters.

## State-Dependent Possession Framing
- Every frame or decision state is defined relative to the team currently in possession:
  - **Ball carrier**: 1 player with coordinates `(x, y)` and identifier (e.g., `A1`).
  - **Candidate teammates**: 10 outfield/goalkeeper teammates on the possessing team.
  - **Defenders**: 11 opposing players acting as spatial pressure sources around each target location.
- Spatial pressure features (such as `defenders_within_6m`) are computed from the Euclidean distance between each candidate teammate and all 11 opposing defenders.

## Tactical Mode Concept
- Pass evaluation is conditioned on tactical intent:
  - **Possession retention**: prioritizes high completion probability (`p_complete`) under low spatial pressure.
  - **Line-breaking / progression**: weights forward progression (`dx > 0`) alongside completion probability to value progressive passes into space.
- Future model iterations will incorporate tactical mode weights, passing-lane interception geometry, and pitch-control surfaces.

## Code Style
- Python `>=3.10` with full type hints on all function signatures and return types.
- Zero inline comments (`# ...`) in source files; keep code self-documenting with clear naming and concise docstrings.
- Small, single-purpose, modular functions with no duplicated logic.
