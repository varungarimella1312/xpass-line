# xpass-line

Modular Python framework for football possession analysis and forward-pass completion probability modeling.

## Overview

`xpass-line` models pass decisions from a state-dependent possession perspective on a standard `105.0m x 68.0m` pitch (attacking toward `x = 105.0`):

- **Ball carrier**: the player in possession.
- **Candidate teammates**: 10 teammates eligible to receive the pass.
- **Opponents**: 11 defenders exerting spatial pressure.

## Architecture

```text
xpass-line/
├── pyproject.toml
├── AGENTS.md
├── STATE.md
├── README.md
├── src/
│   └── xpass_line/
│       ├── __init__.py
│       ├── features/
│       │   ├── __init__.py
│       │   └── pass_features.py
│       └── models/
│           ├── __init__.py
│           └── pass_scorer.py
└── experiments/
    └── step3_baseline.py
```

- `xpass_line.features.pass_features`: computes `dx`, `dy`, `pass_dist`, and `defenders_within_6m` for each candidate teammate relative to the ball carrier and opposing defenders.
- `xpass_line.models.pass_scorer`: generates synthetic pass training data, fits a `LogisticRegression` completion model, reports accuracy and Brier score, and scores candidate pass options.
- `experiments/step3_baseline.py`: end-to-end baseline script evaluating candidate teammates for ball carrier `A1` at `(74.2, 58.8)`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

Run the baseline experiment:

```bash
python experiments/step3_baseline.py
```
