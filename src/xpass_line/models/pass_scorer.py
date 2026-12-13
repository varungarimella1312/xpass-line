from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split

from xpass_line.features.pass_features import PITCH_LENGTH, PITCH_WIDTH

FEATURE_COLUMNS: tuple[str, ...] = (
    "dx",
    "dy",
    "pass_dist",
    "defenders_within_6m",
)

TacticalMode = Literal["attacking", "balanced", "control"]

TACTICAL_MODE_WEIGHTS: dict[TacticalMode, tuple[float, float]] = {
    "attacking": (0.30, 0.70),
    "balanced": (0.55, 0.45),
    "control": (0.85, 0.15),
}

DEFAULT_XT_GAIN_SCALE: float = 0.12


@dataclass(frozen=True)
class PassScorerResult:
    """Trained pass completion model and holdout evaluation metrics."""

    model: LogisticRegression
    accuracy: float
    brier_score: float
    train_size: int
    test_size: int


def generate_synthetic_passes(
    n_samples: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic pass dataset on a 105m x 68m pitch."""
    rng = np.random.default_rng(random_state)

    carrier_x = rng.uniform(10.0, PITCH_LENGTH - 15.0, size=n_samples)
    carrier_y = rng.uniform(5.0, PITCH_WIDTH - 5.0, size=n_samples)

    raw_dx = rng.normal(loc=4.0, scale=14.0, size=n_samples)
    raw_dy = rng.normal(loc=0.0, scale=14.0, size=n_samples)

    target_x = np.clip(carrier_x + raw_dx, 0.0, PITCH_LENGTH)
    target_y = np.clip(carrier_y + raw_dy, 0.0, PITCH_WIDTH)

    dx = target_x - carrier_x
    dy = target_y - carrier_y
    pass_dist = np.hypot(dx, dy)

    pressure_lambda = np.clip(0.4 + 0.025 * np.maximum(dx, 0.0), 0.2, 2.5)
    defenders_within_6m = rng.poisson(lam=pressure_lambda)

    logits = (
        2.6
        - 0.075 * pass_dist
        - 0.028 * np.maximum(dx, 0.0)
        - 0.008 * np.abs(dy)
        - 0.85 * defenders_within_6m
    )
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    completed = rng.binomial(n=1, p=probabilities)

    return pd.DataFrame(
        {
            "dx": dx,
            "dy": dy,
            "pass_dist": pass_dist,
            "defenders_within_6m": defenders_within_6m,
            "completed": completed,
        }
    )


def train_pass_scorer(
    dataset: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> PassScorerResult:
    """Fit a logistic regression pass completion model and evaluate on a holdout split."""
    features = dataset[list(FEATURE_COLUMNS)]
    targets = dataset["completed"]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=test_size,
        random_state=random_state,
        stratify=targets,
    )

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    return PassScorerResult(
        model=model,
        accuracy=float(accuracy_score(y_test, y_pred)),
        brier_score=float(brier_score_loss(y_test, y_prob)),
        train_size=len(x_train),
        test_size=len(x_test),
    )


def predict_pass_probabilities(
    model: LogisticRegression,
    candidate_features: pd.DataFrame,
) -> pd.DataFrame:
    """Predict pass completion probabilities for candidate teammates."""
    scored = candidate_features.copy()
    scored["p_complete"] = model.predict_proba(scored[list(FEATURE_COLUMNS)])[:, 1]
    return scored.sort_values(by="p_complete", ascending=False).reset_index(drop=True)


def score_candidate_passes(
    candidate_features: pd.DataFrame,
    mode: TacticalMode = "balanced",
    xt_gain_scale: float = DEFAULT_XT_GAIN_SCALE,
) -> pd.DataFrame:
    """Combine completion probability and xT gain into a 0-100 tactical pass score."""
    if mode not in TACTICAL_MODE_WEIGHTS:
        valid_modes = ", ".join(sorted(TACTICAL_MODE_WEIGHTS))
        raise ValueError(f"Unsupported tactical mode '{mode}'. Choose from: {valid_modes}.")

    if "p_complete" not in candidate_features.columns or "delta_xt" not in candidate_features.columns:
        raise ValueError("candidate_features must include 'p_complete' and 'delta_xt' columns.")

    retention_weight, threat_weight = TACTICAL_MODE_WEIGHTS[mode]
    scored = candidate_features.copy()

    p_complete = np.clip(scored["p_complete"].to_numpy(dtype=float), 0.0, 1.0)
    positive_delta_xt = np.maximum(0.0, scored["delta_xt"].to_numpy(dtype=float))
    expected_xt_gain = p_complete * positive_delta_xt

    normalized_threat = np.clip(expected_xt_gain / xt_gain_scale, 0.0, 1.0)
    combined_score = retention_weight * p_complete + threat_weight * normalized_threat

    scored["expected_xt_gain"] = expected_xt_gain
    scored["tactical_mode"] = mode
    scored["pass_score"] = np.round(100.0 * np.clip(combined_score, 0.0, 1.0), 2)
    return scored.sort_values(by="pass_score", ascending=False).reset_index(drop=True)
