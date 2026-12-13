from dataclasses import dataclass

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
