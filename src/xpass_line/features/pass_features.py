from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

PITCH_LENGTH: float = 105.0
PITCH_WIDTH: float = 68.0
PRESSURE_RADIUS_M: float = 6.0


@dataclass(frozen=True)
class PlayerState:
    """Spatial position of a player on a 105m x 68m pitch."""

    player_id: str
    x: float
    y: float


def compute_pass_features(
    carrier: PlayerState,
    teammates: Sequence[PlayerState],
    defenders: Sequence[PlayerState],
    pressure_radius: float = PRESSURE_RADIUS_M,
) -> pd.DataFrame:
    """Compute geometric and spatial-pressure pass features for candidate teammates."""
    if not teammates:
        return pd.DataFrame(
            columns=[
                "player_id",
                "target_x",
                "target_y",
                "dx",
                "dy",
                "pass_dist",
                "defenders_within_6m",
            ]
        )

    defender_coords = np.array([[d.x, d.y] for d in defenders], dtype=float)
    rows: list[dict[str, str | float | int]] = []

    for teammate in teammates:
        dx = teammate.x - carrier.x
        dy = teammate.y - carrier.y
        pass_dist = float(np.hypot(dx, dy))

        if defender_coords.size == 0:
            defenders_within_radius = 0
        else:
            target_coord = np.array([teammate.x, teammate.y], dtype=float)
            distances = np.linalg.norm(defender_coords - target_coord, axis=1)
            defenders_within_radius = int(np.sum(distances <= pressure_radius))

        rows.append(
            {
                "player_id": teammate.player_id,
                "target_x": teammate.x,
                "target_y": teammate.y,
                "dx": dx,
                "dy": dy,
                "pass_dist": pass_dist,
                "defenders_within_6m": defenders_within_radius,
            }
        )

    return pd.DataFrame(rows)
