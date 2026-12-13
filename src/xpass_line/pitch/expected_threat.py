import numpy as np
import pandas as pd

from xpass_line.features.pass_features import PITCH_LENGTH, PITCH_WIDTH, PlayerState

XT_COLS: int = 16
XT_ROWS: int = 12


def build_xt_grid(n_cols: int = XT_COLS, n_rows: int = XT_ROWS) -> np.ndarray:
    """Build a smooth 16x12 Expected Threat grid over the 105.0m x 68.0m pitch."""
    x_norm = (np.arange(n_cols, dtype=float) + 0.5) / float(n_cols)
    y_meters = ((np.arange(n_rows, dtype=float) + 0.5) / float(n_rows)) * PITCH_WIDTH
    y_dist_from_center = np.abs(y_meters - (PITCH_WIDTH / 2.0))

    longitudinal_threat = 0.005 + 0.035 * (x_norm**2) + 0.28 * (x_norm**5)
    sigma_y = 26.0 - 11.0 * (x_norm**2)
    central_weight = np.exp(-0.5 * (y_dist_from_center[:, None] / sigma_y[None, :]) ** 2)

    grid = longitudinal_threat[None, :] * (0.45 + 0.75 * central_weight)
    return np.round(grid, 6)


DEFAULT_XT_GRID: np.ndarray = build_xt_grid()


def coords_to_grid_indices(
    x: float,
    y: float,
    n_cols: int = XT_COLS,
    n_rows: int = XT_ROWS,
) -> tuple[int, int]:
    """Map pitch (x, y) coordinates to clamped (col, row) grid indices."""
    col = int(np.clip(np.floor((x / PITCH_LENGTH) * n_cols), 0, n_cols - 1))
    row = int(np.clip(np.floor((y / PITCH_WIDTH) * n_rows), 0, n_rows - 1))
    return col, row


def xt(x: float, y: float, xt_grid: np.ndarray | None = None) -> float:
    """Look up Expected Threat value at pitch coordinates (x, y)."""
    grid = DEFAULT_XT_GRID if xt_grid is None else xt_grid
    n_rows, n_cols = grid.shape
    col, row = coords_to_grid_indices(x=x, y=y, n_cols=n_cols, n_rows=n_rows)
    return float(grid[row, col])


def compute_delta_xt(
    x_start: float,
    y_start: float,
    x_end: float,
    y_end: float,
    xt_grid: np.ndarray | None = None,
) -> float:
    """Compute change in Expected Threat from pass start to pass end."""
    return xt(x_end, y_end, xt_grid=xt_grid) - xt(x_start, y_start, xt_grid=xt_grid)


def attach_xt_features(
    carrier: PlayerState,
    candidate_features: pd.DataFrame,
    xt_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Attach zone_xt_start, zone_xt_end, and delta_xt columns to candidate passes."""
    enriched = candidate_features.copy()
    start_xt = xt(carrier.x, carrier.y, xt_grid=xt_grid)
    end_xts = [
        xt(float(row.target_x), float(row.target_y), xt_grid=xt_grid)
        for row in enriched.itertuples(index=False)
    ]

    enriched["zone_xt_start"] = start_xt
    enriched["zone_xt_end"] = end_xts
    enriched["delta_xt"] = enriched["zone_xt_end"] - enriched["zone_xt_start"]
    return enriched
