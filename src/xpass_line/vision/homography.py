import json
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np


def compute_homography(
    pitch_points: Sequence[tuple[float, float]] | np.ndarray,
    image_points: Sequence[tuple[float, float]] | np.ndarray,
) -> np.ndarray:
    """Compute a 3x3 homography matrix mapping (x, y) pitch coordinates to (u, v) pixels."""
    src = np.asarray(pitch_points, dtype=np.float64)
    dst = np.asarray(image_points, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2 or dst.shape != src.shape:
        raise ValueError("pitch_points and image_points must both have shape (N, 2).")
    if src.shape[0] < 4:
        raise ValueError("At least 4 corresponding point pairs are required to compute a homography.")

    matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC)
    if matrix is None:
        raise ValueError("Failed to estimate homography from the provided keypoints.")
    return matrix


def project_points(
    points: Sequence[tuple[float, float]] | np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    """Project (N, 2) pitch coordinates into (N, 2) frame pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    reshaped = pts.reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(reshaped, homography)
    return projected.reshape(-1, 2)


def project_point(
    x: float,
    y: float,
    homography: np.ndarray,
) -> tuple[int, int]:
    """Project a single (x, y) pitch coordinate into integer (u, v) pixel coordinates."""
    projected = project_points(np.array([[x, y]], dtype=np.float64), homography)
    return int(round(float(projected[0, 0]))), int(round(float(projected[0, 1])))


def load_calibration_keypoints(
    calibration_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load pitch_points and image_points arrays from a JSON calibration file."""
    with Path(calibration_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    pitch_points = np.asarray(payload["pitch_points"], dtype=np.float64)
    image_points = np.asarray(payload["image_points"], dtype=np.float64)
    return pitch_points, image_points
