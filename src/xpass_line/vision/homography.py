import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class HomographyKeyframe:
    """Calibration homography associated with a source-video frame index."""

    frame_index: int
    homography: np.ndarray


class HomographySmoother:
    """Maintain an exponentially smoothed homography and reset across non-tactical frames."""

    def __init__(self, initial_homography: np.ndarray, alpha: float = 0.2) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be greater than 0 and no greater than 1.")

        self._initial_homography = _normalize_homography(initial_homography)
        self._current_homography: np.ndarray | None = None
        self.alpha = alpha

    def update(
        self,
        is_tactical_frame: bool,
        homography: np.ndarray | None = None,
        fallback_homography: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update from a frame estimate or calibration fallback and return the smoothed matrix."""
        fallback = self._initial_homography if fallback_homography is None else fallback_homography
        fallback = _normalize_homography(fallback)
        if not is_tactical_frame:
            self._current_homography = None
            return fallback.copy()

        target = fallback if homography is None else _normalize_homography(homography)
        if self._current_homography is None:
            self._current_homography = target
        else:
            smoothed = (
                (1.0 - self.alpha) * self._current_homography
                + self.alpha * target
            )
            self._current_homography = _normalize_homography(smoothed)
        return self._current_homography.copy()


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
    return _normalize_homography(matrix)


def project_points(
    points: Sequence[tuple[float, float]] | np.ndarray,
    homography: np.ndarray,
    frame_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Project (N, 2) pitch coordinates into (N, 2) frame pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (N, 2).")

    reshaped = pts.reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(reshaped, homography)
    coordinates = projected.reshape(-1, 2)
    if not np.isfinite(coordinates).all():
        raise ValueError("homography projection produced non-finite pixel coordinates.")
    if frame_shape is not None:
        height, width = frame_shape
        if height < 1 or width < 1:
            raise ValueError("frame_shape dimensions must be positive.")
        coordinates[:, 0] = np.clip(coordinates[:, 0], 0, width - 1)
        coordinates[:, 1] = np.clip(coordinates[:, 1], 0, height - 1)
    return coordinates


def project_point(
    x: float,
    y: float,
    homography: np.ndarray,
    frame_shape: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Project a single (x, y) pitch coordinate into integer (u, v) pixel coordinates."""
    projected = project_points(
        np.array([[x, y]], dtype=np.float64),
        homography,
        frame_shape=frame_shape,
    )
    return int(round(float(projected[0, 0]))), int(round(float(projected[0, 1])))


def load_calibration_keypoints(
    calibration_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Load base calibration points or the first keyframe's points from JSON."""
    with Path(calibration_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Calibration JSON must contain an object.")

    calibration = payload
    if "pitch_points" not in calibration or "image_points" not in calibration:
        keyframes = calibration.get("keyframes", [])
        if not isinstance(keyframes, list) or not keyframes:
            raise ValueError("Calibration JSON must include base points or at least one keyframe.")
        calibration = keyframes[0]

    pitch_points = np.asarray(calibration["pitch_points"], dtype=np.float64)
    image_points = np.asarray(calibration["image_points"], dtype=np.float64)
    return pitch_points, image_points


def load_calibration_keyframes(
    calibration_path: str | Path,
) -> list[HomographyKeyframe]:
    """Load frame-indexed pitch/image point calibrations from optional JSON keyframes."""
    with Path(calibration_path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Calibration JSON must contain an object.")

    keyframes = payload.get("keyframes", [])
    if not isinstance(keyframes, list):
        raise ValueError("Calibration 'keyframes' must be a list.")

    loaded: list[HomographyKeyframe] = []
    for keyframe in keyframes:
        if not isinstance(keyframe, dict):
            raise ValueError("Each calibration keyframe must be a JSON object.")
        frame_index = int(keyframe["frame_index"])
        if frame_index < 0:
            raise ValueError("Calibration keyframe indexes cannot be negative.")
        homography = compute_homography(
            keyframe["pitch_points"],
            keyframe["image_points"],
        )
        loaded.append(HomographyKeyframe(frame_index, homography))

    loaded.sort(key=lambda keyframe: keyframe.frame_index)
    if len({keyframe.frame_index for keyframe in loaded}) != len(loaded):
        raise ValueError("Calibration keyframe indexes must be unique.")
    return loaded


def calibration_homography_for_frame(
    frame_index: int,
    keyframes: Sequence[HomographyKeyframe],
    fallback_homography: np.ndarray,
) -> np.ndarray:
    """Select the closest preceding calibration keyframe, falling back to the base matrix."""
    previous_keyframes = [
        keyframe for keyframe in keyframes if keyframe.frame_index <= frame_index
    ]
    if previous_keyframes:
        latest_keyframe = max(previous_keyframes, key=lambda keyframe: keyframe.frame_index)
        return latest_keyframe.homography.copy()
    return _normalize_homography(fallback_homography)


def _normalize_homography(homography: np.ndarray) -> np.ndarray:
    matrix = np.asarray(homography, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("homography must be a finite 3x3 matrix.")

    scale = float(matrix[2, 2])
    if abs(scale) < 1e-12:
        scale = float(np.linalg.norm(matrix))
    if abs(scale) < 1e-12:
        raise ValueError("homography cannot be a zero matrix.")
    return matrix / scale
