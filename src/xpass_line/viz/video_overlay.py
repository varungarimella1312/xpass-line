import math
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np
import pandas as pd

from xpass_line.features.pass_features import PITCH_LENGTH, PITCH_WIDTH, PlayerState
from xpass_line.models.pass_scorer import TacticalMode
from xpass_line.vision.detector_tracker import PlayerDetection
from xpass_line.vision.homography import project_point


TEAM_COLORS: dict[int, tuple[int, int, int]] = {
    0: (255, 170, 80),
    1: (80, 190, 255),
}
CARRIER_COLOR: tuple[int, int, int] = (70, 235, 245)
PANEL_COLOR: tuple[int, int, int] = (20, 27, 38)
TEXT_COLOR: tuple[int, int, int] = (240, 244, 250)


class PixelCoordinateSmoother:
    """Apply framewise EMA smoothing to tactical pixel coordinates."""

    def __init__(self, alpha: float = 0.3, holdover_frames: int = 3) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be greater than 0 and no greater than 1.")
        if holdover_frames < 0:
            raise ValueError("holdover_frames cannot be negative.")
        self.alpha = alpha
        self.holdover_frames = holdover_frames
        self._previous: dict[str, tuple[float, float]] = {}
        self._missing_frames: dict[str, int] = {}

    def smooth(
        self,
        coordinates: Mapping[str, tuple[float, float]],
    ) -> dict[str, tuple[float, float]]:
        smoothed: dict[str, tuple[float, float]] = {}
        missing_frames: dict[str, int] = {}
        for key, current in coordinates.items():
            previous = self._previous.get(key)
            if previous is None:
                smoothed[key] = current
            else:
                smoothed[key] = (
                    (1.0 - self.alpha) * previous[0] + self.alpha * current[0],
                    (1.0 - self.alpha) * previous[1] + self.alpha * current[1],
                )
            missing_frames[key] = 0
        for key, previous in self._previous.items():
            if key in coordinates:
                continue
            age = self._missing_frames.get(key, 0) + 1
            if age <= self.holdover_frames:
                smoothed[key] = previous
                missing_frames[key] = age
        self._previous = smoothed
        self._missing_frames = missing_frames
        return smoothed

    def reset(self) -> None:
        self._previous.clear()
        self._missing_frames.clear()


class PassTargetStabilizer:
    """Retain scored pass targets for a short gap to prevent line flicker."""

    def __init__(self, holdover_frames: int = 3) -> None:
        if holdover_frames < 0:
            raise ValueError("holdover_frames cannot be negative.")
        self.holdover_frames = holdover_frames
        self._targets: dict[str, dict[str, Any]] = {}
        self._missing_frames: dict[str, int] = {}

    def update(
        self,
        scored_candidates: pd.DataFrame,
        top_k: int,
    ) -> pd.DataFrame:
        if not scored_candidates.empty and not {
            "player_id",
            "pass_score",
        }.issubset(scored_candidates.columns):
            raise ValueError("scored_candidates must include player_id and pass_score.")
        candidate_targets = {
            str(row["player_id"]): row
            for row in scored_candidates.to_dict(orient="records")
        }
        current_targets = dict(
            sorted(
                candidate_targets.items(),
                key=lambda item: float(item[1]["pass_score"]),
                reverse=True,
            )[:top_k]
        )
        if top_k <= 0:
            self.reset()
            return pd.DataFrame()
        targets: dict[str, dict[str, Any]] = {}
        missing_frames: dict[str, int] = {}
        for target_id, previous_target in self._targets.items():
            if target_id in current_targets:
                continue
            age = self._missing_frames.get(target_id, 0) + 1
            if age <= self.holdover_frames:
                targets[target_id] = previous_target
                missing_frames[target_id] = age
        for target_id, current_target in current_targets.items():
            targets[target_id] = current_target
            missing_frames[target_id] = 0
        targets = dict(list(targets.items())[:top_k])
        missing_frames = {
            target_id: missing_frames[target_id]
            for target_id in targets
        }
        self._targets = targets
        self._missing_frames = missing_frames
        if not targets:
            return pd.DataFrame()
        return (
            pd.DataFrame(targets.values())
            .sort_values("pass_score", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

    def reset(self) -> None:
        self._targets.clear()
        self._missing_frames.clear()


def _score_to_bgr(score: float) -> tuple[int, int, int]:
    clamped = max(0.0, min(100.0, score))
    if clamped >= 60.0:
        return (80, 220, 100)
    if clamped >= 35.0:
        return (50, 200, 255)
    return (80, 90, 240)


def _clamp_pixel(frame: np.ndarray, point: tuple[float, float]) -> tuple[int, int]:
    height, width = frame.shape[:2]
    return (
        min(max(int(round(point[0])), 0), width - 1),
        min(max(int(round(point[1])), 0), height - 1),
    )


def _player_coordinate_key(player_id: str | int) -> str:
    identifier = str(player_id)
    if identifier.isdigit():
        identifier = str(int(identifier))
    return f"player:{identifier}"


def _fill_rounded_rectangle(
    image: np.ndarray,
    bounds: tuple[int, int, int, int],
    radius: int,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = bounds
    corner_radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(image, (x1 + corner_radius, y1), (x2 - corner_radius, y2), color, -1)
    cv2.rectangle(image, (x1, y1 + corner_radius), (x2, y2 - corner_radius), color, -1)
    for center in (
        (x1 + corner_radius, y1 + corner_radius),
        (x2 - corner_radius, y1 + corner_radius),
        (x1 + corner_radius, y2 - corner_radius),
        (x2 - corner_radius, y2 - corner_radius),
    ):
        cv2.circle(image, center, corner_radius, color, -1, lineType=cv2.LINE_AA)


def _fit_pill_text(
    frame: np.ndarray,
    text: str,
) -> tuple[str, float, int, int, int]:
    frame_height, frame_width = frame.shape[:2]
    max_text_width = max(1, frame_width - 38)
    max_text_height = max(1, frame_height - 22)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    text_width, text_height, baseline = 0, 0, 0
    while True:
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )
        if (
            text_width <= max_text_width
            and text_height + baseline <= max_text_height
        ) or font_scale <= 0.24:
            break
        font_scale = max(0.24, font_scale - 0.04)
    if text_width > max_text_width:
        fitted_text = text
        while fitted_text and text_width > max_text_width:
            fitted_text = fitted_text[:-1]
            (text_width, text_height), baseline = cv2.getTextSize(
                fitted_text,
                font,
                font_scale,
                thickness,
            )
        text = fitted_text
    return text, font_scale, text_width, text_height, baseline


def _pill_bounds(
    frame: np.ndarray,
    anchor: tuple[int, int],
    text: str,
) -> tuple[int, int, int, int]:
    _, _, text_width, text_height, _ = _fit_pill_text(frame, text)
    frame_height, frame_width = frame.shape[:2]
    width = min(max(1, text_width + 25), max(1, frame_width - 12))
    height = min(max(1, text_height + 10), max(1, frame_height - 12))
    center_x, center_y = _clamp_pixel(frame, anchor)
    margin_x = min(6, max(0, (frame_width - width) // 2))
    margin_y = min(6, max(0, (frame_height - height) // 2))
    x1 = min(
        max(center_x - width // 2, margin_x),
        max(margin_x, frame_width - margin_x - width),
    )
    y1 = min(
        max(center_y - height // 2, margin_y),
        max(margin_y, frame_height - margin_y - height),
    )
    return x1, y1, x1 + width - 1, y1 + height - 1


def _boxes_intersect(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    gap: int = 4,
) -> bool:
    return not (
        first[2] + gap < second[0]
        or second[2] + gap < first[0]
        or first[3] + gap < second[1]
        or second[3] + gap < first[1]
    )


def _distance_to_segment(
    point: tuple[float, float],
    segment: tuple[tuple[int, int], tuple[int, int]],
) -> float:
    start, end = segment
    dx = float(end[0] - start[0])
    dy = float(end[1] - start[1])
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    projection = max(
        0.0,
        min(
            1.0,
            ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy)
            / length_squared,
        ),
    )
    closest = (start[0] + projection * dx, start[1] + projection * dy)
    return math.hypot(point[0] - closest[0], point[1] - closest[1])


def _near_goal_line(
    bounds: tuple[int, int, int, int],
    goal_lines: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> bool:
    center = ((bounds[0] + bounds[2]) / 2.0, (bounds[1] + bounds[3]) / 2.0)
    radius = math.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]) / 2.0
    return any(
        _distance_to_segment(center, goal_line) <= radius + 5.0
        for goal_line in goal_lines
    )


def _choose_pill_anchor(
    frame: np.ndarray,
    anchors: Sequence[tuple[int, int]],
    text: str,
    occupied_bounds: Sequence[tuple[int, int, int, int]],
    goal_lines: Sequence[tuple[tuple[int, int], tuple[int, int]]],
) -> tuple[int, int]:
    if not anchors:
        raise ValueError("At least one pill anchor is required.")
    fallback = anchors[0]
    non_overlapping: tuple[int, int] | None = None
    for anchor in anchors:
        bounds = _pill_bounds(frame, anchor, text)
        if any(_boxes_intersect(bounds, occupied) for occupied in occupied_bounds):
            continue
        if non_overlapping is None:
            non_overlapping = anchor
        if not _near_goal_line(bounds, goal_lines):
            return anchor
    return non_overlapping if non_overlapping is not None else fallback


def _draw_score_pill(
    frame: np.ndarray,
    anchor: tuple[int, int],
    text: str,
    accent: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    text, font_scale, _, text_height, baseline = _fit_pill_text(frame, text)
    x1, y1, x2, y2 = _pill_bounds(frame, anchor, text)
    _fill_rounded_rectangle(
        frame,
        (x1, y1, x2, y2),
        (y2 - y1 + 1) // 2,
        PANEL_COLOR,
    )
    cv2.circle(
        frame,
        (min(x1 + 8, x2), (y1 + y2) // 2),
        3,
        accent,
        -1,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (min(x1 + 15, x2), min(y2, y1 + 5 + text_height - baseline // 2)),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        lineType=cv2.LINE_AA,
    )
    return x1, y1, x2, y2


def _goal_line_segments(
    frame: np.ndarray,
    homography: np.ndarray | None,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    if homography is None:
        return []
    frame_shape = (frame.shape[0], frame.shape[1])
    return [
        (
            _clamp_pixel(
                frame,
                project_point(x_position, 0.0, homography, frame_shape=frame_shape),
            ),
            _clamp_pixel(
                frame,
                project_point(
                    x_position,
                    PITCH_WIDTH,
                    homography,
                    frame_shape=frame_shape,
                ),
            ),
        )
        for x_position in (0.0, PITCH_LENGTH)
    ]


def _lane_pill_anchors(
    carrier_pixel: tuple[int, int],
    target_pixel: tuple[int, int],
) -> list[tuple[int, int]]:
    dx = target_pixel[0] - carrier_pixel[0]
    dy = target_pixel[1] - carrier_pixel[1]
    distance = math.hypot(dx, dy)
    if distance == 0.0:
        return [carrier_pixel]
    perpendicular = (-dy / distance, dx / distance)
    anchors = []
    for fraction in (0.38, 0.54, 0.70):
        base_x = carrier_pixel[0] + fraction * dx
        base_y = carrier_pixel[1] + fraction * dy
        for offset in (14.0, -14.0, 0.0):
            anchors.append(
                (
                    int(round(base_x + perpendicular[0] * offset)),
                    int(round(base_y + perpendicular[1] * offset)),
                )
            )
    return anchors


def _carrier_pill_anchors(
    carrier_pixel: tuple[int, int],
) -> list[tuple[int, int]]:
    x_position, y_position = carrier_pixel
    return [
        (x_position + 90, y_position - 18),
        (x_position - 90, y_position - 18),
        (x_position + 90, y_position + 18),
        (x_position - 90, y_position + 18),
        (x_position, y_position - 32),
        (x_position, y_position + 32),
    ]


def _draw_hud(
    frame: np.ndarray,
    tactical_mode: TacticalMode,
    possession_id: int | None,
    best_pass_score: float | None,
) -> None:
    possession_text = "--" if possession_id is None else str(possession_id)
    score_text = "--" if best_pass_score is None else f"{best_pass_score:.1f}"
    text = f"{tactical_mode.upper()} | POS {possession_text} | BEST {score_text}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.43
    thickness = 1
    padding_x = 9
    padding_y = 7
    frame_height, frame_width = frame.shape[:2]
    max_text_width = max(1, frame_width - 38)
    while font_scale > 0.24:
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness,
        )
        if text_width <= max_text_width:
            break
        font_scale = max(0.24, font_scale - 0.04)
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    if text_width > max_text_width:
        while text and text_width > max_text_width:
            text = text[:-1]
            (text_width, text_height), baseline = cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness,
            )
    card_width = min(text_width + 2 * padding_x, max(1, frame_width - 20))
    card_height = min(text_height + 2 * padding_y, max(1, frame_height - 20))
    x1 = max(0, frame_width - card_width - 10)
    y1 = min(10, max(0, frame_height - card_height))
    x2 = min(frame_width - 1, x1 + card_width)
    y2 = min(frame_height - 1, y1 + card_height)
    region = frame[y1:y2 + 1, x1:x2 + 1]
    panel = region.copy()
    _fill_rounded_rectangle(
        panel,
        (0, 0, panel.shape[1] - 1, panel.shape[0] - 1),
        8,
        PANEL_COLOR,
    )
    cv2.addWeighted(panel, 0.82, region, 0.18, 0.0, region)
    cv2.putText(
        region,
        text,
        (padding_x, padding_y + text_height - baseline // 2),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_pass_overlay(
    frame: np.ndarray,
    carrier: PlayerState | None,
    scored_candidates: pd.DataFrame,
    homography: np.ndarray | None,
    top_k: int = 4,
    players: Sequence[PlayerDetection] = (),
    ball_carrier_id: int | None = None,
    nearest_defender_distance_m: float | None = None,
    tactical_mode: TacticalMode = "balanced",
    possession_id: int | None = None,
    coordinate_smoother: PixelCoordinateSmoother | None = None,
) -> np.ndarray:
    """Draw smoothed tactical player rings, pass lanes, carrier details, and HUD."""
    player_keys = {
        player.track_id: _player_coordinate_key(player.track_id)
        for player in players
    }
    coordinates: dict[str, tuple[float, float]] = {
        player_keys[player.track_id]: (
            float(player.foot_pixel[0]),
            float(player.foot_pixel[1]),
        )
        for player in players
    }
    carrier_key: str | None = None
    if ball_carrier_id is not None and ball_carrier_id in player_keys:
        carrier_key = player_keys[ball_carrier_id]
    elif carrier is not None and homography is not None:
        carrier_key = _player_coordinate_key(carrier.player_id)
        projected_carrier = project_point(
            carrier.x,
            carrier.y,
            homography,
            frame_shape=(frame.shape[0], frame.shape[1]),
        )
        coordinates[carrier_key] = (
            float(projected_carrier[0]),
            float(projected_carrier[1]),
        )

    target_keys: dict[str, str] = {}
    if homography is not None and not scored_candidates.empty:
        for row in scored_candidates.head(top_k).itertuples(index=False):
            teammate_id = str(row.player_id)
            target_key = _player_coordinate_key(teammate_id)
            target_keys[teammate_id] = target_key
            if target_key not in coordinates:
                target_pixel = project_point(
                    float(row.target_x),
                    float(row.target_y),
                    homography,
                    frame_shape=(frame.shape[0], frame.shape[1]),
                )
                coordinates[target_key] = (
                    float(target_pixel[0]),
                    float(target_pixel[1]),
                )

    smoothed_coordinates = (
        coordinate_smoother.smooth(coordinates)
        if coordinate_smoother is not None
        else coordinates
    )
    annotated = frame.copy()
    player_pixels: dict[int, tuple[int, int]] = {}
    for player in players:
        foot_pixel = _clamp_pixel(annotated, smoothed_coordinates[player_keys[player.track_id]])
        player_pixels[player.track_id] = foot_pixel
        team_color = TEAM_COLORS.get(player.team_id, TEAM_COLORS[0])
        cv2.ellipse(
            annotated,
            foot_pixel,
            (12, 5),
            0.0,
            0.0,
            360.0,
            team_color,
            2,
            lineType=cv2.LINE_AA,
        )

    carrier_pixel: tuple[int, int] | None = None
    if carrier_key is not None and carrier_key in smoothed_coordinates:
        carrier_pixel = _clamp_pixel(annotated, smoothed_coordinates[carrier_key])
    elif ball_carrier_id is not None:
        carrier_pixel = player_pixels.get(ball_carrier_id)
    best_pass_score = (
        float(scored_candidates["pass_score"].max())
        if not scored_candidates.empty and "pass_score" in scored_candidates.columns
        else None
    )
    goal_lines = _goal_line_segments(annotated, homography)
    occupied_bounds: list[tuple[int, int, int, int]] = []
    carrier_label: str | None = None
    carrier_label_anchor: tuple[int, int] | None = None
    if carrier_pixel is not None:
        carrier_label = "CARRIER"
        carrier_label += (
            f" {carrier.player_id}"
            if carrier is not None
            else f" {ball_carrier_id}"
            if ball_carrier_id is not None
            else ""
        )
        if nearest_defender_distance_m is not None:
            carrier_label += f" | NEAREST OPPONENT {nearest_defender_distance_m:.1f}m"
        carrier_label_anchor = _choose_pill_anchor(
            annotated,
            _carrier_pill_anchors(carrier_pixel),
            carrier_label,
            (),
            goal_lines,
        )
        occupied_bounds.append(
            _pill_bounds(annotated, carrier_label_anchor, carrier_label)
        )

    if (
        carrier is not None
        and carrier_pixel is not None
        and homography is not None
        and not scored_candidates.empty
    ):
        for option_index, row in enumerate(
            scored_candidates.head(top_k).itertuples(index=False)
        ):
            teammate_id = str(row.player_id)
            target_key = target_keys[teammate_id]
            target_pixel = _clamp_pixel(
                annotated,
                smoothed_coordinates[target_key],
            )
            score = float(row.pass_score)
            color = _score_to_bgr(score)
            cv2.arrowedLine(
                annotated,
                carrier_pixel,
                target_pixel,
                color,
                thickness=2,
                tipLength=0.025,
                line_type=cv2.LINE_AA,
            )
            cv2.ellipse(
                annotated,
                target_pixel,
                (7, 4),
                0.0,
                0.0,
                360.0,
                color,
                1,
                lineType=cv2.LINE_AA,
            )
            label = f"{score:.1f}"
            if option_index < 2 and hasattr(row, "p_complete"):
                label += f" | {float(row.p_complete):.0%}"
            label_anchor = _choose_pill_anchor(
                annotated,
                _lane_pill_anchors(carrier_pixel, target_pixel),
                label,
                occupied_bounds,
                goal_lines,
            )
            occupied_bounds.append(
                _draw_score_pill(annotated, label_anchor, label, color)
            )

    if carrier_pixel is not None:
        cv2.ellipse(
            annotated,
            carrier_pixel,
            (16, 8),
            0.0,
            0.0,
            360.0,
            CARRIER_COLOR,
            3,
            lineType=cv2.LINE_AA,
        )
        if carrier_label is not None and carrier_label_anchor is not None:
            _draw_score_pill(
                annotated,
                carrier_label_anchor,
                carrier_label,
                CARRIER_COLOR,
            )

    _draw_hud(
        annotated,
        tactical_mode,
        possession_id,
        best_pass_score,
    )
    return annotated
