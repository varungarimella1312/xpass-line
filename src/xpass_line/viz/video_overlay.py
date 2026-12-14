from collections.abc import Mapping, Sequence

import cv2
import numpy as np
import pandas as pd

from xpass_line.features.pass_features import PlayerState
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

    def __init__(self, alpha: float = 0.35) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be greater than 0 and no greater than 1.")
        self.alpha = alpha
        self._previous: dict[str, tuple[float, float]] = {}

    def smooth(
        self,
        coordinates: Mapping[str, tuple[float, float]],
    ) -> dict[str, tuple[float, float]]:
        smoothed: dict[str, tuple[float, float]] = {}
        for key, current in coordinates.items():
            previous = self._previous.get(key)
            if previous is None:
                smoothed[key] = current
            else:
                smoothed[key] = (
                    (1.0 - self.alpha) * previous[0] + self.alpha * current[0],
                    (1.0 - self.alpha) * previous[1] + self.alpha * current[1],
                )
        self._previous = smoothed
        return smoothed

    def reset(self) -> None:
        self._previous.clear()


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


def _draw_score_pill(
    frame: np.ndarray,
    anchor: tuple[int, int],
    text: str,
    accent: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    height = text_height + 10
    width = text_width + 25
    center_x, center_y = _clamp_pixel(frame, anchor)
    frame_height, frame_width = frame.shape[:2]
    x1 = min(max(center_x - width // 2, 0), max(0, frame_width - width))
    y1 = min(max(center_y - height // 2, 0), max(0, frame_height - height))
    x2 = min(frame_width - 1, x1 + width)
    y2 = min(frame_height - 1, y1 + height)
    _fill_rounded_rectangle(
        frame,
        (x1, y1, x2, y2),
        height // 2,
        PANEL_COLOR,
    )
    cv2.circle(frame, (x1 + 8, (y1 + y2) // 2), 3, accent, -1, lineType=cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (x1 + 15, y1 + 5 + text_height - baseline // 2),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        lineType=cv2.LINE_AA,
    )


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
    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )
    padding_x = 9
    padding_y = 7
    card_width = text_width + 2 * padding_x
    card_height = text_height + 2 * padding_y
    frame_height, frame_width = frame.shape[:2]
    x1 = max(0, frame_width - card_width - 10)
    y1 = 10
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
        player.track_id: f"player:{player.track_id}"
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
        carrier_key = f"carrier:{carrier.player_id}"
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
            if teammate_id.isdigit():
                target_key = player_keys.get(
                    int(teammate_id),
                    f"target:{teammate_id}",
                )
            else:
                target_key = f"target:{teammate_id}"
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

    if (
        carrier is not None
        and carrier_pixel is not None
        and homography is not None
        and not scored_candidates.empty
    ):
        for row in scored_candidates.head(top_k).itertuples(index=False):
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
                thickness=1,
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
            label_anchor = (
                int(round(0.55 * target_pixel[0] + 0.45 * carrier_pixel[0])),
                int(round(0.55 * target_pixel[1] + 0.45 * carrier_pixel[1])) - 10,
            )
            _draw_score_pill(annotated, label_anchor, f"{score:.1f}", color)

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
        carrier_label = "CARRIER"
        if carrier is not None:
            carrier_label += f" {carrier.player_id}"
        if nearest_defender_distance_m is not None:
            carrier_label += f" | NEAREST OPPONENT {nearest_defender_distance_m:.1f}m"
        _draw_score_pill(
            annotated,
            (carrier_pixel[0] + 82, carrier_pixel[1] - 14),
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
