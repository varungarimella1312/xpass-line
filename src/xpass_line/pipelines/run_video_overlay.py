import argparse
import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol, TextIO

import cv2
import numpy as np
import pandas as pd

from xpass_line.features.pass_features import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    PlayerState,
    compute_pass_features,
)
from xpass_line.models.pass_scorer import (
    PassScorerResult,
    TacticalMode,
    generate_synthetic_passes,
    predict_pass_probabilities,
    score_candidate_passes,
    train_pass_scorer,
)
from xpass_line.pitch.expected_threat import attach_xt_features
from xpass_line.vision.detector_tracker import (
    DetectorTracker,
    Device,
    FrameDetections,
    PlayerDetection,
)
from xpass_line.vision.homography import (
    HomographySmoother,
    calibration_homography_for_frame,
    compute_homography,
    load_calibration_keyframes,
    load_calibration_keypoints,
    project_points,
)
from xpass_line.viz.clip_summary import generate_clip_summary, print_clip_summary
from xpass_line.viz.video_overlay import (
    PassTargetStabilizer,
    PixelCoordinateSmoother,
    draw_pass_overlay,
)


FRAME_HISTOGRAM_CORRELATION_THRESHOLD = 0.5
TOUCHLINE_MARGIN_METERS = 1.25
BALL_CONTEST_DISTANCE_METERS = 10.0
TOUCHLINE_OFFICIAL_DISTANCE_METERS = 15.0
TOUCHLINE_OFFICIAL_CONFIRMATION_FRAMES = 15
MIN_TRACK_CONFIRMATION_FRAMES = 3
MIN_PITCH_X_METERS = -3.0
MAX_PITCH_X_METERS = 108.0
MIN_PITCH_Y_METERS = -3.0
MAX_PITCH_Y_METERS = 71.0
GREEN_HUE_MIN = 30
GREEN_HUE_MAX = 100
GREEN_SATURATION_MIN = 40
GREEN_VALUE_MIN = 35
MIN_GREEN_TURF_RATIO = 0.16


@dataclass(frozen=True)
class PossessionFrame:
    """Detected or tracked player positions for a single possession frame."""

    carrier: PlayerState
    teammates: list[PlayerState]
    defenders: list[PlayerState]
    carrier_team_id: int = 0
    is_tactical_frame: bool = True


class PossessionProvider(Protocol):
    """Interface for plugging in a detector/tracker per video frame."""

    def get_possession(self, frame_idx: int, frame: np.ndarray) -> PossessionFrame | None:
        """Return possession state for frame_idx, or None if no possession overlay applies."""


class StaticPossessionProvider:
    """Default possession provider using a fixed sample 11v11 frame."""

    def __init__(self, possession_frame: PossessionFrame | None = None) -> None:
        self._frame = possession_frame or build_default_possession_frame()

    def get_possession(self, frame_idx: int, frame: np.ndarray) -> PossessionFrame | None:
        """Return the configured possession frame."""
        return self._frame


def build_default_possession_frame() -> PossessionFrame:
    """Construct a default 11v11 possession frame with carrier A1 at (74.2, 58.8)."""
    carrier = PlayerState(player_id="A1", x=74.2, y=58.8)
    teammates = [
        PlayerState(player_id="A2", x=14.5, y=34.0),
        PlayerState(player_id="A3", x=48.0, y=22.5),
        PlayerState(player_id="A4", x=52.3, y=46.0),
        PlayerState(player_id="A5", x=64.0, y=54.2),
        PlayerState(player_id="A6", x=68.5, y=38.0),
        PlayerState(player_id="A7", x=79.0, y=49.5),
        PlayerState(player_id="A8", x=84.4, y=61.0),
        PlayerState(player_id="A9", x=88.0, y=34.5),
        PlayerState(player_id="A10", x=82.0, y=18.5),
        PlayerState(player_id="A11", x=92.5, y=42.0),
    ]
    defenders = [
        PlayerState(player_id="B1", x=101.5, y=34.0),
        PlayerState(player_id="B2", x=90.0, y=40.5),
        PlayerState(player_id="B3", x=88.5, y=28.0),
        PlayerState(player_id="B4", x=86.0, y=52.0),
        PlayerState(player_id="B5", x=81.5, y=58.0),
        PlayerState(player_id="B6", x=76.5, y=45.0),
        PlayerState(player_id="B7", x=72.0, y=33.0),
        PlayerState(player_id="B8", x=74.0, y=21.0),
        PlayerState(player_id="B9", x=65.0, y=41.0),
        PlayerState(player_id="B10", x=61.0, y=51.5),
        PlayerState(player_id="B11", x=55.0, y=30.0),
    ]
    return PossessionFrame(carrier=carrier, teammates=teammates, defenders=defenders)


def _detection_to_possession(
    detections: FrameDetections,
    homography: np.ndarray,
    fallback_carrier: bool = False,
    frame_size: tuple[int, int] | None = None,
) -> PossessionFrame | None:
    if not detections.is_tactical_frame:
        return None

    carrier_id = detections.ball_carrier_id
    carrier_detection = next(
        (
            player
            for player in detections.players
            if player.track_id == carrier_id
        ),
        None,
    )
    if carrier_detection is None and fallback_carrier and detections.players:
        if detections.ball_pixel is not None:
            reference_pixel = detections.ball_pixel
        elif frame_size is not None:
            reference_pixel = (frame_size[0] // 2, frame_size[1] // 2)
        else:
            raise ValueError("frame_size is required for center-player fallback.")
        carrier_detection = min(
            detections.players,
            key=lambda player: math.dist(player.foot_pixel, reference_pixel),
        )
    if carrier_detection is None:
        return None

    inverse_homography = np.linalg.inv(homography)
    pixels = np.asarray(
        [player.foot_pixel for player in detections.players],
        dtype=np.float64,
    )
    pitch_positions = project_points(pixels, inverse_homography)
    if not np.isfinite(pitch_positions).all():
        raise ValueError("The inverse homography produced non-finite player coordinates.")

    player_states = {
        player.track_id: PlayerState(
            player_id=str(player.track_id),
            x=float(np.clip(position[0], 0.0, PITCH_LENGTH)),
            y=float(np.clip(position[1], 0.0, PITCH_WIDTH)),
        )
        for player, position in zip(detections.players, pitch_positions, strict=True)
    }
    carrier = player_states[carrier_detection.track_id]
    carrier_team_id = carrier_detection.team_id
    teammates = [
        player_states[player.track_id]
        for player in detections.players
        if player.team_id == carrier_team_id
        and player.track_id != carrier_detection.track_id
    ]
    defenders = [
        player_states[player.track_id]
        for player in detections.players
        if player.team_id != carrier_team_id
    ]
    return PossessionFrame(
        carrier=carrier,
        teammates=teammates,
        defenders=defenders,
        carrier_team_id=carrier_team_id,
    )


def _score_possession(
    possession: PossessionFrame,
    scorer_result: PassScorerResult,
    mode: TacticalMode,
) -> pd.DataFrame | None:
    if not possession.teammates:
        return None

    features = compute_pass_features(
        carrier=possession.carrier,
        teammates=possession.teammates,
        defenders=possession.defenders,
    )
    if features.empty:
        return None
    probabilities = predict_pass_probabilities(scorer_result.model, features)
    with_xt = attach_xt_features(possession.carrier, probabilities)
    return score_candidate_passes(with_xt, mode=mode)


def _nearest_defender_distance_m(possession: PossessionFrame) -> float | None:
    if not possession.defenders:
        return None
    return min(
        math.hypot(
            possession.carrier.x - defender.x,
            possession.carrier.y - defender.y,
        )
        for defender in possession.defenders
    )


def _frame_histogram(frame: np.ndarray) -> np.ndarray:
    sample = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv_frame = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv_frame],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256],
    )
    cv2.normalize(
        histogram,
        histogram,
        alpha=0,
        beta=1,
        norm_type=cv2.NORM_MINMAX,
    )
    return histogram


class PlayerTrackFilter:
    """Keep mature, on-pitch players on valid turf and suppress touchline officials."""

    def __init__(self) -> None:
        self._edge_frame_counts: dict[int, int] = {}
        self._participating_track_ids: set[int] = set()
        self._recent_detection_counts: dict[int, int] = {}

    def filter(
        self,
        frame: np.ndarray,
        detections: FrameDetections,
        homography: np.ndarray,
    ) -> tuple[FrameDetections, set[int]]:
        if not detections.is_tactical_frame:
            self.reset()
            return detections, set()
        if not detections.players:
            self._edge_frame_counts.clear()
            self._recent_detection_counts.clear()
            return detections, set()

        inverse_homography = np.linalg.inv(homography)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        player_pixels = np.asarray(
            [player.foot_pixel for player in detections.players],
            dtype=np.float64,
        )
        player_positions = project_points(player_pixels, inverse_homography)
        ball_position = None
        if detections.ball_pixel is not None:
            ball_position = project_points(
                np.asarray([detections.ball_pixel], dtype=np.float64),
                inverse_homography,
            )[0]

        updated_counts: dict[int, int] = {}
        recent_counts: dict[int, int] = {}
        retained_players: list[PlayerDetection] = []
        rejected_track_ids: set[int] = set()
        for player, position in zip(detections.players, player_positions, strict=True):
            if not self._inside_pitch_bounds(position) or not self._has_green_turf_support(
                hsv_frame,
                player,
            ):
                rejected_track_ids.add(player.track_id)
                continue

            recent_detections = self._recent_detection_counts.get(player.track_id, 0) + 1
            recent_counts[player.track_id] = recent_detections
            ball_distance = (
                math.dist(position, ball_position)
                if ball_position is not None
                else math.inf
            )
            participates = (
                player.track_id == detections.ball_carrier_id
                or ball_distance <= BALL_CONTEST_DISTANCE_METERS
            )
            if participates:
                self._participating_track_ids.add(player.track_id)

            near_touchline = (
                position[1] <= TOUCHLINE_MARGIN_METERS
                or position[1] >= PITCH_WIDTH - TOUCHLINE_MARGIN_METERS
            )
            non_participating_edge_track = (
                near_touchline
                and ball_distance >= TOUCHLINE_OFFICIAL_DISTANCE_METERS
                and player.track_id not in self._participating_track_ids
            )
            consecutive_edge_frames = (
                self._edge_frame_counts.get(player.track_id, 0) + 1
                if non_participating_edge_track
                else 0
            )
            updated_counts[player.track_id] = consecutive_edge_frames
            if consecutive_edge_frames >= TOUCHLINE_OFFICIAL_CONFIRMATION_FRAMES:
                rejected_track_ids.add(player.track_id)
                continue
            if recent_detections < MIN_TRACK_CONFIRMATION_FRAMES:
                rejected_track_ids.add(player.track_id)
                continue
            retained_players.append(player)

        self._edge_frame_counts = updated_counts
        self._recent_detection_counts = recent_counts
        return replace(detections, players=retained_players), rejected_track_ids

    @staticmethod
    def _inside_pitch_bounds(position: np.ndarray) -> bool:
        return (
            MIN_PITCH_X_METERS <= position[0] <= MAX_PITCH_X_METERS
            and MIN_PITCH_Y_METERS <= position[1] <= MAX_PITCH_Y_METERS
        )

    @staticmethod
    def _has_green_turf_support(
        hsv_frame: np.ndarray,
        player: PlayerDetection,
    ) -> bool:
        frame_height, frame_width = hsv_frame.shape[:2]
        foot_x, foot_y = player.foot_pixel
        regions = [
            hsv_frame[
                max(0, foot_y + 1):min(frame_height, foot_y + 15),
                max(0, foot_x - 12):min(frame_width, foot_x + 13),
            ]
        ]
        if player.box is not None:
            x1, y1, x2, y2 = player.box
            torso_bottom = min(frame_height, y1 + int((y2 - y1) * 0.72))
            lower_body_bottom = min(frame_height, y2)
            regions.extend(
                (
                    hsv_frame[
                        torso_bottom:lower_body_bottom,
                        max(0, x1 - 8):max(0, x1),
                    ],
                    hsv_frame[
                        torso_bottom:lower_body_bottom,
                        min(frame_width, x2):min(frame_width, x2 + 8),
                    ],
                )
            )

        green_pixels = 0
        total_pixels = 0
        for region in regions:
            if region.size == 0:
                continue
            green_mask = (
                (region[:, :, 0] >= GREEN_HUE_MIN)
                & (region[:, :, 0] <= GREEN_HUE_MAX)
                & (region[:, :, 1] >= GREEN_SATURATION_MIN)
                & (region[:, :, 2] >= GREEN_VALUE_MIN)
            )
            green_pixels += int(np.count_nonzero(green_mask))
            total_pixels += int(green_mask.size)
        return (
            total_pixels > 0
            and green_pixels / total_pixels >= MIN_GREEN_TURF_RATIO
        )

    def reset(self) -> None:
        self._edge_frame_counts.clear()
        self._participating_track_ids.clear()
        self._recent_detection_counts.clear()


def _write_pass_scores(
    score_file: TextIO,
    possession_id: int,
    frame_index: int,
    possession: PossessionFrame,
    scores: pd.DataFrame,
    mode: TacticalMode,
) -> None:
    writer = csv.writer(score_file)
    for row in scores.itertuples(index=False):
        writer.writerow(
            (
                possession_id,
                frame_index,
                possession.carrier.player_id,
                row.player_id,
                possession.carrier_team_id,
                float(row.p_complete),
                float(row.expected_xt_gain),
                float(row.pass_score),
                mode,
            )
        )


def _retain_top_clip(
    top_clips: list[tuple[float, int]],
    score: float,
    frame_index: int,
    fps: float,
    clip_limit: int = 3,
) -> None:
    minimum_frame_gap = int(round(4.0 * fps))
    for index, (existing_score, existing_frame) in enumerate(top_clips):
        if abs(frame_index - existing_frame) < minimum_frame_gap:
            if score > existing_score:
                top_clips[index] = (score, frame_index)
            return

    if len(top_clips) < clip_limit:
        top_clips.append((score, frame_index))
        return

    lowest_index = min(range(len(top_clips)), key=lambda index: top_clips[index][0])
    if score > top_clips[lowest_index][0]:
        top_clips[lowest_index] = (score, frame_index)


def _export_top_clips(
    input_video_path: str | Path,
    output_video_path: Path,
    top_clips: list[tuple[float, int]],
    fps: float,
    width: int,
    height: int,
    start_frame: int,
    end_frame: int,
) -> list[Path]:
    if not top_clips:
        return []

    clip_directory = output_video_path.parent / f"{output_video_path.stem}_top_clips"
    clip_directory.mkdir(parents=True, exist_ok=True)
    clip_radius = max(1, int(round(2.0 * fps)))
    exported_paths: list[Path] = []
    selected_clips = sorted(top_clips, key=lambda clip: clip[0], reverse=True)

    for clip_number, (score, center_frame) in enumerate(selected_clips, start=1):
        clip_start = max(start_frame, center_frame - clip_radius)
        clip_end = min(end_frame, center_frame + clip_radius)
        clip_path = clip_directory / f"top_clip_{clip_number:02d}_{score:.2f}.mp4"
        capture = cv2.VideoCapture(str(input_video_path))
        if not capture.isOpened():
            capture.release()
            raise FileNotFoundError(f"Could not reopen input video: {input_video_path}")

        writer: cv2.VideoWriter | None = None
        try:
            if clip_start > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, clip_start):
                raise ValueError(f"Could not seek input video to frame {clip_start}.")
            writer = cv2.VideoWriter(
                str(clip_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise OSError(f"Could not open output clip: {clip_path}")

            for _ in range(clip_end - clip_start + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(frame)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        exported_paths.append(clip_path)

    return exported_paths


def run_overlay_pipeline(
    input_video_path: str | Path,
    output_video_path: str | Path,
    calibration_path: str | Path,
    mode: TacticalMode = "balanced",
    top_k: int = 4,
    possession_provider: PossessionProvider | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    stride: int = 1,
    device: Device = "cpu",
    export_top_clips: bool = False,
    fallback_carrier: bool = False,
) -> int:
    """Stream, score, and annotate tactical video frames with bounded memory use."""
    if start_sec < 0:
        raise ValueError("start_sec cannot be negative.")
    if duration_sec is not None and duration_sec <= 0:
        raise ValueError("duration_sec must be greater than 0.")
    if stride < 1:
        raise ValueError("stride must be at least 1.")
    if device not in ("mps", "cuda", "cpu"):
        raise ValueError("device must be one of: 'mps', 'cuda', or 'cpu'.")

    pitch_pts, image_pts = load_calibration_keypoints(calibration_path)
    base_homography = compute_homography(pitch_pts, image_pts)
    keyframes = load_calibration_keyframes(calibration_path)
    homography_smoother = HomographySmoother(base_homography)

    dataset = generate_synthetic_passes(n_samples=4000, random_state=42)
    scorer_result = train_pass_scorer(dataset, test_size=0.25, random_state=42)
    detector = (
        DetectorTracker(device=device)
        if possession_provider is None
        else None
    )

    capture = cv2.VideoCapture(str(input_video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video_path}")

    reported_fps = capture.get(cv2.CAP_PROP_FPS)
    fps = reported_fps if np.isfinite(reported_fps) and reported_fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_frame = int(round(start_sec * fps))
    duration_frames = (
        None
        if duration_sec is None
        else max(1, int(round(duration_sec * fps)))
    )

    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    score_path = output_path.with_name(f"{output_path.stem}_pass_scores.csv")
    writer: cv2.VideoWriter | None = None
    top_clips: list[tuple[float, int]] = []
    frames_written = 0
    frames_analyzed = 0
    active_possession_key: tuple[int, str] | None = None
    possession_id = 0
    last_tactical_frame = True
    coordinate_smoother = PixelCoordinateSmoother()
    pass_target_stabilizer = PassTargetStabilizer(holdover_frames=3)
    player_track_filter = PlayerTrackFilter()
    previous_frame_histogram: np.ndarray | None = None
    active_possession: PossessionFrame | None = None
    active_scores: pd.DataFrame | None = None
    active_carrier_track_id: int | None = None
    active_player_detections: tuple[PlayerDetection, ...] = ()
    try:
        if width <= 0 or height <= 0:
            raise ValueError("Input video does not report valid frame dimensions.")
        if start_frame > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise ValueError(f"Could not seek input video to frame {start_frame}.")

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise OSError(f"Could not open output video: {output_path}")

        with score_path.open("w", newline="", encoding="utf-8") as score_file:
            csv.writer(score_file).writerow(
                (
                    "possession_id",
                    "frame_index",
                    "carrier_id",
                    "teammate_id",
                    "team_id",
                    "p_complete",
                    "expected_xt_gain",
                    "pass_score",
                    "tactical_mode",
                )
            )
            while duration_frames is None or frames_written < duration_frames:
                ok, frame = capture.read()
                if not ok:
                    break

                frame_index = start_frame + frames_written
                should_process = frames_written % stride == 0
                if should_process:
                    frames_analyzed += 1
                current_frame_histogram = _frame_histogram(frame)
                frame_correlation = (
                    cv2.compareHist(
                        previous_frame_histogram,
                        current_frame_histogram,
                        cv2.HISTCMP_CORREL,
                    )
                    if previous_frame_histogram is not None
                    else None
                )
                previous_frame_histogram = current_frame_histogram
                if (
                    not should_process
                    and last_tactical_frame
                    and frame_correlation is not None
                    and frame_correlation < FRAME_HISTOGRAM_CORRELATION_THRESHOLD
                ):
                    last_tactical_frame = False
                    active_possession = None
                    active_scores = None
                    active_carrier_track_id = None
                    active_player_detections = ()
                    active_possession_key = None
                    player_track_filter.reset()
                fallback_homography = calibration_homography_for_frame(
                    frame_index,
                    keyframes,
                    base_homography,
                )
                possession: PossessionFrame | None = None
                scores: pd.DataFrame | None = None
                detections: FrameDetections | None = None
                rejected_track_ids: set[int] = set()
                if should_process:
                    if detector is not None:
                        detections = detector.process_frame(frame, frame_index)
                        last_tactical_frame = detections.is_tactical_frame
                        previous_possession_id = possession_id
                        homography = homography_smoother.update(
                            is_tactical_frame=last_tactical_frame,
                            fallback_homography=fallback_homography,
                        )
                        detections, rejected_track_ids = player_track_filter.filter(
                            frame,
                            detections,
                            homography,
                        )
                        possession = _detection_to_possession(
                            detections,
                            homography,
                            fallback_carrier=fallback_carrier,
                            frame_size=(frame.shape[1], frame.shape[0]),
                        )
                        if detections.possession_id is not None:
                            possession_id = detections.possession_id
                            if possession_id != previous_possession_id:
                                active_scores = None
                                pass_target_stabilizer.reset()
                            if possession is not None:
                                active_possession_key = (
                                    possession.carrier_team_id,
                                    possession.carrier.player_id,
                                )
                        elif possession is not None:
                            possession_key = (
                                possession.carrier_team_id,
                                possession.carrier.player_id,
                            )
                            if possession_key != active_possession_key:
                                possession_id += 1
                                active_scores = None
                                pass_target_stabilizer.reset()
                            active_possession_key = possession_key
                        else:
                            active_possession_key = None
                        if possession is not None and last_tactical_frame:
                            active_possession = possession
                            active_player_detections = tuple(detections.players)
                            active_carrier_track_id = next(
                                (
                                    player.track_id
                                    for player in detections.players
                                    if str(player.track_id) == possession.carrier.player_id
                                ),
                                detections.ball_carrier_id,
                            )
                        elif (
                            last_tactical_frame
                            and detections.possession_id is not None
                            and detections.possession_id == previous_possession_id
                            and detections.ball_carrier_id not in rejected_track_ids
                            and active_possession is not None
                        ):
                            possession = active_possession
                            active_player_detections = tuple(detections.players)
                        else:
                            active_possession = None
                            active_scores = None
                            active_carrier_track_id = None
                            active_player_detections = tuple(detections.players)
                    else:
                        possession = possession_provider.get_possession(frame_index, frame)
                        last_tactical_frame = (
                            possession is not None and possession.is_tactical_frame
                        )
                        homography = homography_smoother.update(
                            is_tactical_frame=last_tactical_frame,
                            fallback_homography=fallback_homography,
                        )
                        if possession is not None and last_tactical_frame:
                            possession_key = (
                                possession.carrier_team_id,
                                possession.carrier.player_id,
                            )
                            if possession_key != active_possession_key:
                                possession_id += 1
                                active_scores = None
                                pass_target_stabilizer.reset()
                            active_possession_key = possession_key
                            active_possession = possession
                            active_carrier_track_id = None
                            active_player_detections = ()
                        else:
                            active_possession_key = None
                            active_possession = None
                            active_scores = None
                            active_carrier_track_id = None
                            active_player_detections = ()
                else:
                    homography = homography_smoother.update(
                        is_tactical_frame=last_tactical_frame,
                        fallback_homography=fallback_homography,
                    )

                if not last_tactical_frame:
                    coordinate_smoother.reset()
                    pass_target_stabilizer.reset()

                if possession is not None and last_tactical_frame:
                    scores = _score_possession(possession, scorer_result, mode)
                if should_process:
                    stabilized_scores = pass_target_stabilizer.update(
                        scores if scores is not None else pd.DataFrame(),
                        top_k,
                    )
                    active_scores = (
                        stabilized_scores
                        if not stabilized_scores.empty
                        else None
                    )

                if scores is not None and possession is not None:
                    _write_pass_scores(
                        score_file,
                        possession_id,
                        frame_index,
                        possession,
                        scores,
                        mode,
                    )
                    _retain_top_clip(
                        top_clips,
                        float(scores["pass_score"].max()),
                        frame_index,
                        fps,
                    )

                if last_tactical_frame:
                    overlay_possession = possession or active_possession
                    overlay_scores = active_scores
                    overlay_carrier = (
                        overlay_possession.carrier
                        if overlay_possession is not None
                        else None
                    )
                    carrier_track_id = active_carrier_track_id
                    if detections is not None and detections.ball_carrier_id is not None:
                        carrier_track_id = detections.ball_carrier_id
                    annotated = draw_pass_overlay(
                        frame=frame,
                        carrier=overlay_carrier,
                        scored_candidates=(
                            overlay_scores
                            if overlay_scores is not None
                            else pd.DataFrame()
                        ),
                        homography=homography,
                        top_k=top_k,
                        players=(
                            detections.players
                            if detections is not None
                            else active_player_detections
                        ),
                        ball_carrier_id=carrier_track_id,
                        nearest_defender_distance_m=(
                            _nearest_defender_distance_m(overlay_possession)
                            if overlay_possession is not None
                            else None
                        ),
                        tactical_mode=mode,
                        possession_id=(
                            detections.possession_id
                            if detections is not None
                            and detections.possession_id is not None
                            else possession_id
                            if overlay_possession is not None
                            else None
                        ),
                        coordinate_smoother=coordinate_smoother,
                    )
                else:
                    annotated = frame

                writer.write(annotated)
                frames_written += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if export_top_clips and frames_written:
        _export_top_clips(
            input_video_path=input_video_path,
            output_video_path=output_path,
            top_clips=top_clips,
            fps=fps,
            width=width,
            height=height,
            start_frame=start_frame,
            end_frame=start_frame + frames_written - 1,
        )

    summary_path = output_path.with_name(f"{output_path.stem}_summary.png")
    pass_scores = pd.read_csv(score_path)
    summary = generate_clip_summary(
        pass_scores,
        fps,
        summary_path,
        total_frames_analyzed=frames_analyzed,
    )
    print_clip_summary(summary)
    return frames_written


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the video overlay pipeline."""
    parser = argparse.ArgumentParser(
        description="Render xpass-line candidate pass overlays onto match video."
    )
    parser.add_argument("--input-video", required=True, help="Path to input match video.")
    parser.add_argument("--output-video", required=True, help="Path to output annotated video.")
    parser.add_argument(
        "--calibration",
        required=True,
        help="Path to JSON calibration with base points and optional frame-indexed keyframes.",
    )
    parser.add_argument(
        "--mode",
        choices=("attacking", "balanced", "control"),
        default="balanced",
        help="Tactical mode weighting retention vs progressive threat.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top candidate passes to draw per frame.",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.0,
        help="Starting offset in seconds.",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        help="Optional processing duration in seconds.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Run detection and scoring on every Nth frame while writing all frames.",
    )
    parser.add_argument(
        "--device",
        choices=("mps", "cuda", "cpu"),
        default="cpu",
        help="Inference device for YOLO tracking.",
    )
    parser.add_argument(
        "--export-top-clips",
        action="store_true",
        help="Export up to three non-overlapping four-second clips with the highest pass scores.",
    )
    parser.add_argument(
        "--fallback-carrier",
        action="store_true",
        help="For testing, use the visible player nearest the ball or frame center if no carrier is detected.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for the xpass-line video overlay pipeline."""
    args = parse_args()
    processed_frames = run_overlay_pipeline(
        input_video_path=args.input_video,
        output_video_path=args.output_video,
        calibration_path=args.calibration,
        mode=args.mode,
        top_k=args.top_k,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        stride=args.stride,
        device=args.device,
        export_top_clips=args.export_top_clips,
        fallback_carrier=args.fallback_carrier,
    )
    print(f"Processed {processed_frames} frames -> {args.output_video}")


if __name__ == "__main__":
    main()
