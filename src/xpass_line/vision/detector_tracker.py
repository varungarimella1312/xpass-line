from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from sklearn.cluster import KMeans
from ultralytics import YOLO
from ultralytics.engine.results import Results


Device = Literal["mps", "cuda", "cpu"]
PLAYER_CONFIDENCE_THRESHOLD = 0.25
MAX_TEAM_COLOR_DISTANCE_LAB = 48.0
MAX_LOW_SATURATION_COLOR_DISTANCE_LAB = 44.0
MAX_NEUTRAL_COLOR_DISTANCE_LAB = 40.0
LOW_SATURATION_THRESHOLD = 45.0
EXTREME_VALUE_DARK_THRESHOLD = 75.0
EXTREME_VALUE_LIGHT_THRESHOLD = 190.0
MAX_BALL_HOLDOVER_FRAMES = 8
CARRIER_SWITCH_CONFIRMATION_FRAMES = 3
MAX_CARRIER_HOLDOVER_FRAMES = 15
DEFAULT_CARRIER_DISTANCE_THRESHOLD_PX = 90.0


@dataclass(frozen=True)
class PlayerDetection:
    """Tracked player location and per-frame team assignment."""

    track_id: int
    foot_pixel: tuple[int, int]
    team_id: int
    box: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class FrameDetections:
    """Player, ball, possession, and tactical-frame data for one sampled frame."""

    frame_index: int
    players: list[PlayerDetection]
    ball_pixel: tuple[int, int] | None
    ball_carrier_id: int | None
    is_tactical_frame: bool
    ball_is_held: bool = False
    possession_id: int | None = None


@dataclass(frozen=True)
class _TrackedPlayer:
    track_id: int
    box: tuple[int, int, int, int]
    foot_pixel: tuple[int, int]


@dataclass(frozen=True)
class _JerseyColor:
    lab: tuple[float, float, float]
    saturation: float
    value: float


class DetectorTracker:
    """Run YOLO detection and ByteTrack tracking over sampled soccer video frames."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: Device = "cpu",
        stride: int = 1,
        min_visible_players: int = 8,
        histogram_correlation_threshold: float = 0.5,
        carrier_distance_threshold_px: float = DEFAULT_CARRIER_DISTANCE_THRESHOLD_PX,
        ball_confidence_threshold: float = 0.08,
        imgsz: int = 1280,
        ball_holdover_frames: int = MAX_BALL_HOLDOVER_FRAMES,
    ) -> None:
        if device not in ("mps", "cuda", "cpu"):
            raise ValueError("device must be one of: 'mps', 'cuda', or 'cpu'.")
        if stride < 1:
            raise ValueError("stride must be at least 1.")
        if min_visible_players < 1:
            raise ValueError("min_visible_players must be at least 1.")
        if not -1.0 <= histogram_correlation_threshold <= 1.0:
            raise ValueError("histogram_correlation_threshold must be between -1 and 1.")
        if carrier_distance_threshold_px < 0:
            raise ValueError("carrier_distance_threshold_px cannot be negative.")
        if not 0.0 <= ball_confidence_threshold <= 1.0:
            raise ValueError("ball_confidence_threshold must be between 0 and 1.")
        if imgsz < 1:
            raise ValueError("imgsz must be at least 1.")
        if not 0 <= ball_holdover_frames <= MAX_BALL_HOLDOVER_FRAMES:
            raise ValueError(
                f"ball_holdover_frames must be between 0 and {MAX_BALL_HOLDOVER_FRAMES}."
            )

        self.device = device
        self.stride = stride
        self.min_visible_players = min_visible_players
        self.histogram_correlation_threshold = histogram_correlation_threshold
        self.carrier_distance_threshold_px = carrier_distance_threshold_px
        self.ball_confidence_threshold = ball_confidence_threshold
        self.imgsz = imgsz
        self.ball_holdover_frames = ball_holdover_frames
        self.model = YOLO(model_path)
        self._class_ids = self._find_detection_classes(self.model.names)
        self._previous_histogram: np.ndarray | None = None
        self._last_ball_pixel: tuple[int, int] | None = None
        self._last_ball_carrier_id: int | None = None
        self._ball_holdover_age = 0
        self._team_color_centroids: np.ndarray | None = None
        self._track_team_ids: dict[int, int] = {}
        self._current_carrier_id: int | None = None
        self._pending_carrier_id: int | None = None
        self._pending_carrier_frames = 0
        self._carrier_missing_frames = 0
        self._possession_id = 0

    def track_video(self, video_path: str | Path) -> list[FrameDetections]:
        """Track players and the ball on every stride-th frame of a video."""
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open input video: {video_path}")

        self._previous_histogram = None
        self._reset_ball_holdover()
        self._reset_team_classification()
        self._reset_carrier_stability()
        self._possession_id = 0
        detections: list[FrameDetections] = []
        frame_index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index % self.stride == 0:
                    detections.append(self._track_frame(frame, frame_index))
                frame_index += 1
        finally:
            capture.release()

        return detections

    def process_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        """Track one caller-selected frame while retaining ByteTrack state."""
        return self._track_frame(frame, frame_index)

    def _track_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("Each frame must be a non-empty three-channel image.")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            imgsz=self.imgsz,
            conf=min(PLAYER_CONFIDENCE_THRESHOLD, self.ball_confidence_threshold),
            classes=list(self._class_ids.values()),
            verbose=False,
        )
        players, visible_player_count, detected_ball_pixel = self._extract_detections(
            results[0]
        )
        histogram_correlation = self._compare_histogram(frame)
        tactical_candidate = (
            visible_player_count >= self.min_visible_players
            and (
                histogram_correlation is None
                or histogram_correlation >= self.histogram_correlation_threshold
            )
        )
        tracked_players = self._assign_teams(frame, players, tactical_candidate)
        is_tactical_frame = (
            tactical_candidate
            and len(tracked_players) >= self.min_visible_players
        )
        if tactical_candidate and not is_tactical_frame:
            self._reset_team_classification()
            tracked_players = []
        detected_carrier_id = self._find_ball_carrier(
            tracked_players,
            detected_ball_pixel,
        )
        ball_pixel, detected_carrier_id, ball_is_held = self._apply_ball_holdover(
            detected_ball_pixel,
            detected_carrier_id,
            is_tactical_frame,
        )
        carrier_id, possession_id = self._stabilize_carrier(
            detected_carrier_id,
            ball_is_held,
            is_tactical_frame,
        )
        return FrameDetections(
            frame_index=frame_index,
            players=tracked_players,
            ball_pixel=ball_pixel,
            ball_carrier_id=carrier_id,
            is_tactical_frame=is_tactical_frame,
            ball_is_held=ball_is_held,
            possession_id=possession_id,
        )

    def _extract_detections(
        self,
        result: Results,
    ) -> tuple[list[_TrackedPlayer], int, tuple[int, int] | None]:
        boxes = result.boxes
        coordinates = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confidences = boxes.conf.cpu().numpy()
        track_ids = boxes.id
        track_values = (
            track_ids.cpu().numpy().astype(int)
            if track_ids is not None
            else np.full(class_ids.shape, -1, dtype=int)
        )
        name_by_id = {class_id: name for name, class_id in self._class_ids.items()}
        tracked_players: list[_TrackedPlayer] = []
        visible_player_count = 0
        ball_candidates: list[tuple[float, tuple[int, int]]] = []

        for box, class_id, confidence, track_id in zip(
            coordinates,
            class_ids,
            confidences,
            track_values,
            strict=True,
        ):
            class_name = name_by_id.get(int(class_id))
            x1, y1, x2, y2 = (int(round(float(value))) for value in box)
            if class_name == "person":
                if confidence < PLAYER_CONFIDENCE_THRESHOLD:
                    continue
                visible_player_count += 1
                if track_id >= 0:
                    tracked_players.append(
                        _TrackedPlayer(
                            track_id=int(track_id),
                            box=(x1, y1, x2, y2),
                            foot_pixel=(int(round((x1 + x2) / 2)), y2),
                        )
                    )
            elif class_name == "ball":
                if confidence < self.ball_confidence_threshold:
                    continue
                ball_candidates.append(
                    (
                        float(confidence),
                        (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))),
                    )
                )

        ball_pixel = max(ball_candidates, key=lambda item: item[0])[1] if ball_candidates else None
        return tracked_players, visible_player_count, ball_pixel

    def _apply_ball_holdover(
        self,
        detected_ball_pixel: tuple[int, int] | None,
        detected_carrier_id: int | None,
        is_tactical_frame: bool,
    ) -> tuple[tuple[int, int] | None, int | None, bool]:
        if not is_tactical_frame:
            self._reset_ball_holdover()
            return None, None, False

        if detected_ball_pixel is not None:
            self._last_ball_pixel = detected_ball_pixel
            self._last_ball_carrier_id = detected_carrier_id
            self._ball_holdover_age = 0
            return detected_ball_pixel, detected_carrier_id, False

        self._ball_holdover_age += 1
        if self._last_ball_pixel is not None and self._ball_holdover_age <= self.ball_holdover_frames:
            return self._last_ball_pixel, self._last_ball_carrier_id, True

        self._reset_ball_holdover()
        return None, None, False

    def _reset_ball_holdover(self) -> None:
        self._last_ball_pixel = None
        self._last_ball_carrier_id = None
        self._ball_holdover_age = 0

    def _stabilize_carrier(
        self,
        observed_carrier_id: int | None,
        ball_is_held: bool,
        is_tactical_frame: bool,
    ) -> tuple[int | None, int | None]:
        if not is_tactical_frame:
            self._reset_carrier_stability()
            return None, None

        if ball_is_held or observed_carrier_id is None:
            self._pending_carrier_id = None
            self._pending_carrier_frames = 0
            if self._current_carrier_id is None:
                return None, None
            self._carrier_missing_frames += 1
            if self._carrier_missing_frames <= MAX_CARRIER_HOLDOVER_FRAMES:
                return self._current_carrier_id, self._possession_id
            self._reset_carrier_stability()
            return None, None

        self._carrier_missing_frames = 0
        if self._current_carrier_id is None:
            self._current_carrier_id = observed_carrier_id
            self._possession_id += 1
            return self._current_carrier_id, self._possession_id

        if observed_carrier_id == self._current_carrier_id:
            self._pending_carrier_id = None
            self._pending_carrier_frames = 0
            return self._current_carrier_id, self._possession_id

        if observed_carrier_id == self._pending_carrier_id:
            self._pending_carrier_frames += 1
        else:
            self._pending_carrier_id = observed_carrier_id
            self._pending_carrier_frames = 1

        if self._pending_carrier_frames >= CARRIER_SWITCH_CONFIRMATION_FRAMES:
            self._current_carrier_id = observed_carrier_id
            self._pending_carrier_id = None
            self._pending_carrier_frames = 0
            self._possession_id += 1
        return self._current_carrier_id, self._possession_id

    def _reset_carrier_stability(self) -> None:
        self._current_carrier_id = None
        self._pending_carrier_id = None
        self._pending_carrier_frames = 0
        self._carrier_missing_frames = 0

    def _assign_teams(
        self,
        frame: np.ndarray,
        players: list[_TrackedPlayer],
        is_tactical_frame: bool,
    ) -> list[PlayerDetection]:
        if not is_tactical_frame:
            self._reset_team_classification()
            return []
        if not players:
            return []

        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        jersey_colors = [
            self._jersey_color(player.box, lab_frame, hsv_frame)
            for player in players
        ]
        color_array = np.asarray(
            [color.lab for color in jersey_colors],
            dtype=np.float64,
        )
        if self._team_color_centroids is None and np.unique(color_array, axis=0).shape[0] >= 2:
            self._team_color_centroids = self._cluster_team_centroids(color_array)
        if self._team_color_centroids is None:
            return []

        distances = np.linalg.norm(
            color_array[:, None, :] - self._team_color_centroids[None, :, :],
            axis=2,
        )
        assigned_players: list[PlayerDetection] = []
        for player, jersey_color, player_distances in zip(
            players,
            jersey_colors,
            distances,
            strict=True,
        ):
            nearest_team_id = int(np.argmin(player_distances))
            stable_team_id = self._track_team_ids.get(player.track_id)
            team_id = nearest_team_id if stable_team_id is None else stable_team_id
            color_distance_limit = MAX_TEAM_COLOR_DISTANCE_LAB
            if jersey_color.saturation < LOW_SATURATION_THRESHOLD:
                color_distance_limit = MAX_LOW_SATURATION_COLOR_DISTANCE_LAB
                if (
                    jersey_color.value <= EXTREME_VALUE_DARK_THRESHOLD
                    or jersey_color.value >= EXTREME_VALUE_LIGHT_THRESHOLD
                ):
                    color_distance_limit = MAX_NEUTRAL_COLOR_DISTANCE_LAB
            if player_distances[team_id] > color_distance_limit:
                continue
            self._track_team_ids[player.track_id] = team_id
            assigned_players.append(
                PlayerDetection(
                    track_id=player.track_id,
                    foot_pixel=player.foot_pixel,
                    team_id=team_id,
                    box=player.box,
                )
            )
        return assigned_players

    def _reset_team_classification(self) -> None:
        self._team_color_centroids = None
        self._track_team_ids.clear()

    @staticmethod
    def _cluster_team_centroids(colors: np.ndarray) -> np.ndarray | None:
        clusterer = KMeans(n_clusters=2, n_init=10, random_state=0)
        clusterer.fit(colors)
        minimum_support = max(2, math.ceil(len(colors) * 0.15))
        cluster_sizes = np.bincount(clusterer.labels_, minlength=2)
        if np.any(cluster_sizes < minimum_support):
            return None
        centroids = clusterer.cluster_centers_
        if np.unique(centroids, axis=0).shape[0] < 2:
            return None
        order = sorted(
            range(2),
            key=lambda index: tuple(float(channel) for channel in centroids[index]),
        )
        return centroids[order]

    @staticmethod
    def _jersey_color(
        box: tuple[int, int, int, int],
        lab_frame: np.ndarray,
        hsv_frame: np.ndarray,
    ) -> _JerseyColor:
        image_height, image_width = lab_frame.shape[:2]
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        left = max(0, min(image_width, x1 + int(width * 0.2)))
        right = max(0, min(image_width, x1 + int(width * 0.8)))
        top = max(0, min(image_height, y1 + int(height * 0.15)))
        bottom = max(0, min(image_height, y1 + int(height * 0.55)))
        lab_crop = lab_frame[top:bottom, left:right]
        hsv_crop = hsv_frame[top:bottom, left:right]
        if lab_crop.size == 0:
            return _JerseyColor((0.0, 0.0, 0.0), 0.0, 0.0)

        saturated_pixels = (hsv_crop[:, :, 1] >= 35) & (hsv_crop[:, :, 2] >= 30)
        selected_pixels = lab_crop[saturated_pixels]
        if selected_pixels.size == 0:
            selected_pixels = lab_crop.reshape(-1, 3)
        color = np.median(selected_pixels, axis=0)
        return _JerseyColor(
            lab=(
                float(color[0]),
                float(color[1]),
                float(color[2]),
            ),
            saturation=float(np.median(hsv_crop[:, :, 1])),
            value=float(np.median(hsv_crop[:, :, 2])),
        )

    def _compare_histogram(self, frame: np.ndarray) -> float | None:
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist(
            [hsv_frame],
            [0, 1],
            None,
            [50, 60],
            [0, 180, 0, 256],
        )
        cv2.normalize(histogram, histogram, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        previous_histogram = self._previous_histogram
        self._previous_histogram = histogram
        if previous_histogram is None:
            return None
        return float(cv2.compareHist(previous_histogram, histogram, cv2.HISTCMP_CORREL))

    def _find_ball_carrier(
        self,
        players: list[PlayerDetection],
        ball_pixel: tuple[int, int] | None,
    ) -> int | None:
        if ball_pixel is None or not players:
            return None

        nearest = min(
            players,
            key=lambda player: math.dist(player.foot_pixel, ball_pixel),
        )
        if math.dist(nearest.foot_pixel, ball_pixel) <= self.carrier_distance_threshold_px:
            return nearest.track_id
        return None

    @staticmethod
    def _find_detection_classes(names: dict[int, str] | list[str]) -> dict[str, int]:
        class_names = names.items() if isinstance(names, dict) else enumerate(names)
        selected: dict[str, int] = {}
        for class_id, name in class_names:
            normalized_name = name.lower().strip()
            if normalized_name in ("person", "player"):
                selected["person"] = int(class_id)
            elif normalized_name in ("ball", "sports ball"):
                selected["ball"] = int(class_id)
        if "person" not in selected or "ball" not in selected:
            raise ValueError(
                "The YOLO model must define both a person/player class and a ball/sports ball class."
            )
        return selected
