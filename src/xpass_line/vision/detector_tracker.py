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


@dataclass(frozen=True)
class PlayerDetection:
    """Tracked player location and per-frame team assignment."""

    track_id: int
    foot_pixel: tuple[int, int]
    team_id: int


@dataclass(frozen=True)
class FrameDetections:
    """Player, ball, possession, and tactical-frame data for one sampled frame."""

    frame_index: int
    players: list[PlayerDetection]
    ball_pixel: tuple[int, int] | None
    ball_carrier_id: int | None
    is_tactical_frame: bool


@dataclass(frozen=True)
class _TrackedPlayer:
    track_id: int
    box: tuple[int, int, int, int]
    foot_pixel: tuple[int, int]


class DetectorTracker:
    """Run YOLO detection and ByteTrack tracking over sampled soccer video frames."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        device: Device = "cpu",
        stride: int = 1,
        min_visible_players: int = 8,
        histogram_correlation_threshold: float = 0.5,
        carrier_distance_threshold_px: float = 40.0,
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

        self.device = device
        self.stride = stride
        self.min_visible_players = min_visible_players
        self.histogram_correlation_threshold = histogram_correlation_threshold
        self.carrier_distance_threshold_px = carrier_distance_threshold_px
        self.model = YOLO(model_path)
        self._class_ids = self._find_detection_classes(self.model.names)
        self._previous_histogram: np.ndarray | None = None

    def track_video(self, video_path: str | Path) -> list[FrameDetections]:
        """Track players and the ball on every stride-th frame of a video."""
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open input video: {video_path}")

        self._previous_histogram = None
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

    def _track_frame(self, frame: np.ndarray, frame_index: int) -> FrameDetections:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("Each frame must be a non-empty three-channel image.")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            device=self.device,
            classes=list(self._class_ids.values()),
            verbose=False,
        )
        players, visible_player_count, ball_pixel = self._extract_detections(results[0])
        tracked_players = self._assign_teams(frame, players)
        carrier_id = self._find_ball_carrier(tracked_players, ball_pixel)
        histogram_correlation = self._compare_histogram(frame)
        is_tactical_frame = (
            visible_player_count >= self.min_visible_players
            and (
                histogram_correlation is None
                or histogram_correlation >= self.histogram_correlation_threshold
            )
        )
        return FrameDetections(
            frame_index=frame_index,
            players=tracked_players,
            ball_pixel=ball_pixel,
            ball_carrier_id=carrier_id,
            is_tactical_frame=is_tactical_frame,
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
                ball_candidates.append(
                    (
                        float(confidence),
                        (int(round((x1 + x2) / 2)), int(round((y1 + y2) / 2))),
                    )
                )

        ball_pixel = max(ball_candidates, key=lambda item: item[0])[1] if ball_candidates else None
        return tracked_players, visible_player_count, ball_pixel

    def _assign_teams(
        self,
        frame: np.ndarray,
        players: list[_TrackedPlayer],
    ) -> list[PlayerDetection]:
        if not players:
            return []

        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        colors = [
            self._jersey_color(player.box, lab_frame, hsv_frame)
            for player in players
        ]
        if len(colors) < 2:
            team_ids = [0] * len(colors)
        else:
            clusterer = KMeans(n_clusters=2, n_init=10, random_state=0)
            cluster_labels = clusterer.fit_predict(np.asarray(colors, dtype=np.float64))
            ordered_clusters = sorted(
                range(2),
                key=lambda cluster_id: tuple(
                    float(channel)
                    for channel in clusterer.cluster_centers_[cluster_id]
                ),
            )
            team_by_cluster = {
                cluster_id: team_id
                for team_id, cluster_id in enumerate(ordered_clusters)
            }
            team_ids = [team_by_cluster[int(label)] for label in cluster_labels]

        return [
            PlayerDetection(
                track_id=player.track_id,
                foot_pixel=player.foot_pixel,
                team_id=team_id,
            )
            for player, team_id in zip(players, team_ids, strict=True)
        ]

    @staticmethod
    def _jersey_color(
        box: tuple[int, int, int, int],
        lab_frame: np.ndarray,
        hsv_frame: np.ndarray,
    ) -> tuple[float, float, float]:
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
            return 0.0, 0.0, 0.0

        saturated_pixels = (hsv_crop[:, :, 1] >= 35) & (hsv_crop[:, :, 2] >= 30)
        selected_pixels = lab_crop[saturated_pixels]
        if selected_pixels.size == 0:
            selected_pixels = lab_crop.reshape(-1, 3)
        color = np.median(selected_pixels, axis=0)
        return float(color[0]), float(color[1]), float(color[2])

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
