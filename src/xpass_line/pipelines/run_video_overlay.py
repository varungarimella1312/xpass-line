import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from xpass_line.features.pass_features import PlayerState, compute_pass_features
from xpass_line.models.pass_scorer import (
    TacticalMode,
    generate_synthetic_passes,
    predict_pass_probabilities,
    score_candidate_passes,
    train_pass_scorer,
)
from xpass_line.pitch.expected_threat import attach_xt_features
from xpass_line.vision.homography import compute_homography, load_calibration_keypoints
from xpass_line.viz.video_overlay import draw_pass_overlay


@dataclass(frozen=True)
class PossessionFrame:
    """Detected or tracked player positions for a single possession frame."""

    carrier: PlayerState
    teammates: list[PlayerState]
    defenders: list[PlayerState]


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


def run_overlay_pipeline(
    input_video_path: str | Path,
    output_video_path: str | Path,
    calibration_path: str | Path,
    mode: TacticalMode = "balanced",
    top_k: int = 4,
    possession_provider: PossessionProvider | None = None,
) -> int:
    """Project candidate pass overlays onto each frame of an input video."""
    pitch_pts, image_pts = load_calibration_keypoints(calibration_path)
    homography = compute_homography(pitch_pts, image_pts)

    dataset = generate_synthetic_passes(n_samples=4000, random_state=42)
    scorer_result = train_pass_scorer(dataset, test_size=0.25, random_state=42)
    provider = possession_provider or StaticPossessionProvider()

    capture = cv2.VideoCapture(str(input_video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = Path(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            possession = provider.get_possession(frame_count, frame)
            if possession is not None:
                features = compute_pass_features(
                    carrier=possession.carrier,
                    teammates=possession.teammates,
                    defenders=possession.defenders,
                )
                probs = predict_pass_probabilities(scorer_result.model, features)
                xt_features = attach_xt_features(possession.carrier, probs)
                scored = score_candidate_passes(xt_features, mode=mode)
                annotated = draw_pass_overlay(
                    frame=frame,
                    carrier=possession.carrier,
                    scored_candidates=scored,
                    homography=homography,
                    top_k=top_k,
                )
            else:
                annotated = frame

            writer.write(annotated)
            frame_count += 1
    finally:
        capture.release()
        writer.release()

    return frame_count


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
        help="Path to JSON file containing pitch_points and image_points.",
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
    )
    print(f"Processed {processed_frames} frames -> {args.output_video}")


if __name__ == "__main__":
    main()
