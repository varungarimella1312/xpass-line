import cv2
import numpy as np
import pandas as pd

from xpass_line.features.pass_features import PlayerState
from xpass_line.vision.homography import project_point


def _score_to_bgr(score: float) -> tuple[int, int, int]:
    """Map a 0-100 pass score to a BGR color tuple."""
    clamped = max(0.0, min(100.0, score))
    if clamped >= 60.0:
        return (80, 220, 100)
    if clamped >= 35.0:
        return (50, 200, 255)
    return (80, 90, 240)


def _draw_score_badge(
    frame: np.ndarray,
    anchor: tuple[int, int],
    text: str,
    border_bgr: tuple[int, int, int],
) -> None:
    """Draw a compact score badge centered near an anchor pixel."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    pad_x = 6
    pad_y = 4
    box_w = text_w + 2 * pad_x
    box_h = text_h + 2 * pad_y

    x1 = max(0, anchor[0] - box_w // 2)
    y1 = max(0, anchor[1] - box_h // 2)
    x2 = min(frame.shape[1] - 1, x1 + box_w)
    y2 = min(frame.shape[0] - 1, y1 + box_h)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (18, 24, 38), thickness=-1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), border_bgr, thickness=1)
    text_origin = (x1 + pad_x, y1 + pad_y + text_h - baseline // 2)
    cv2.putText(
        frame,
        text,
        text_origin,
        font,
        font_scale,
        (245, 248, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_pass_overlay(
    frame: np.ndarray,
    carrier: PlayerState,
    scored_candidates: pd.DataFrame,
    homography: np.ndarray,
    top_k: int = 4,
) -> np.ndarray:
    """Draw pass arrows, target markers, and 0-100 score badges onto a video frame."""
    annotated = frame.copy()
    carrier_px = project_point(carrier.x, carrier.y, homography)

    top_candidates = scored_candidates.head(top_k)
    for row in top_candidates.itertuples(index=False):
        target_px = project_point(float(row.target_x), float(row.target_y), homography)
        score = float(row.pass_score)
        color_bgr = _score_to_bgr(score)
        line_thickness = 2 if score < 50.0 else 3

        cv2.arrowedLine(
            annotated,
            carrier_px,
            target_px,
            color_bgr,
            thickness=line_thickness,
            tipLength=0.08,
            line_type=cv2.LINE_AA,
        )
        cv2.circle(annotated, target_px, 9, color_bgr, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(annotated, target_px, 11, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

        badge_anchor = (
            int(round(0.65 * target_px[0] + 0.35 * carrier_px[0])),
            int(round(0.65 * target_px[1] + 0.35 * carrier_px[1])) - 14,
        )
        _draw_score_badge(
            annotated,
            badge_anchor,
            f"{row.player_id}: {score:.1f}",
            color_bgr,
        )

    cv2.circle(annotated, carrier_px, 12, (0, 215, 255), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(annotated, carrier_px, 15, (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
    mode_label = (
        str(scored_candidates["tactical_mode"].iloc[0])
        if not scored_candidates.empty and "tactical_mode" in scored_candidates.columns
        else "possession"
    )
    _draw_score_badge(
        annotated,
        (carrier_px[0], max(16, carrier_px[1] - 24)),
        f"{carrier.player_id} ({mode_label})",
        (0, 215, 255),
    )

    return annotated
