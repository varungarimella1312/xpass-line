from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch


PassProfile = Literal[
    "High-Threat",
    "Balanced Progression",
    "Safe Retention",
]

BACKGROUND_COLOR = "#0b1120"
PANEL_COLOR = "#111c2f"
GRID_COLOR = "#26354b"
TEXT_COLOR = "#e5edf7"
MUTED_COLOR = "#94a3b8"
PASS_SCORE_COLOR = "#38bdf8"
EXPECTED_XT_COLOR = "#fbbf24"
REQUIRED_PASS_SCORE_COLUMNS = (
    "frame_index",
    "possession_id",
    "p_complete",
    "expected_xt_gain",
    "pass_score",
)
MIN_PASS_WINDOW_SEPARATION_SECONDS = 1.0


@dataclass(frozen=True)
class PassWindow:
    timestamp_seconds: float
    possession_id: int | str
    pass_score: float
    p_complete: float
    expected_xt_gain: float
    profile: PassProfile


@dataclass(frozen=True)
class ClipSummary:
    total_frames_analyzed: int
    possessions: int
    average_pass_score: float | None
    maximum_pass_score: float | None
    peak_expected_xt_gain: float | None
    peak_expected_xt_timestamp_seconds: float | None
    top_windows: list[PassWindow]
    output_path: Path


def _validate_pass_scores(pass_scores: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(REQUIRED_PASS_SCORE_COLUMNS).difference(pass_scores.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"pass_scores is missing required columns: {missing}.")

    validated = pass_scores[list(REQUIRED_PASS_SCORE_COLUMNS)].copy().reset_index(drop=True)
    if validated["possession_id"].isna().any():
        raise ValueError("pass_scores possession_id values cannot be missing.")
    numeric_columns = (
        "frame_index",
        "p_complete",
        "expected_xt_gain",
        "pass_score",
    )
    for column in numeric_columns:
        validated[column] = pd.to_numeric(validated[column], errors="raise")
    if validated[list(numeric_columns)].isna().any().any():
        raise ValueError("pass_scores numeric columns cannot contain missing values.")
    if not validated.empty:
        frame_values = validated["frame_index"]
        if (frame_values < 0).any() or not (frame_values % 1 == 0).all():
            raise ValueError("pass_scores frame_index values must be non-negative integers.")
        if not validated["p_complete"].between(0.0, 1.0).all():
            raise ValueError("pass_scores p_complete values must be between 0 and 1.")
        if not validated["pass_score"].between(0.0, 100.0).all():
            raise ValueError("pass_scores pass_score values must be between 0 and 100.")
    return validated


def _profile_for_window(
    row: pd.Series,
    high_threat_threshold: float,
    low_threat_threshold: float,
    high_completion_threshold: float,
) -> PassProfile:
    expected_xt_gain = float(row["expected_xt_gain"])
    p_complete = float(row["p_complete"])
    if expected_xt_gain > 0.0 and expected_xt_gain >= high_threat_threshold:
        return "High-Threat"
    if (
        p_complete >= high_completion_threshold
        and expected_xt_gain <= low_threat_threshold
    ):
        return "Safe Retention"
    return "Balanced Progression"


def _top_pass_windows(pass_scores: pd.DataFrame, fps: float) -> list[PassWindow]:
    if pass_scores.empty:
        return []

    peak_row_indexes = pass_scores.groupby("frame_index")["pass_score"].idxmax()
    candidates = pass_scores.loc[peak_row_indexes].sort_values(
        ["pass_score", "expected_xt_gain"],
        ascending=False,
    )
    high_threat_threshold = float(pass_scores["expected_xt_gain"].quantile(0.75))
    low_threat_threshold = float(pass_scores["expected_xt_gain"].quantile(0.25))
    high_completion_threshold = max(
        0.7,
        float(pass_scores["p_complete"].quantile(0.75)),
    )
    selected: list[PassWindow] = []
    for _, row in candidates.iterrows():
        timestamp_seconds = float(row["frame_index"]) / fps
        if any(
            abs(timestamp_seconds - window.timestamp_seconds)
            < MIN_PASS_WINDOW_SEPARATION_SECONDS
            for window in selected
        ):
            continue
        selected.append(
            PassWindow(
                timestamp_seconds=timestamp_seconds,
                possession_id=row["possession_id"],
                pass_score=float(row["pass_score"]),
                p_complete=float(row["p_complete"]),
                expected_xt_gain=float(row["expected_xt_gain"]),
                profile=_profile_for_window(
                    row,
                    high_threat_threshold,
                    low_threat_threshold,
                    high_completion_threshold,
                ),
            )
        )
        if len(selected) == 5:
            break
    return selected


def _format_timestamp(timestamp_seconds: float) -> str:
    minutes, seconds = divmod(timestamp_seconds, 60.0)
    return f"{int(minutes):02d}:{seconds:04.1f}"


def _style_axis(axis: Axes) -> None:
    axis.set_facecolor(PANEL_COLOR)
    axis.tick_params(colors=MUTED_COLOR, labelsize=9)
    for spine in axis.spines.values():
        spine.set_color(GRID_COLOR)


def _draw_summary_card(axis: Axes, summary: ClipSummary) -> None:
    axis.set_facecolor(BACKGROUND_COLOR)
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")

    left_card = FancyBboxPatch(
        (0.015, 0.025),
        0.375,
        0.94,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=axis.transAxes,
        facecolor=PANEL_COLOR,
        edgecolor=GRID_COLOR,
        linewidth=0.8,
    )
    right_card = FancyBboxPatch(
        (0.405, 0.025),
        0.58,
        0.94,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=axis.transAxes,
        facecolor=PANEL_COLOR,
        edgecolor=GRID_COLOR,
        linewidth=0.8,
    )
    axis.add_patch(left_card)
    axis.add_patch(right_card)
    axis.text(
        0.045,
        0.89,
        "CLIP SNAPSHOT",
        color=TEXT_COLOR,
        fontsize=11,
        fontweight="bold",
        transform=axis.transAxes,
    )

    peak_xt = (
        "--"
        if summary.peak_expected_xt_gain is None
        else f"{summary.peak_expected_xt_gain:.4f}"
    )
    if summary.peak_expected_xt_timestamp_seconds is not None:
        peak_xt += f"  @ {_format_timestamp(summary.peak_expected_xt_timestamp_seconds)}"
    metric_values = [
        ("FRAMES ANALYZED", f"{summary.total_frames_analyzed:,}"),
        ("POSSESSIONS", f"{summary.possessions:,}"),
        (
            "AVG PASS SCORE",
            "--" if summary.average_pass_score is None else f"{summary.average_pass_score:.1f}",
        ),
        (
            "MAX PASS SCORE",
            "--" if summary.maximum_pass_score is None else f"{summary.maximum_pass_score:.1f}",
        ),
        ("PEAK xT OPPORTUNITY", peak_xt),
    ]
    metric_positions = (
        (0.045, 0.70),
        (0.225, 0.70),
        (0.045, 0.46),
        (0.225, 0.46),
        (0.045, 0.20),
    )
    for (label, value), (x_position, y_position) in zip(
        metric_values,
        metric_positions,
        strict=True,
    ):
        axis.text(
            x_position,
            y_position + 0.085,
            label,
            color=MUTED_COLOR,
            fontsize=7.5,
            fontweight="bold",
            transform=axis.transAxes,
        )
        axis.text(
            x_position,
            y_position,
            value,
            color=TEXT_COLOR,
            fontsize=12 if label != "PEAK xT OPPORTUNITY" else 10,
            fontweight="bold",
            transform=axis.transAxes,
        )

    axis.text(
        0.435,
        0.89,
        "TOP PASS WINDOWS",
        color=TEXT_COLOR,
        fontsize=11,
        fontweight="bold",
        transform=axis.transAxes,
    )
    header_y = 0.78
    column_positions = (0.445, 0.495, 0.615, 0.835, 0.925)
    headers = ("#", "TIME", "PROFILE", "SCORE | COMP.", "xT")
    for x_position, header in zip(column_positions, headers, strict=True):
        axis.text(
            x_position,
            header_y,
            header,
            color=MUTED_COLOR,
            fontsize=7.2,
            fontweight="bold",
            transform=axis.transAxes,
        )
    if not summary.top_windows:
        axis.text(
            0.445,
            0.57,
            "No scored pass windows in this clip.",
            color=MUTED_COLOR,
            fontsize=10,
            transform=axis.transAxes,
        )
        return

    for rank, window in enumerate(summary.top_windows, start=1):
        row_y = 0.66 - (rank - 1) * 0.12
        axis.text(
            column_positions[0],
            row_y,
            f"{rank:02d}",
            color=PASS_SCORE_COLOR,
            fontsize=8.5,
            fontweight="bold",
            transform=axis.transAxes,
        )
        axis.text(
            column_positions[1],
            row_y,
            _format_timestamp(window.timestamp_seconds),
            color=TEXT_COLOR,
            fontsize=8.5,
            transform=axis.transAxes,
        )
        axis.text(
            column_positions[2],
            row_y,
            window.profile,
            color=(
                EXPECTED_XT_COLOR
                if window.profile == "High-Threat"
                else PASS_SCORE_COLOR
                if window.profile == "Balanced Progression"
                else "#86efac"
            ),
            fontsize=8.0,
            transform=axis.transAxes,
        )
        axis.text(
            column_positions[3],
            row_y,
            f"{window.pass_score:.1f} | {window.p_complete:.0%}",
            color=TEXT_COLOR,
            fontsize=8.5,
            transform=axis.transAxes,
        )
        axis.text(
            column_positions[4],
            row_y,
            f"{window.expected_xt_gain:.4f}",
            color=TEXT_COLOR,
            fontsize=8.0,
            transform=axis.transAxes,
        )


def _plot_timeline(axis: Axes, pass_scores: pd.DataFrame, fps: float) -> None:
    _style_axis(axis)
    axis.set_title(
        "Peak Pass Score and Expected xT by Clip Timestamp",
        color=TEXT_COLOR,
        fontsize=11,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    axis.set_xlabel("Clip timestamp", color=MUTED_COLOR, fontsize=9)
    axis.set_ylabel("Pass score", color=PASS_SCORE_COLOR, fontsize=9)
    axis.yaxis.label.set_color(PASS_SCORE_COLOR)
    axis.grid(color=GRID_COLOR, linewidth=0.6, alpha=0.65)

    if pass_scores.empty:
        axis.text(
            0.5,
            0.5,
            "No scored tactical pass frames",
            color=MUTED_COLOR,
            fontsize=10,
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xticks([])
        return

    timeline = (
        pass_scores.groupby("frame_index", as_index=False)
        .agg(
            peak_pass_score=("pass_score", "max"),
            peak_expected_xt_gain=("expected_xt_gain", "max"),
        )
        .sort_values("frame_index")
    )
    timestamps = timeline["frame_index"].to_numpy(dtype=float) / fps
    score_series = timeline["peak_pass_score"]
    xt_series = timeline["peak_expected_xt_gain"]
    scores = score_series.to_numpy(dtype=float)
    xt_gains = xt_series.to_numpy(dtype=float)
    smoothed_scores = score_series.ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
    smoothed_xt_gains = xt_series.ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
    axis.plot(
        timestamps,
        scores,
        color=PASS_SCORE_COLOR,
        linewidth=0.9,
        alpha=0.3,
        label="Raw peak pass score",
    )
    axis.plot(
        timestamps,
        smoothed_scores,
        color=PASS_SCORE_COLOR,
        linewidth=2.0,
        label="Smoothed pass score",
    )
    axis.fill_between(
        timestamps,
        smoothed_scores,
        color=PASS_SCORE_COLOR,
        alpha=0.1,
    )
    axis.set_ylim(0.0, max(100.0, float(scores.max()) * 1.08))

    xt_axis = axis.twinx()
    _style_axis(xt_axis)
    xt_axis.spines["left"].set_visible(False)
    xt_axis.plot(
        timestamps,
        xt_gains,
        color=EXPECTED_XT_COLOR,
        linewidth=0.9,
        alpha=0.3,
        label="Raw peak expected xT",
    )
    xt_axis.plot(
        timestamps,
        smoothed_xt_gains,
        color=EXPECTED_XT_COLOR,
        linewidth=1.8,
        label="Smoothed expected xT",
    )
    xt_axis.set_ylabel("Expected xT gain", color=EXPECTED_XT_COLOR, fontsize=9)
    xt_axis.yaxis.label.set_color(EXPECTED_XT_COLOR)
    xt_axis.tick_params(axis="y", colors=EXPECTED_XT_COLOR, labelsize=9)
    xt_axis.set_ylim(
        0.0,
        max(float(xt_gains.max()) * 1.15, 0.01),
    )
    handles = axis.get_lines() + xt_axis.get_lines()
    axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper right",
        frameon=False,
        labelcolor=TEXT_COLOR,
        fontsize=8,
    )


def _build_summary_figure(
    pass_scores: pd.DataFrame,
    fps: float,
    summary: ClipSummary,
) -> Figure:
    figure = plt.figure(figsize=(14.0, 9.0), facecolor=BACKGROUND_COLOR)
    grid = figure.add_gridspec(
        nrows=2,
        ncols=1,
        height_ratios=(1.0, 1.45),
        hspace=0.2,
    )
    timeline_axis = figure.add_subplot(grid[0])
    summary_axis = figure.add_subplot(grid[1])
    _plot_timeline(timeline_axis, pass_scores, fps)
    _draw_summary_card(summary_axis, summary)
    figure.suptitle(
        "XPASS-LINE  |  POST-RUN ANALYSIS",
        color=TEXT_COLOR,
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    figure.subplots_adjust(top=0.93, bottom=0.04, left=0.055, right=0.96)
    return figure


def generate_clip_summary(
    pass_scores: pd.DataFrame,
    fps: float,
    output_path: str | Path,
    total_frames_analyzed: int | None = None,
) -> ClipSummary:
    """Create a dark analyst summary chart and return its clip metrics."""
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite value greater than 0.")
    if total_frames_analyzed is not None and total_frames_analyzed < 0:
        raise ValueError("total_frames_analyzed cannot be negative.")
    resolved_output_path = Path(output_path)
    if resolved_output_path.suffix.lower() != ".png":
        raise ValueError("output_path must have a .png extension.")

    validated = _validate_pass_scores(pass_scores)
    frames_analyzed = (
        int(total_frames_analyzed)
        if total_frames_analyzed is not None
        else int(validated["frame_index"].nunique())
    )
    top_windows = _top_pass_windows(validated, fps)
    peak_xt_gain: float | None = None
    peak_xt_timestamp: float | None = None
    average_pass_score: float | None = None
    maximum_pass_score: float | None = None
    if not validated.empty:
        peak_xt_index = validated["expected_xt_gain"].idxmax()
        peak_xt_row = validated.loc[peak_xt_index]
        peak_xt_gain = float(peak_xt_row["expected_xt_gain"])
        peak_xt_timestamp = float(peak_xt_row["frame_index"]) / fps
        average_pass_score = float(validated["pass_score"].mean())
        maximum_pass_score = float(validated["pass_score"].max())

    summary = ClipSummary(
        total_frames_analyzed=frames_analyzed,
        possessions=int(validated["possession_id"].nunique()),
        average_pass_score=average_pass_score,
        maximum_pass_score=maximum_pass_score,
        peak_expected_xt_gain=peak_xt_gain,
        peak_expected_xt_timestamp_seconds=peak_xt_timestamp,
        top_windows=top_windows,
        output_path=resolved_output_path,
    )
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = _build_summary_figure(validated, fps, summary)
    figure.savefig(
        resolved_output_path,
        dpi=160,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(figure)
    return summary


def print_clip_summary(summary: ClipSummary) -> None:
    """Print a concise terminal table of clip metrics and top pass windows."""
    print("\nClip summary")
    print(f"{'Metric':<24} {'Value':>24}")
    print("-" * 50)
    print(f"{'Frames analyzed':<24} {summary.total_frames_analyzed:>24,}")
    print(f"{'Possessions':<24} {summary.possessions:>24,}")
    average_score = (
        "--"
        if summary.average_pass_score is None
        else f"{summary.average_pass_score:.1f}"
    )
    maximum_score = (
        "--"
        if summary.maximum_pass_score is None
        else f"{summary.maximum_pass_score:.1f}"
    )
    peak_xt = (
        "--"
        if summary.peak_expected_xt_gain is None
        else f"{summary.peak_expected_xt_gain:.4f}"
    )
    print(f"{'Average pass score':<24} {average_score:>24}")
    print(f"{'Maximum pass score':<24} {maximum_score:>24}")
    print(f"{'Peak expected xT':<24} {peak_xt:>24}")
    print(f"\n{'#':<3} {'Time':<9} {'Profile':<23} {'Score':>7} {'Comp.':>7} {'xT':>9}")
    for rank, window in enumerate(summary.top_windows, start=1):
        print(
            f"{rank:<3} "
            f"{_format_timestamp(window.timestamp_seconds):<9} "
            f"{window.profile:<23} "
            f"{window.pass_score:>7.1f} "
            f"{window.p_complete:>6.0%} "
            f"{window.expected_xt_gain:>9.4f}"
        )
    if not summary.top_windows:
        print("No scored pass windows.")
    print(f"\nSummary chart: {summary.output_path}")
