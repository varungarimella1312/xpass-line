from collections.abc import Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from xpass_line.features.pass_features import PITCH_LENGTH, PITCH_WIDTH, PlayerState


def draw_pitch(ax: Axes, pitch_color: str = "#163828", line_color: str = "#e9ecef") -> None:
    """Draw a standard 105m x 68m football pitch with markings."""
    ax.set_facecolor(pitch_color)
    center_y = PITCH_WIDTH / 2.0
    half_x = PITCH_LENGTH / 2.0

    ax.add_patch(Rectangle((0.0, 0.0), PITCH_LENGTH, PITCH_WIDTH, fill=False, edgecolor=line_color, linewidth=1.8))
    ax.plot([half_x, half_x], [0.0, PITCH_WIDTH], color=line_color, linewidth=1.5)
    ax.add_patch(Circle((half_x, center_y), 9.15, fill=False, edgecolor=line_color, linewidth=1.5))
    ax.scatter([half_x], [center_y], color=line_color, s=22, zorder=3)

    penalty_box_depth = 16.5
    penalty_box_width = 40.32
    penalty_box_y0 = center_y - penalty_box_width / 2.0

    six_yard_depth = 5.5
    six_yard_width = 18.32
    six_yard_y0 = center_y - six_yard_width / 2.0

    ax.add_patch(Rectangle((0.0, penalty_box_y0), penalty_box_depth, penalty_box_width, fill=False, edgecolor=line_color, linewidth=1.5))
    ax.add_patch(Rectangle((PITCH_LENGTH - penalty_box_depth, penalty_box_y0), penalty_box_depth, penalty_box_width, fill=False, edgecolor=line_color, linewidth=1.5))

    ax.add_patch(Rectangle((0.0, six_yard_y0), six_yard_depth, six_yard_width, fill=False, edgecolor=line_color, linewidth=1.5))
    ax.add_patch(Rectangle((PITCH_LENGTH - six_yard_depth, six_yard_y0), six_yard_depth, six_yard_width, fill=False, edgecolor=line_color, linewidth=1.5))

    ax.scatter([11.0, PITCH_LENGTH - 11.0], [center_y, center_y], color=line_color, s=20, zorder=3)
    ax.add_patch(Arc((11.0, center_y), 18.3, 18.3, angle=0.0, theta1=308.0, theta2=52.0, edgecolor=line_color, linewidth=1.5))
    ax.add_patch(Arc((PITCH_LENGTH - 11.0, center_y), 18.3, 18.3, angle=0.0, theta1=128.0, theta2=232.0, edgecolor=line_color, linewidth=1.5))

    goal_width = 7.32
    goal_y0 = center_y - goal_width / 2.0
    ax.add_patch(Rectangle((-1.5, goal_y0), 1.5, goal_width, fill=False, edgecolor=line_color, linewidth=1.8))
    ax.add_patch(Rectangle((PITCH_LENGTH, goal_y0), 1.5, goal_width, fill=False, edgecolor=line_color, linewidth=1.8))

    ax.set_xlim(-3.0, PITCH_LENGTH + 3.0)
    ax.set_ylim(-3.0, PITCH_WIDTH + 3.0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def plot_tactical_pass_map(
    carrier: PlayerState,
    teammates: Sequence[PlayerState],
    defenders: Sequence[PlayerState],
    scored_candidates: pd.DataFrame,
    title: str = "Tactical Pass Score Map",
    output_path: str | Path | None = None,
) -> Figure:
    """Render a 2D pitch map with players, pass arrows colored by pass_score, and labels."""
    fig, ax = plt.subplots(figsize=(13.5, 8.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    draw_pitch(ax)

    norm = Normalize(vmin=0.0, vmax=100.0)
    cmap = plt.get_cmap("viridis")

    for row in scored_candidates.itertuples(index=False):
        score = float(row.pass_score)
        target_x = float(row.target_x)
        target_y = float(row.target_y)
        color = cmap(norm(score))
        line_width = 1.4 + 2.6 * (score / 100.0)

        ax.annotate(
            "",
            xy=(target_x, target_y),
            xytext=(carrier.x, carrier.y),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.65,head_width=0.35",
                "color": color,
                "lw": line_width,
                "alpha": 0.9,
                "shrinkA": 8.0,
                "shrinkB": 8.0,
            },
            zorder=4,
        )

        label_x = carrier.x + 0.62 * (target_x - carrier.x)
        label_y = carrier.y + 0.62 * (target_y - carrier.y)
        ax.text(
            label_x,
            label_y,
            f"{score:.1f}",
            color="#ffffff",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#0f172a",
                "edgecolor": color,
                "alpha": 0.88,
                "linewidth": 1.0,
            },
            zorder=6,
        )

    for defender in defenders:
        ax.scatter(
            [defender.x],
            [defender.y],
            s=170,
            color="#ef4444",
            edgecolors="#ffffff",
            linewidths=1.2,
            zorder=5,
        )
        ax.text(
            defender.x,
            defender.y - 2.2,
            defender.player_id,
            color="#fecaca",
            fontsize=8.0,
            ha="center",
            va="top",
            zorder=6,
        )

    for teammate in teammates:
        ax.scatter(
            [teammate.x],
            [teammate.y],
            s=185,
            color="#38bdf8",
            edgecolors="#ffffff",
            linewidths=1.2,
            zorder=5,
        )
        ax.text(
            teammate.x,
            teammate.y + 2.1,
            teammate.player_id,
            color="#e0f2fe",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=6,
        )

    ax.scatter(
        [carrier.x],
        [carrier.y],
        s=320,
        color="#facc15",
        edgecolors="#ffffff",
        linewidths=2.0,
        zorder=7,
    )
    ax.text(
        carrier.x,
        carrier.y + 2.4,
        f"{carrier.player_id} (Ball)",
        color="#fef08a",
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=8,
    )

    scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(scalar_mappable, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Pass Score (0-100)", color="#f8fafc", fontsize=10.5)
    colorbar.ax.yaxis.set_tick_params(color="#f8fafc")
    plt.setp(colorbar.ax.get_yticklabels(), color="#f8fafc")

    ax.set_title(title, color="#f8fafc", fontsize=14.0, fontweight="bold", pad=14.0)
    fig.tight_layout()

    if output_path is not None:
        resolved_path = Path(output_path)
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(resolved_path, dpi=150, facecolor=fig.get_facecolor())

    return fig
