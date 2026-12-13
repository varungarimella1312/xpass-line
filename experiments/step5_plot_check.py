from pathlib import Path

from xpass_line.features.pass_features import PlayerState, compute_pass_features
from xpass_line.models.pass_scorer import (
    TacticalMode,
    generate_synthetic_passes,
    predict_pass_probabilities,
    score_candidate_passes,
    train_pass_scorer,
)
from xpass_line.pitch.expected_threat import attach_xt_features
from xpass_line.viz.pitch_2d import plot_tactical_pass_map


def build_sample_frame() -> tuple[PlayerState, list[PlayerState], list[PlayerState]]:
    """Construct a sample 11v11 possession frame with carrier A1 at (74.2, 58.8)."""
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

    return carrier, teammates, defenders


def main() -> None:
    """Compare attacking and control tactical pass scores and save 2D pitch PNGs."""
    dataset = generate_synthetic_passes(n_samples=4000, random_state=42)
    result = train_pass_scorer(dataset, test_size=0.25, random_state=42)

    carrier, teammates, defenders = build_sample_frame()
    candidate_features = compute_pass_features(
        carrier=carrier,
        teammates=teammates,
        defenders=defenders,
    )
    prob_candidates = predict_pass_probabilities(
        model=result.model,
        candidate_features=candidate_features,
    )
    xt_candidates = attach_xt_features(
        carrier=carrier,
        candidate_features=prob_candidates,
    )

    output_dir = Path("experiments/outputs")
    display_columns = [
        "player_id",
        "dx",
        "p_complete",
        "delta_xt",
        "expected_xt_gain",
        "pass_score",
    ]

    modes: tuple[TacticalMode, ...] = ("attacking", "control")
    for mode in modes:
        scored = score_candidate_passes(xt_candidates, mode=mode)
        output_path = output_dir / f"step5_{mode}.png"
        plot_tactical_pass_map(
            carrier=carrier,
            teammates=teammates,
            defenders=defenders,
            scored_candidates=scored,
            title=f"xpass-line | {mode.title()} Mode (Carrier {carrier.player_id})",
            output_path=output_path,
        )

        print(f"=== Tactical Mode: {mode.upper()} (saved -> {output_path}) ===")
        print(
            scored[display_columns].to_string(
                index=False,
                float_format=lambda v: f"{v:.4f}",
            )
        )
        print()


if __name__ == "__main__":
    main()
