from xpass_line.features.pass_features import PlayerState, compute_pass_features
from xpass_line.models.pass_scorer import (
    generate_synthetic_passes,
    predict_pass_probabilities,
    train_pass_scorer,
)
from xpass_line.pitch.expected_threat import (
    DEFAULT_XT_GRID,
    attach_xt_features,
    xt,
)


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
    """Attach 16x12 Expected Threat features and print top forward pass options."""
    print("=== 16x12 Expected Threat Grid Check ===")
    print(f"Grid shape            : {DEFAULT_XT_GRID.shape} (rows x cols)")
    print(f"Own goal (2.0, 34.0)  : {xt(2.0, 34.0):.4f}")
    print(f"Midfield (52.5, 34.0) : {xt(52.5, 34.0):.4f}")
    print(f"Opp box (98.0, 34.0)  : {xt(98.0, 34.0):.4f}")
    print()

    dataset = generate_synthetic_passes(n_samples=4000, random_state=42)
    result = train_pass_scorer(dataset, test_size=0.25, random_state=42)

    carrier, teammates, defenders = build_sample_frame()
    candidate_features = compute_pass_features(
        carrier=carrier,
        teammates=teammates,
        defenders=defenders,
    )
    scored_candidates = predict_pass_probabilities(
        model=result.model,
        candidate_features=candidate_features,
    )
    xt_candidates = attach_xt_features(
        carrier=carrier,
        candidate_features=scored_candidates,
    )

    forward_options = (
        xt_candidates[xt_candidates["dx"] > 0.0]
        .sort_values(by="delta_xt", ascending=False)
        .reset_index(drop=True)
    )

    display_columns = [
        "player_id",
        "dx",
        "pass_dist",
        "defenders_within_6m",
        "p_complete",
        "zone_xt_start",
        "zone_xt_end",
        "delta_xt",
    ]
    print(f"=== Top Forward Options from {carrier.player_id} ({carrier.x}, {carrier.y}) ===")
    print(
        forward_options[display_columns].to_string(
            index=False,
            float_format=lambda v: f"{v:.4f}",
        )
    )


if __name__ == "__main__":
    main()
