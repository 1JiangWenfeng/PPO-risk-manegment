"""Economic state mapping and regime diagnostics (design §8.1; plan Task 2).

The fixtures are synthetic, so every expected number is arithmetically
checkable:

* three states with mutually ordered ``mkt_vol_20`` / ``mkt_dd_60`` /
  ``mkt_extreme_decline_5`` / ``mkt_dispersion_5`` / ``mkt_ret_5`` /
  ``mkt_advance_share_5`` values, so the composite risk ordering is obvious by
  inspection;
* the raw HMM state ids are permuted and the economic labels must not move;
* a five-date state sequence with a hand-computed transition matrix, including
  a final-state-only row that must fall back to a self loop while staying
  row-stochastic.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.regime import (
    RegimeDiagnostics,
    StateMap,
    diagnose,
    map_states_economically,
)

FEATURES = [
    "mkt_ret_5",
    "mkt_vol_20",
    "mkt_dd_60",
    "mkt_advance_share_5",
    "mkt_extreme_decline_5",
    "mkt_dispersion_5",
]

#: (ret_5, vol_20, dd_60, advance_share, extreme_decline, dispersion)
LOW_ROW = (0.02, 0.10, -0.005, 0.65, 0.000, 0.008)
NORMAL_ROW = (0.00, 0.15, -0.030, 0.50, 0.010, 0.012)
STRESS_ROW = (-0.05, 0.35, -0.200, 0.25, 0.080, 0.030)

STATES = ("low", "normal", "stress")


def _features(*rows: tuple[float, ...], repeats: int = 10) -> np.ndarray:
    return np.array([list(row) for row in rows for _ in range(repeats)], dtype=float)


def _partition() -> tuple[np.ndarray, np.ndarray]:
    raw = np.array([0] * 10 + [1] * 10 + [2] * 10, dtype=int)
    return raw, _features(LOW_ROW, NORMAL_ROW, STRESS_ROW)


def test_raw_ids_are_mapped_to_economic_labels() -> None:
    raw, features = _partition()
    state_map = map_states_economically(raw, features, FEATURES)
    assert isinstance(state_map, StateMap)
    assert state_map.labels == {0: "low", 1: "normal", 2: "stress"}


def test_permuting_raw_ids_keeps_economic_labels() -> None:
    raw, features = _partition()
    baseline = map_states_economically(raw, features, FEATURES)

    # 0 -> 2, 1 -> 0, 2 -> 1: the same partition under different numbering.
    permutation = np.array([2, 0, 1])
    permuted = map_states_economically(permutation[raw], features, FEATURES)

    assert permuted.labels == {2: "low", 0: "normal", 1: "stress"}
    assert permuted.scores[2] == pytest.approx(baseline.scores[0])
    assert permuted.scores[0] == pytest.approx(baseline.scores[1])
    assert permuted.scores[1] == pytest.approx(baseline.scores[2])


def test_risk_score_orders_volatility_drawdown_and_breadth() -> None:
    raw, features = _partition()
    state_map = map_states_economically(raw, features, FEATURES)
    assert state_map.scores[2] > state_map.scores[1] > state_map.scores[0]

    # The composite score is the fixed §8.1 formula on the state means.
    means = state_map.conditional_means
    z = _hand_z(means)
    expected = {
        0: z[0]["mkt_vol_20"]
        - z[0]["mkt_dd_60"]
        + z[0]["mkt_extreme_decline_5"]
        + z[0]["mkt_dispersion_5"]
        - z[0]["mkt_ret_5"]
        - z[0]["mkt_advance_share_5"],
        1: z[1]["mkt_vol_20"]
        - z[1]["mkt_dd_60"]
        + z[1]["mkt_extreme_decline_5"]
        + z[1]["mkt_dispersion_5"]
        - z[1]["mkt_ret_5"]
        - z[1]["mkt_advance_share_5"],
        2: z[2]["mkt_vol_20"]
        - z[2]["mkt_dd_60"]
        + z[2]["mkt_extreme_decline_5"]
        + z[2]["mkt_dispersion_5"]
        - z[2]["mkt_ret_5"]
        - z[2]["mkt_advance_share_5"],
    }
    for raw_state, value in expected.items():
        assert state_map.scores[raw_state] == pytest.approx(value, rel=1e-12)


def _hand_z(means: dict[int, dict[str, float]]) -> dict[int, dict[str, float]]:
    """Population-standardise the three state means feature by feature."""
    order = sorted(means)
    z: dict[int, dict[str, float]] = {state: {} for state in order}
    for name in FEATURES:
        values = np.array([means[state][name] for state in order])
        std = values.std(ddof=0)
        centred = values - values.mean()
        z_values = np.zeros_like(values) if std == 0.0 else centred / std
        for state, value in zip(order, z_values, strict=True):
            z[state][name] = float(value)
    return z


def test_state_conditional_means_are_hardcoded_values() -> None:
    raw, features = _partition()
    state_map = map_states_economically(raw, features, FEATURES)
    for state, row in ((0, LOW_ROW), (1, NORMAL_ROW), (2, STRESS_ROW)):
        for name, expected in zip(FEATURES, row, strict=True):
            assert state_map.conditional_means[state][name] == pytest.approx(expected)


def test_missing_required_feature_raises_a_named_error() -> None:
    raw, features = _partition()
    partial = [name for name in FEATURES if name != "mkt_dispersion_5"]
    with pytest.raises(ValueError, match="dispersion"):
        map_states_economically(raw, features[:, :-1], partial)


def test_state_count_must_be_three() -> None:
    features = _features(LOW_ROW, NORMAL_ROW)
    raw = np.array([0] * 10 + [1] * 10)
    with pytest.raises(ValueError):
        map_states_economically(raw, features, FEATURES)


def test_accepts_documented_short_aliases() -> None:
    raw, features = _partition()
    aliases = ["ret_5", "vol_20", "dd_60", "advance_share_5", "extreme_decline_5", "dispersion_5"]
    state_map = map_states_economically(raw, features, aliases)
    assert state_map.labels == {0: "low", 1: "normal", 2: "stress"}


def test_diagnostics_occupancy_and_transition_matrix() -> None:
    # Five dates: low, normal, normal, low, stress.
    raw = np.array([0, 1, 1, 0, 2])
    features = np.array([LOW_ROW, NORMAL_ROW, NORMAL_ROW, LOW_ROW, STRESS_ROW])
    state_map = map_states_economically(raw, features, FEATURES)
    diagnostics = diagnose(raw, features, FEATURES, state_map)

    assert isinstance(diagnostics, RegimeDiagnostics)
    assert sum(diagnostics.occupancy.values()) == pytest.approx(1.0)
    assert diagnostics.occupancy == {"low": 0.4, "normal": 0.4, "stress": 0.2}

    matrix = diagnostics.transition_matrix
    assert matrix.shape == (3, 3)
    assert matrix.sum(axis=1) == pytest.approx(np.ones(3))
    assert matrix == pytest.approx(
        np.array(
            [
                [0.0, 0.5, 0.5],  # low -> normal, low -> stress
                [0.5, 0.5, 0.0],  # normal -> low, normal -> normal
                [0.0, 0.0, 1.0],  # stress never leaves: self loop
            ]
        )
    )
    assert diagnostics.mean_duration["low"] == pytest.approx(1.0)
    assert diagnostics.mean_duration["normal"] == pytest.approx(2.0)
    assert diagnostics.mean_duration["stress"] == pytest.approx(1.0)


def test_diagnostics_conditional_means_and_risk_scores() -> None:
    raw, features = _partition()
    state_map = map_states_economically(raw, features, FEATURES)
    diagnostics = diagnose(raw, features, FEATURES, state_map)

    means = diagnostics.conditional_means
    assert means["low"]["mkt_vol_20"] == pytest.approx(LOW_ROW[1])
    assert means["normal"]["mkt_dd_60"] == pytest.approx(NORMAL_ROW[2])
    assert means["stress"]["mkt_extreme_decline_5"] == pytest.approx(STRESS_ROW[4])
    assert diagnostics.risk_score["stress"] > diagnostics.risk_score["normal"]
    assert diagnostics.risk_score["normal"] > diagnostics.risk_score["low"]
    assert diagnostics.n_dates == 30


def test_diagnostics_frames_are_polars_and_row_stochastic() -> None:
    raw, features = _partition()
    state_map = map_states_economically(raw, features, FEATURES)
    diagnostics = diagnose(raw, features, FEATURES, state_map)
    frames = diagnostics.to_frames()

    assert set(frames) == {"occupancy", "transition", "conditional_means"}
    occupancy = frames["occupancy"]
    assert occupancy["occupancy"].sum() == pytest.approx(1.0)
    transition = frames["transition"]
    row_sums = transition.group_by("from_state").agg(pl.col("probability").sum())
    assert row_sums["probability"].to_list() == pytest.approx([1.0, 1.0, 1.0])
    means = frames["conditional_means"]
    assert means.height == 3
    assert "mkt_vol_20" in means.columns
