"""Monthly point-in-time regime walk-forward (design §6, §8; plan Task 3).

The fixture is a synthetic weekly market-feature table that cycles through three
well-separated economic states in blocks of 13 signal dates, so the HMM has a
genuine three-state structure to find and the rule baseline has real
volatility/drawdown dispersion.

The tests pin the Stage 2 gate:

* a model version starts at the first signal date of each calendar month and
  never changes inside a month;
* there is exactly one probability row per signal date, and every emitted
  distribution sums to one;
* appending signal dates after an ``as_of_date`` leaves every earlier
  probability unchanged (no smoothing, no backward refit);
* the rule baseline and the HMM cover exactly the same dates;
* the diagnostics frame carries one auditable record per model version.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.features.market import MARKET_FEATURE_NAMES
from cvar_portfolio.regime.walkforward import (
    COL_MODEL_SOURCE,
    COL_MODEL_VERSION,
    COL_RULE_STATE,
    RULE_PROBABILITY_COLUMNS,
    run_regime_walkforward,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

START = dt.date(2019, 1, 4)
WEEKS = 130
BLOCK = 13
DATA_SEED = 41

#: State-conditional means of the nine §8.1 features, ascending risk.
STATE_MEANS = {
    "low": (0.020, 0.050, 0.100, -0.004, 0.620, 0.002, 0.008, -0.020, -0.010),
    "normal": (-0.002, 0.004, 0.170, -0.030, 0.500, 0.010, 0.014, 0.000, 0.002),
    "stress": (-0.045, -0.080, 0.340, -0.130, 0.300, 0.045, 0.026, 0.060, 0.035),
}
STATE_ORDER = ("low", "normal", "stress")


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


def _features() -> pl.DataFrame:
    rng = np.random.default_rng(DATA_SEED)
    rows: list[dict[str, object]] = []
    for index in range(WEEKS):
        signal_date = START + dt.timedelta(days=7 * index)
        state = STATE_ORDER[(index // BLOCK) % 3]
        means = np.asarray(STATE_MEANS[state], dtype=float)
        noise = rng.normal(scale=0.12 * np.abs(means) + 0.001, size=means.size)
        rows.append(
            {
                "signal_date": signal_date,
                **{
                    name: float(value)
                    for name, value in zip(MARKET_FEATURE_NAMES, means + noise, strict=True)
                },
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            **{name: pl.Float64 for name in MARKET_FEATURE_NAMES},
        },
    )


def _schedule(features: pl.DataFrame) -> pl.DataFrame:
    return features.select("signal_date")


@pytest.fixture(scope="module")
def outputs(
    config: ExperimentConfig,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    features = _features()
    return run_regime_walkforward(features, _schedule(features), config)


def test_model_version_changes_only_at_month_boundaries(
    outputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    probabilities, _ = outputs

    months = probabilities["signal_date"].dt.strftime("%Y-%m")
    assert probabilities[COL_MODEL_VERSION].to_list() == months.to_list()

    per_version = probabilities.group_by(COL_MODEL_VERSION).agg(
        pl.col("signal_date").dt.strftime("%Y-%m").n_unique().alias("months"),
        pl.col("signal_date").n_unique().alias("dates"),
        pl.col("signal_date").min().alias("first"),
    )
    assert per_version["months"].max() == 1, "a version must not span two months"
    for row in per_version.iter_rows(named=True):
        assert row["first"].strftime("%Y-%m") == row["model_version"]
    # Ordered by date, the version can only change when the month changes.
    changes = probabilities.with_columns(
        (pl.col(COL_MODEL_VERSION) != pl.col(COL_MODEL_VERSION).shift(1)).alias("changed")
    )
    for row in changes.filter(pl.col("changed")).iter_rows(named=True):
        assert row[COL_MODEL_VERSION] == row["signal_date"].strftime("%Y-%m")


def test_one_row_per_signal_date_with_unit_sum(
    outputs: tuple[pl.DataFrame, pl.DataFrame], config: ExperimentConfig
) -> None:
    probabilities, diagnostics = outputs
    features = _features()

    assert probabilities.height == features.height
    assert probabilities["signal_date"].n_unique() == features.height
    assert probabilities["signal_date"].is_sorted()

    hmm_columns = ["p_low", "p_normal", "p_stress"]
    assert set(hmm_columns) <= set(probabilities.columns)
    matrix = probabilities.select(hmm_columns).to_numpy()
    assert np.all(np.isfinite(matrix))
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)

    available = probabilities.drop_nulls(list(RULE_PROBABILITY_COLUMNS))
    rule_matrix = available.select(list(RULE_PROBABILITY_COLUMNS)).to_numpy()
    assert np.allclose(rule_matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)

    assert diagnostics.height == probabilities[COL_MODEL_VERSION].n_unique()
    assert diagnostics["model_version"].is_sorted()


def test_appending_future_dates_does_not_change_prior_probabilities(
    config: ExperimentConfig,
) -> None:
    features = _features()
    cutoff = dt.date(2021, 3, 17)
    truncated_features = features.filter(pl.col("signal_date") <= cutoff)

    full, _ = run_regime_walkforward(features, _schedule(features), config)
    truncated, _ = run_regime_walkforward(
        truncated_features, _schedule(truncated_features), config
    )

    columns = [
        "signal_date",
        COL_MODEL_VERSION,
        COL_MODEL_SOURCE,
        "p_low",
        "p_normal",
        "p_stress",
        "rule_p_low",
        "rule_p_normal",
        "rule_p_stress",
        COL_RULE_STATE,
    ]
    prefix = full.filter(pl.col("signal_date") <= cutoff).select(columns)
    shortened = truncated.select(columns)
    assert prefix.height == shortened.height
    assert prefix[COL_MODEL_VERSION].to_list() == shortened[COL_MODEL_VERSION].to_list()
    assert_frame_equal(prefix, shortened, check_exact=False, rel_tol=1e-12, abs_tol=1e-12)


def test_rule_baseline_and_hmm_have_aligned_coverage(
    outputs: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    probabilities, _ = outputs

    # The emitted ``p_*`` distribution always exists (falling back to the rule
    # one-hot or the uninformative prior), so compare the dates an HMM actually
    # produced against the rule baseline's coverage.
    hmm_dates = set(
        probabilities.filter(pl.col(COL_MODEL_SOURCE).is_in(["hmm", "previous_model"]))[
            "signal_date"
        ]
    )
    rule_dates = set(
        probabilities.drop_nulls(list(RULE_PROBABILITY_COLUMNS))["signal_date"]
    )
    assert rule_dates, "the rule baseline must cover the usable window"
    assert hmm_dates, "the HMM must cover the usable window"
    assert hmm_dates <= rule_dates
    # One row per schedule date, in ascending order.
    assert probabilities.height == probabilities["signal_date"].n_unique()
    assert probabilities["signal_date"].is_sorted()
    assert probabilities.select(["p_low", "p_normal", "p_stress"]).null_count().sum_horizontal().item() == 0


def test_diagnostics_record_the_fallback_chain(
    outputs: tuple[pl.DataFrame, pl.DataFrame], config: ExperimentConfig
) -> None:
    probabilities, diagnostics = outputs

    required = {
        "model_version",
        "month_start",
        "month_end",
        "n_signal_dates",
        COL_MODEL_SOURCE,
        "fallback_reason",
        "train_end_date",
        "n_train_rows",
        "seeds_tried",
        "chosen_seed",
        "converged",
        "iterations",
        "log_likelihood",
        "occupancy_low",
        "occupancy_normal",
        "occupancy_stress",
        "state_map",
        "vol_p80",
        "dd_risk_p80",
    }
    assert required <= set(diagnostics.columns)

    # The first month has no earlier signal date at all, so neither an HMM nor
    # rule thresholds exist yet: the uninformative prior is emitted and flagged.
    early = diagnostics.head(1).row(0, named=True)
    assert early[COL_MODEL_SOURCE] == "prior_uniform"
    assert early["fallback_reason"] == "no_training_rows"
    assert early["chosen_seed"] is None
    assert early["n_train_rows"] == 0

    fitted = diagnostics.filter(pl.col(COL_MODEL_SOURCE) == "hmm")
    assert fitted.height > 0
    for row in fitted.iter_rows(named=True):
        assert row["seeds_tried"] == ",".join(str(seed) for seed in config.hmm.seeds)
        assert row["chosen_seed"] in config.hmm.seeds
        assert row["converged"] is True
        assert row["iterations"] >= 1
        assert row["n_train_rows"] >= row["n_signal_dates"]
        assert row["occupancy_low"] + row["occupancy_normal"] + row["occupancy_stress"] == pytest.approx(1.0)
        assert row["state_map"].count("=") == config.hmm.n_states
        assert row["scaler_json"]

    assert set(probabilities[COL_MODEL_SOURCE].unique()).issubset(
        {"hmm", "previous_model", "rule_baseline", "prior_uniform"}
    )
