"""Volatility/drawdown rule baseline (design §8.2; plan Stage 2 Task 3).

The fixture is a ten-row training window followed by hand-chosen emission rows,
so every expected state is checkable by inspection:

* 80th/40th percentiles of ``mkt_vol_20`` and of the *risk-scaled*
  ``-mkt_dd_60`` are computed from the training window only;
* ``stress`` when either indicator is at/above its 80th percentile, ``low``
  when both are at/below their 40th percentile, ``normal`` otherwise;
* a deep drawdown with a calm volatility must be ``stress`` (sign convention),
  while a flat drawdown with calm volatility must be ``low``;
* the emitted distribution is one-hot and sums to one;
* rows after ``as_of_date`` never move the thresholds.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.regime.rules import (
    RuleBaselineError,
    rule_probabilities,
)

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

AS_OF = dt.date(2021, 2, 1)

#: Ten training rows: vol 0.10..0.19, drawdown -0.01..-0.10.
TRAIN_VOL = [0.10 + 0.01 * index for index in range(10)]
TRAIN_DD = [-0.01 - 0.01 * index for index in range(10)]
#: Ten weekly signal dates, all strictly before :data:`AS_OF`.
TRAIN_DATES = [dt.date(2020, 11, 23) + dt.timedelta(days=7 * index) for index in range(10)]

#: Emission rows: (date, vol, drawdown, expected state).
EMIT_ROWS = [
    (dt.date(2021, 2, 5), 0.50, -0.02, "stress"),  # volatile, calm drawdown
    (dt.date(2021, 2, 12), 0.11, -0.30, "stress"),  # calm vol, deep drawdown
    (dt.date(2021, 2, 19), 0.11, -0.02, "low"),  # both calm
    (dt.date(2021, 2, 26), 0.15, -0.02, "normal"),  # vol between the quantiles
    (dt.date(2021, 3, 5), 0.11, -0.06, "normal"),  # drawdown in between
]


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


def _history(extra: list[dict[str, object]] | None = None) -> pl.DataFrame:
    rows: list[dict[str, object]] = [
        {"signal_date": signal_date, "mkt_vol_20": vol, "mkt_dd_60": dd}
        for signal_date, vol, dd in zip(TRAIN_DATES, TRAIN_VOL, TRAIN_DD, strict=True)
    ]
    rows.extend(
        {"signal_date": signal_date, "mkt_vol_20": vol, "mkt_dd_60": dd}
        for signal_date, vol, dd, _ in EMIT_ROWS
    )
    if extra:
        rows.extend(extra)
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            "mkt_vol_20": pl.Float64,
            "mkt_dd_60": pl.Float64,
        },
    )


def _expected_thresholds(config: ExperimentConfig) -> tuple[float, float, float, float]:
    stress = config.rule_baseline.stress_quantile * 100.0
    low = config.rule_baseline.low_quantile * 100.0
    vol = np.asarray(TRAIN_VOL, dtype=float)
    dd_risk = -np.asarray(TRAIN_DD, dtype=float)
    return (
        float(np.percentile(vol, stress)),
        float(np.percentile(vol, low)),
        float(np.percentile(dd_risk, stress)),
        float(np.percentile(dd_risk, low)),
    )


def test_thresholds_come_from_the_training_window(config: ExperimentConfig) -> None:
    output = rule_probabilities(_history(), AS_OF, config.rule_baseline)
    vol_p80, vol_p40, dd_p80, dd_p40 = _expected_thresholds(config)

    first = output.row(0, named=True)
    assert first["vol_p80"] == pytest.approx(vol_p80)
    assert first["vol_p40"] == pytest.approx(vol_p40)
    assert first["dd_risk_p80"] == pytest.approx(dd_p80)
    assert first["dd_risk_p40"] == pytest.approx(dd_p40)
    assert first["n_rule_train_rows"] == len(TRAIN_VOL)
    # The thresholds are constants of the version: every row carries them.
    assert output["vol_p80"].n_unique() == 1
    assert output["dd_risk_p80"].n_unique() == 1


def test_future_rows_do_not_change_the_thresholds(config: ExperimentConfig) -> None:
    baseline = rule_probabilities(_history(), AS_OF, config.rule_baseline)
    extended = rule_probabilities(
        _history(extra=[{"signal_date": dt.date(2026, 9, 30), "mkt_vol_20": 99.0, "mkt_dd_60": -0.99}]),
        AS_OF,
        config.rule_baseline,
    )

    assert extended.row(0, named=True)["vol_p80"] == baseline.row(0, named=True)["vol_p80"]
    assert extended.row(0, named=True)["dd_risk_p80"] == baseline.row(0, named=True)["dd_risk_p80"]
    assert extended.row(0, named=True)["n_rule_train_rows"] == baseline.row(0, named=True)["n_rule_train_rows"]


def test_states_follow_the_volatility_and_drawdown_sign(config: ExperimentConfig) -> None:
    output = rule_probabilities(_history(), AS_OF, config.rule_baseline)
    states = {
        row["signal_date"]: row["rule_state"] for row in output.iter_rows(named=True)
    }
    for signal_date, _, _, expected in EMIT_ROWS:
        assert states[signal_date] == expected


def test_drawdown_is_scored_in_the_risk_direction(config: ExperimentConfig) -> None:
    """Deep drawdown => stress even with calm volatility; flat => low."""
    output = rule_probabilities(_history(), AS_OF, config.rule_baseline)
    by_date = {row["signal_date"]: row for row in output.iter_rows(named=True)}
    assert by_date[dt.date(2021, 2, 12)]["rule_state"] == "stress"  # dd -0.30
    assert by_date[dt.date(2021, 2, 19)]["rule_state"] == "low"  # dd -0.02


def test_threshold_boundaries_inclusive(config: ExperimentConfig) -> None:
    vol_p80, vol_p40, dd_p80, dd_p40 = _expected_thresholds(config)
    history = _history(
        extra=[
            # exactly at the 80th percentile of volatility -> stress
            {"signal_date": dt.date(2021, 3, 12), "mkt_vol_20": vol_p80, "mkt_dd_60": -0.001},
            # exactly at the 40th percentile of both -> low
            {"signal_date": dt.date(2021, 3, 19), "mkt_vol_20": vol_p40, "mkt_dd_60": -dd_p40},
        ]
    )
    states = {
        row["signal_date"]: row["rule_state"]
        for row in rule_probabilities(history, AS_OF, config.rule_baseline).iter_rows(named=True)
    }
    assert states[dt.date(2021, 3, 12)] == "stress"
    assert states[dt.date(2021, 3, 19)] == "low"


def test_probabilities_are_one_hot(config: ExperimentConfig) -> None:
    output = rule_probabilities(_history(), AS_OF, config.rule_baseline)
    available = output.filter(pl.col("rule_state") != "unavailable")

    assert available.height == len(TRAIN_VOL) + len(EMIT_ROWS)
    probabilities = available.select(["p_low", "p_normal", "p_stress"]).to_numpy()
    assert np.all((probabilities == 0.0) | (probabilities == 1.0))
    assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    assert np.allclose(probabilities.max(axis=1), 1.0)

    state_row = output.filter(pl.col("rule_state") == "stress").head(1).row(0, named=True)
    assert (state_row["p_low"], state_row["p_normal"], state_row["p_stress"]) == (0.0, 0.0, 1.0)


def test_missing_indicators_are_flagged_not_imputed(config: ExperimentConfig) -> None:
    history = _history(extra=[{"signal_date": dt.date(2021, 3, 26), "mkt_vol_20": None, "mkt_dd_60": -0.02}])
    row = rule_probabilities(history, AS_OF, config.rule_baseline).filter(
        pl.col("signal_date") == dt.date(2021, 3, 26)
    ).row(0, named=True)

    assert row["rule_state"] == "unavailable"
    assert row["p_low"] is None and row["p_normal"] is None and row["p_stress"] is None


def test_too_few_training_rows_raises(config: ExperimentConfig) -> None:
    # Only the 2021-01-25 row remains before AS_OF: fewer than the minimum.
    history = _history().filter(pl.col("signal_date") >= dt.date(2021, 1, 25))
    with pytest.raises(RuleBaselineError, match="training"):
        rule_probabilities(history, AS_OF, config.rule_baseline)
