"""Paired bootstrap on two aligned daily slices of a synthetic backtest.

Each Stage 4 run reports one ``daily`` frame. The bootstrap consumes columns,
not frames, so this test aligns two grids on ``trade_date`` -- the same
intersection rule as :mod:`cvar_portfolio.evaluation.comparisons` -- and then
checks that the interval is built on exactly that intersection, not on either
strategy's longer grid.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    BootstrapResult,
    paired_stationary_bootstrap,
)

DAY = dt.timedelta(days=1)
DATES = tuple(dt.date(2024, 1, 1) + index * DAY for index in range(70))
DROPPED = 5  # the control starts later, so five leading dates are unpaired


def _daily_frame(returns: np.ndarray) -> pl.DataFrame:
    nav = np.cumprod(1.0 + returns)
    return pl.DataFrame(
        {
            "trade_date": DATES[-returns.size :],
            "nav": nav,
            "daily_return": returns,
            "cash": 0.05 * nav,
            "cost": np.zeros(returns.size),
        },
        schema_overrides={"trade_date": pl.Date},
    )


def _aligned(treatment: pl.DataFrame, control: pl.DataFrame) -> pl.DataFrame:
    return (
        treatment.select(
            "trade_date", pl.col("daily_return").alias("treatment")
        )
        .join(
            control.select(
                "trade_date", pl.col("daily_return").alias("control")
            ),
            on="trade_date",
            how="inner",
        )
        .sort("trade_date")
    )


@pytest.fixture(scope="module")
def frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(20240101)
    common = rng.normal(0.0004, 0.011, len(DATES))
    treatment = _daily_frame(common)
    control = _daily_frame(common[DROPPED:] * 0.9)
    return treatment, control


def test_the_bootstrap_runs_on_the_aligned_intersection(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    treatment, control = frames
    joined = _aligned(treatment, control)
    days = joined["trade_date"].to_list()

    result = paired_stationary_bootstrap(
        joined["treatment"].to_numpy(),
        joined["control"].to_numpy(),
        mean_block=10,
        repetitions=200,
        seed=20240101,
        metrics=BOOTSTRAP_METRICS,
        dates=days,
    )

    assert joined.height == len(DATES) - DROPPED < treatment.height
    assert result.n_dates == joined.height
    assert result.dates == tuple(days)
    assert result.dates[0] == DATES[DROPPED]
    assert result.replicates.shape == (200, len(BOOTSTRAP_METRICS))
    for name in BOOTSTRAP_METRICS:
        assert result.ci_low[name] <= result.ci_high[name]
        assert result.ci_high[name] > result.ci_low[name]
    # The two paths are the same series rescaled, so the annualised return and
    # the Sharpe differences are centred on their observed values.
    for name in ("annualized_return", "sharpe", "annualized_volatility"):
        assert result.ci_low[name] <= result.observed[name]
        assert result.observed[name] <= result.ci_high[name]


def test_the_interval_is_reproducible_and_seed_dependent(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    treatment, control = frames
    joined = _aligned(treatment, control)
    days = joined["trade_date"].to_list()

    def run(seed: int) -> BootstrapResult:
        return paired_stationary_bootstrap(
            joined["treatment"].to_numpy(),
            joined["control"].to_numpy(),
            mean_block=10,
            repetitions=100,
            seed=seed,
            metrics=("sharpe",),
            dates=days,
        )

    first, second, other = run(7), run(7), run(8)
    assert np.array_equal(first.replicates, second.replicates)
    assert first.result_hash == second.result_hash
    assert first.result_hash != other.result_hash
    assert not np.array_equal(first.replicates, other.replicates)


def test_unaligned_series_are_rejected_before_any_bootstrap(
    frames: tuple[pl.DataFrame, pl.DataFrame],
) -> None:
    treatment, control = frames
    with pytest.raises(ValueError, match="same length"):
        paired_stationary_bootstrap(
            treatment["daily_return"].to_numpy(),
            control["daily_return"].to_numpy(),
            mean_block=10,
            repetitions=50,
            seed=1,
            metrics=("sharpe",),
        )
