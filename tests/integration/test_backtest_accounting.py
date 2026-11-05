"""Backtest accounting identities: NAV, weights, cash and costs (Task 4).

Every number in the daily valuation must be reconstructible from the executed
book, and every cost charged must appear exactly once. The tests use the same
three-asset fixture as :mod:`test_backtest_engine` and assert to ``1e-9``,
because the engine's NAV is defined by those identities rather than fitted to
them.

The identities are checked against an independent reconstruction -- shares and
closes of the actuals ledger, or the scores fixture -- never against a second
engine column that restates the same formula as the one under test.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import polars as pl
import pytest

import backtest_fixtures as fx
from cvar_portfolio.backtest.engine import BacktestArtifacts, run_backtest
from cvar_portfolio.config import ExperimentConfig
from cvar_portfolio.contracts import (
    ACTUAL_WEIGHT_COLUMNS,
    LEDGER_TRADE_COLUMNS,
    SOLVE_LOG_COLUMNS,
    TARGET_WEIGHT_COLUMNS,
)

TOLERANCE = 1e-9

THIRD_SIGNAL = dt.date(2024, 1, 26)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return fx.backtest_config()


@pytest.fixture(scope="module")
def artifacts(config: ExperimentConfig) -> BacktestArtifacts:
    return run_backtest(fx.inputs(), fx.strategy(), config)


def test_daily_nav_reconstructs_from_cash_and_marked_holdings(
    artifacts: BacktestArtifacts,
) -> None:
    nav = artifacts.daily["nav"].to_list()
    rebuilt: list[float] = []
    for row in artifacts.daily.iter_rows(named=True):
        held = artifacts.actuals.filter(pl.col("trade_date") == row["trade_date"])
        marked = float((held["shares"] * held["close"]).sum()) if held.height else 0.0
        rebuilt.append(row["cash"] + marked)

    previous = 1.0
    for value, recorded, row in zip(
        rebuilt, nav, artifacts.daily.iter_rows(named=True), strict=True
    ):
        assert recorded == pytest.approx(value, abs=TOLERANCE, rel=0.0)
        # The return chain is checked on the reconstructed book, not on the
        # ``nav`` column that the engine derives ``daily_return`` from.
        assert row["daily_return"] == pytest.approx(
            value / previous - 1.0, abs=TOLERANCE, rel=0.0
        )
        previous = value

    # The tolerance is tight enough to catch a 1e-6 relative error, so the two
    # comparisons above are measurements rather than restatements.
    assert any(
        abs(value * (1.0 + 1e-6) - recorded) > TOLERANCE
        for value, recorded in zip(rebuilt, nav, strict=True)
    )


def test_daily_nav_equals_cash_plus_marked_holdings(
    artifacts: BacktestArtifacts,
) -> None:
    closes = {
        (row["trade_date"], row["ts_code"]): row["close"]
        for row in fx.panel().iter_rows(named=True)
    }
    for row in artifacts.daily.iter_rows(named=True):
        # No fixture holding goes stale, so the raw panel closes are the marks
        # and the reconstruction does not depend on the actuals' ``close``.
        assert row["stale_positions"] == 0
        day = row["trade_date"]
        held = artifacts.actuals.filter(pl.col("trade_date") == day)
        marked = sum(
            float(shares) * closes[(day, code)]
            for code, shares in zip(
                held["ts_code"].to_list(), held["shares"].to_list(), strict=True
            )
        )
        assert row["nav"] == pytest.approx(
            row["cash"] + marked, abs=TOLERANCE, rel=0.0
        )


def test_actual_weights_and_cash_sum_to_one(
    artifacts: BacktestArtifacts,
) -> None:
    for day in artifacts.actuals["trade_date"].unique().sort():
        weights = artifacts.actuals.filter(pl.col("trade_date") == day)
        row = artifacts.daily.filter(pl.col("trade_date") == day).row(0, named=True)
        total = float(weights["actual_weight"].sum()) + row["cash"] / row["nav"]
        assert total == pytest.approx(1.0, abs=TOLERANCE, rel=0.0)


def test_cost_column_reconciles_with_the_trade_ledger(
    artifacts: BacktestArtifacts,
) -> None:
    booked = dict(
        zip(
            artifacts.daily["trade_date"].to_list(),
            artifacts.daily["cost"].to_list(),
            strict=True,
        )
    )
    charged: dict[dt.date, float] = {}
    for row in artifacts.trades.group_by("exec_date").agg(
        pl.col("cost").sum()
    ).iter_rows(named=True):
        charged[row["exec_date"]] = float(row["cost"])
        assert booked[row["exec_date"]] == pytest.approx(
            row["cost"], abs=1e-12, rel=0.0
        )

    assert charged
    for day, cost in booked.items():
        if day not in charged:
            assert cost == 0.0
        else:
            assert cost > 0.0


def test_target_weights_and_cash_sum_to_one(
    artifacts: BacktestArtifacts,
) -> None:
    for signal in artifacts.targets["signal_date"].unique().sort():
        rows = artifacts.targets.filter(pl.col("signal_date") == signal)
        cash = float(rows["cash_weight"][0])
        assert float(rows["target_weight"].sum()) + cash == pytest.approx(
            1.0, abs=1e-8, rel=0.0
        )
        assert (rows["target_weight"] >= 0.0).all()


def _top_n_by_score(
    scores: pl.DataFrame, signal: dt.date, count: int
) -> set[str]:
    """Independently rank one signal date from the score table."""
    frame = (
        scores.filter(
            (pl.col("signal_date") == signal)
            & (pl.col("model_id") == fx.MODEL)
            & pl.col("score_percentile").is_not_null()
        )
        .sort(["score_percentile", "ts_code"], descending=[True, False])
    )
    return set(frame["ts_code"].head(count).to_list())


def test_incumbency_follows_the_previous_period_holdings(
    config: ExperimentConfig,
) -> None:
    # ``BBB`` drops below ``CCC`` on the last signal date, so the book ends up
    # holding a name that is no longer a candidate.
    scores = fx.scores().with_columns(
        pl.when(
            (pl.col("signal_date") == THIRD_SIGNAL) & (pl.col("ts_code") == "BBB")
        )
        .then(0.1)
        .otherwise(pl.col("score_percentile"))
        .alias("score_percentile")
    )
    artifacts = run_backtest(
        replace(fx.inputs(), scores=scores), fx.strategy(), config
    )
    count = fx.strategy().candidates

    observed_incumbents: set[tuple[dt.date, str]] = set()
    for signal in artifacts.targets["signal_date"].unique().sort():
        held = {
            row["ts_code"]: row["actual_weight"]
            for row in artifacts.actuals.filter(
                pl.col("trade_date") == signal
            ).iter_rows(named=True)
        }
        expected = set(held) - _top_n_by_score(scores, signal, count)
        rows = artifacts.targets.filter(pl.col("signal_date") == signal)

        flagged = set(rows.filter(pl.col("is_incumbent"))["ts_code"].to_list())
        assert flagged == expected

        for row in rows.filter(pl.col("is_incumbent")).iter_rows(named=True):
            observed_incumbents.add((signal, row["ts_code"]))
            # An incumbent may only hold or reduce its actual weight.
            assert not row["can_increase"]
            assert row["target_weight"] <= held[row["ts_code"]] + 1e-9

    assert observed_incumbents == {(THIRD_SIGNAL, "BBB")}


def test_frames_match_the_declared_contracts(
    artifacts: BacktestArtifacts,
) -> None:
    assert artifacts.targets.columns == list(TARGET_WEIGHT_COLUMNS)
    assert artifacts.actuals.columns == list(ACTUAL_WEIGHT_COLUMNS)
    assert artifacts.trades.columns == list(LEDGER_TRADE_COLUMNS)
    assert artifacts.solves.columns == list(SOLVE_LOG_COLUMNS)
    assert artifacts.daily.schema["trade_date"] == pl.Date
    assert artifacts.daily.schema["nav"] == pl.Float64


def test_cash_and_holdings_never_become_negative(
    artifacts: BacktestArtifacts,
) -> None:
    assert (artifacts.daily["cash"] >= 0.0).all()
    assert (artifacts.daily["nav"] > 0.0).all()
    assert (artifacts.actuals["shares"] >= 0.0).all()
    assert (artifacts.actuals["actual_weight"] >= 0.0).all()


def test_cash_only_moves_on_execution_days(
    artifacts: BacktestArtifacts,
) -> None:
    exec_days = set(artifacts.trades["exec_date"].to_list())
    previous: float | None = None
    for row in artifacts.daily.iter_rows(named=True):
        if previous is not None and row["trade_date"] not in exec_days:
            assert row["cash"] == pytest.approx(previous, abs=1e-12, rel=0.0)
        previous = row["cash"]


def test_daily_frame_covers_every_trading_day_of_the_horizon(
    artifacts: BacktestArtifacts,
) -> None:
    expected = [
        day for day in fx.trading_days() if day >= fx.WINDOW_START
    ]
    assert artifacts.daily["trade_date"].to_list() == expected
    assert artifacts.daily["trade_date"].is_sorted()
    assert artifacts.daily["is_signal_date"].sum() == len(fx.WINDOW_SIGNALS)


def test_execution_days_follow_their_signal_days(
    artifacts: BacktestArtifacts,
) -> None:
    calendar = fx.calendar()
    next_of = dict(
        zip(
            calendar["trade_date"].to_list(),
            calendar["next_trade_date"].to_list(),
            strict=True,
        )
    )
    for row in artifacts.trades.iter_rows(named=True):
        assert next_of[row["signal_date"]] == row["exec_date"]
    for row in artifacts.targets.iter_rows(named=True):
        assert row["signal_date"] in fx.WINDOW_SIGNALS
