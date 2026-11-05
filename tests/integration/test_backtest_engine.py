"""Weekly walk-forward engine: point-in-time decisions and execution (Task 4).

The fixture (see :mod:`backtest_fixtures`) is a three-asset, four-week market
with Friday signals and Monday executions. The tests pin the properties the
design makes load-bearing:

* the signal path reads only data dated on or before its signal date;
* the scenario matrix and the budget stop on that date;
* price drift between two signal dates moves the pre-trade weights;
* a missing close is carried for at most five trading days, then written off;
* the solver's target CVaR and the executed book's actual CVaR are separate;
* identical inputs reproduce identical frames and manifest hashes.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import backtest_fixtures as fx
from cvar_portfolio.backtest.engine import (
    AsOfView,
    BacktestArtifacts,
    BacktestInputs,
    LeakageError,
    ReferenceSeries,
    plan_signal,
    reference_daily_returns,
    run_backtest,
)
from cvar_portfolio.backtest.ledger import PortfolioLedger
from cvar_portfolio.config import ExperimentConfig
from cvar_portfolio.risk import BudgetGrid, build_scenarios, empirical_cvar

FIRST_SIGNAL = dt.date(2024, 1, 12)
SECOND_SIGNAL = dt.date(2024, 1, 19)
THIRD_SIGNAL = dt.date(2024, 1, 26)
FIRST_EXEC = dt.date(2024, 1, 15)
SECOND_EXEC = dt.date(2024, 1, 22)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return fx.backtest_config()


@pytest.fixture(scope="module")
def inputs() -> BacktestInputs:
    return fx.inputs()


@pytest.fixture(scope="module")
def artifacts(
    config: ExperimentConfig, inputs: BacktestInputs
) -> BacktestArtifacts:
    return run_backtest(inputs, fx.strategy(), config)


def test_as_of_view_never_exposes_a_later_date(
    inputs: BacktestInputs,
) -> None:
    signal = FIRST_SIGNAL
    view = AsOfView.from_inputs(inputs, signal)

    events = view.panel()["trade_date"].max()
    assert events <= signal
    assert view.panel().height == 9 * len(fx.ASSETS)
    assert view.scores()["signal_date"].max() == signal

    for name in ("panel", "calendar", "universes", "scores", "regime"):
        with pytest.raises(LeakageError):
            getattr(view, name)(SECOND_SIGNAL)
    with pytest.raises(LeakageError):
        view.at(SECOND_SIGNAL)

    narrowed = view.at(fx.SIGNAL_DATES[0])
    assert narrowed.panel()["trade_date"].max() == fx.SIGNAL_DATES[0]
    with pytest.raises(LeakageError):
        narrowed.panel(signal)


def test_signal_targets_ignore_rows_after_the_signal_date(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    panel = fx.panel()
    shocked = pl.col("trade_date") == FIRST_EXEC
    panel = panel.with_columns(
        pl.when(shocked & (pl.col("ts_code") == "AAA"))
        .then(pl.col("close") * 1.2)
        .otherwise(pl.col("close"))
        .alias("close"),
        pl.when(shocked & (pl.col("ts_code") == "AAA"))
        .then(pl.col("vwap") * 1.2)
        .otherwise(pl.col("vwap"))
        .alias("vwap"),
    )
    scores = fx.scores().with_columns(
        pl.when(
            (pl.col("signal_date") == SECOND_SIGNAL)
            & (pl.col("ts_code") == "AAA")
        )
        .then(0.01)
        .when(
            (pl.col("signal_date") == SECOND_SIGNAL)
            & (pl.col("ts_code") == "BBB")
        )
        .then(0.02)
        .when(
            (pl.col("signal_date") == SECOND_SIGNAL)
            & (pl.col("ts_code") == "CCC")
        )
        .then(0.03)
        .otherwise(pl.col("score_percentile"))
        .alias("score_percentile")
    )
    perturbed = replace(
        fx.inputs(panel_frame=panel),
        scores=scores,
    )

    base = run_backtest(inputs, fx.strategy(), config)
    other = run_backtest(perturbed, fx.strategy(), config)

    first_signal = FIRST_SIGNAL
    assert_frame_equal(
        base.targets.filter(pl.col("signal_date") == first_signal),
        other.targets.filter(pl.col("signal_date") == first_signal),
    )
    assert_frame_equal(
        base.solves.filter(pl.col("signal_date") == first_signal),
        other.solves.filter(pl.col("signal_date") == first_signal),
    )


def test_scenarios_and_budget_stop_at_the_signal_date(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    signal = SECOND_SIGNAL
    view = AsOfView.from_inputs(inputs, signal)
    book = PortfolioLedger(
        trade_date=dt.date(2024, 1, 18), cash=1.0, positions=()
    )
    series = ReferenceSeries(
        returns=inputs.reference_returns, dates=inputs.reference_dates
    )
    plan = plan_signal(
        view,
        book,
        fx.strategy(),
        config,
        BudgetGrid.from_config(config),
        series,
    )

    assert plan.request is not None
    scenarios = plan.request.scenarios
    assert scenarios.dates[-1] == signal
    assert max(scenarios.dates) <= plan.as_of
    assert scenarios.window == config.cvar.scenarios
    assert plan.budget > 0.0
    assert plan.probabilities[config.states.state_index("normal")] == 1.0


def test_price_drift_moves_the_pre_trade_weights(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    artifacts = run_backtest(inputs, fx.strategy(), config)

    def weight(day: dt.date, code: str) -> float:
        frame = artifacts.actuals.filter(
            (pl.col("trade_date") == day) & (pl.col("ts_code") == code)
        )
        return float(frame["actual_weight"].item())

    def shares(day: dt.date, code: str) -> float:
        frame = artifacts.actuals.filter(
            (pl.col("trade_date") == day) & (pl.col("ts_code") == code)
        )
        return float(frame["shares"].item())

    assert shares(FIRST_EXEC, "AAA") == shares(dt.date(2024, 1, 19), "AAA")
    assert weight(dt.date(2024, 1, 19), "AAA") > weight(FIRST_EXEC, "AAA")
    assert weight(dt.date(2024, 1, 19), "BBB") < weight(FIRST_EXEC, "BBB")

    between = artifacts.trades.filter(
        (pl.col("exec_date") > FIRST_EXEC)
        & (pl.col("exec_date") < SECOND_EXEC)
    )
    assert between.height == 0


def test_stale_close_carries_five_days_then_writes_off(
    config: ExperimentConfig,
) -> None:
    artifacts = run_backtest(fx.inputs(stale_bbb=True), fx.strategy(), config)

    carried = artifacts.actuals.filter(
        (pl.col("ts_code") == "BBB")
        & pl.col("trade_date").is_between(fx.STALE_FROM, dt.date(2024, 1, 22))
    )
    assert carried.height == 5
    assert carried["is_stale"].all()
    assert carried["close"].n_unique() == 1

    stale_days = artifacts.daily.filter(
        pl.col("trade_date").is_between(fx.STALE_FROM, dt.date(2024, 1, 22))
    )
    assert stale_days["stale_positions"].to_list() == [1] * 5

    write_day = artifacts.daily.filter(
        pl.col("trade_date") == fx.ZERO_WRITE_DATE
    )
    assert write_day["zero_written"].to_list() == [["BBB"]]
    assert write_day["stale_positions"].item() == 0
    assert (
        artifacts.actuals.filter(
            (pl.col("trade_date") == fx.ZERO_WRITE_DATE)
            & (pl.col("ts_code") == "BBB")
        ).height
        == 0
    )

    before = artifacts.daily.filter(
        pl.col("trade_date") == dt.date(2024, 1, 22)
    )["nav"].item()
    assert write_day["nav"].item() < 0.7 * before

    written_off = artifacts.daily.filter(pl.col("zero_written").list.len() > 0)
    assert written_off.height == 1


def test_target_and_actual_cvar_are_separate_measurements(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    artifacts = run_backtest(inputs, fx.strategy(), config)
    audit = artifacts.cvar_audit
    assert audit.columns == [
        "signal_date",
        "budget",
        "target_cvar",
        "actual_cvar",
        "target_violation",
        "actual_violation",
    ]

    solved = artifacts.solves.select(
        "signal_date", "cvar_budget", "cvar_budget_violation"
    )
    for row, solve in zip(
        audit.iter_rows(named=True),
        solved.iter_rows(named=True),
        strict=True,
    ):
        assert row["signal_date"] == solve["signal_date"]
        assert row["budget"] == pytest.approx(solve["cvar_budget"])
        assert row["target_cvar"] <= (
            solve["cvar_budget"] + solve["cvar_budget_violation"] + 1e-12
        )
        assert row["actual_cvar"] is not None
        assert row["target_violation"] == pytest.approx(
            max(0.0, row["target_cvar"] - row["budget"])
        )

    signal = SECOND_SIGNAL
    target_assets = tuple(
        artifacts.targets.filter(pl.col("signal_date") == signal)["ts_code"]
    )
    scenarios = build_scenarios(
        fx.panel(),
        target_assets,
        signal,
        config.cvar.scenarios,
        config.candidates.scenario_validity_min_ratio,
    )
    executed = artifacts.actuals.filter(pl.col("trade_date") == SECOND_EXEC)
    weights = np.array(
        [
            float(
                executed.filter(pl.col("ts_code") == code)["actual_weight"].item()
            )
            for code in target_assets
        ]
    )
    recorded = audit.filter(pl.col("signal_date") == signal)["actual_cvar"].item()
    assert recorded == pytest.approx(
        empirical_cvar(scenarios.returns @ weights, config.cvar.alpha), abs=1e-4
    )

    blocked_panel = fx.panel()
    blocked = pl.col("trade_date") == SECOND_EXEC
    blocked_panel = blocked_panel.with_columns(
        pl.when(blocked & (pl.col("ts_code") == "BBB"))
        .then(None)
        .otherwise(pl.col("vwap"))
        .alias("vwap"),
        pl.when(blocked & (pl.col("ts_code") == "BBB"))
        .then(0.0)
        .otherwise(pl.col("volume"))
        .alias("volume"),
        pl.when(blocked & (pl.col("ts_code") == "BBB"))
        .then(0.0)
        .otherwise(pl.col("amt"))
        .alias("amt"),
    )
    deviated = run_backtest(
        fx.inputs(panel_frame=blocked_panel), fx.strategy(), config
    )
    base_row = audit.filter(pl.col("signal_date") == signal).row(0, named=True)
    deviated_row = deviated.cvar_audit.filter(
        pl.col("signal_date") == signal
    ).row(0, named=True)
    assert deviated_row["target_cvar"] == pytest.approx(base_row["target_cvar"])
    assert deviated_row["actual_cvar"] < base_row["actual_cvar"] - 5e-4


def test_identical_runs_reproduce_frames_and_manifest(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    first = run_backtest(inputs, fx.strategy(), config)
    second = run_backtest(inputs, fx.strategy(), config)

    for name in ("daily", "targets", "actuals", "trades", "solves", "cvar_audit"):
        assert_frame_equal(getattr(first, name), getattr(second, name))

    assert first.manifest == second.manifest
    assert first.manifest.content_hash == second.manifest.content_hash
    assert first.manifest.byte_size == second.manifest.byte_size
    assert first.manifest.row_count == second.manifest.row_count
    assert first.manifest.date_range == (fx.WINDOW_START, fx.FINAL_EXEC)


def test_reference_returns_value_close_and_ignore_costs() -> None:
    returns, dates = fx.reference_series()
    days = [day for day in fx.trading_days() if day <= fx.WINDOW_END]
    assert len(dates) == len(days) == returns.size
    assert list(dates) == days

    # Cash until the first in-window execution, then entry at the VWAP.
    assert returns[0] == 0.0
    assert returns[days.index(dt.date(2024, 1, 8))] == pytest.approx(
        0.0, abs=1e-12
    )

    # 2024-01-09: equal weight, no costs, valued at the close.
    jan9 = days.index(dt.date(2024, 1, 9))
    expected = 0.5 * fx.daily_rate("AAA", jan9) + 0.5 * fx.daily_rate(
        "BBB", jan9
    )
    assert expected == pytest.approx(-0.0025, abs=1e-12)
    assert returns[jan9] == pytest.approx(expected, abs=1e-12)

    # The basket is buy-and-hold between rebalances, so it drifts away from
    # equal weight while still earning the assets' close-to-close returns.
    last = days.index(fx.WINDOW_END)
    equal_weight = 0.5 * fx.daily_rate(
        "AAA", last
    ) + 0.5 * fx.daily_rate("BBB", last)
    assert returns[last] == pytest.approx(equal_weight, rel=1e-2)


def test_reference_returns_is_required(
    config: ExperimentConfig,
) -> None:
    with pytest.raises(ValueError, match="reference_returns"):
        run_backtest(
            fx.inputs(reference_returns=None),
            fx.strategy(),
            config,
        )


def test_reference_daily_returns_rejects_an_empty_window() -> None:
    with pytest.raises(ValueError, match="no trading day"):
        reference_daily_returns(
            fx.panel(),
            fx.calendar(),
            fx.scores(),
            start=dt.date(2024, 2, 1),
            end=dt.date(2024, 2, 2),
            candidates=2,
            model=fx.MODEL,
        )
