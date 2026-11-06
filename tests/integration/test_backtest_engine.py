"""Weekly walk-forward engine: point-in-time decisions and execution (Task 4).

The fixture (see :mod:`backtest_fixtures`) is a three-asset, four-week market
with Friday signals and Monday executions. The tests pin the properties the
design makes load-bearing:

* the signal path reads only data dated on or before its signal date;
* the scenario matrix and the budget stop on that date;
* price drift between two signal dates moves the pre-trade weights;
* a missing close is carried for at most five trading days, then written off;
* the budget scale is fitted once per month on data before the retrain date and
  frozen for the month, and ``scale_history_end`` caps the window in a backtest;
* a signal date without usable scores holds the book instead of liquidating it;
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
from cvar_portfolio.backtest.ledger import PortfolioLedger, Position
from cvar_portfolio.config import ExperimentConfig
from cvar_portfolio.risk import (
    BudgetGrid,
    build_scenarios,
    calibrate_budget_scale,
    empirical_cvar,
)

FIRST_SIGNAL = dt.date(2024, 1, 12)
SECOND_SIGNAL = dt.date(2024, 1, 19)
THIRD_SIGNAL = dt.date(2024, 1, 26)
FIRST_EXEC = dt.date(2024, 1, 15)
SECOND_EXEC = dt.date(2024, 1, 22)
THIRD_EXEC = dt.date(2024, 1, 29)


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
        "scale",
        "scale_as_of",
        "scale_rows",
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
    # The unfilled buy removes most of the book's loss tail, so the executed
    # CVaR drops well below what was targeted -- measured against the same book
    # it is a separate quantity, not a restatement of ``target_cvar``.
    assert base_row["actual_cvar"] > 0.0
    assert deviated_row["actual_cvar"] < 0.8 * base_row["actual_cvar"]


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


# --------------------------------------------------------------------------- #
# Budget scale window (design §11.3): training window only, monthly freeze
# --------------------------------------------------------------------------- #
def _probe_reference(
    shock_from: dt.date | None = None, shock: float = -0.5
) -> tuple[np.ndarray, tuple[dt.date, ...]]:
    """A reference series whose losses deepen over time.

    The median rolling CVaR therefore grows with the length of the window, so a
    scale fitted on a longer history is measurably different from one fitted on
    a shorter history. This makes "which observations produced this budget"
    observable instead of coincidental.

    Args:
        shock_from: When given, every return dated on or after it is replaced by
            ``shock``, which models observations that arrive after a signal.
        shock: Replacement return.
    """
    days = tuple(day for day in fx.trading_days() if day <= fx.WINDOW_END)
    values = np.array([-0.001 * (index + 1) for index in range(len(days))])
    if shock_from is not None:
        values = np.array(
            [
                shock if day >= shock_from else value
                for day, value in zip(days, values, strict=True)
            ]
        )
    return values, days


def _scale_oracle(
    config: ExperimentConfig, stop: int, shock_from: dt.date | None = None
) -> float:
    """Independently calibrate the scale on the first ``stop`` probe returns."""
    grid = BudgetGrid.from_config(config)
    returns, dates = _probe_reference(shock_from=shock_from)
    return calibrate_budget_scale(returns[:stop], grid, dates=dates[:stop]).scale


def _audit_by_signal(
    artifacts: BacktestArtifacts,
) -> dict[dt.date, dict[str, object]]:
    return {
        row["signal_date"]: row for row in artifacts.cvar_audit.iter_rows(named=True)
    }


def test_monthly_scale_is_fitted_once_at_the_first_signal_of_the_month(
    config: ExperimentConfig,
) -> None:
    returns, dates = _probe_reference()
    inputs = replace(fx.inputs(), reference_returns=returns, reference_dates=dates)
    artifacts = run_backtest(inputs, fx.strategy(), config)

    audit = _audit_by_signal(artifacts)
    expected = _scale_oracle(config, stop=8)  # 2024-01-02 .. 2024-01-11
    for day in fx.WINDOW_SIGNALS:
        assert audit[day]["scale"] == pytest.approx(expected, rel=1e-12)
        assert audit[day]["scale_as_of"] == dt.date(2024, 1, 11)
        assert audit[day]["scale_rows"] == 8

    # A weekly refit re-reads the reference series at every signal date, so the
    # mid-month scale is a strictly different number.
    weekly = run_backtest(inputs, fx.strategy(scale_refit="weekly"), config)
    weekly_audit = _audit_by_signal(weekly)
    assert weekly_audit[FIRST_SIGNAL]["scale"] == pytest.approx(expected, rel=1e-12)
    assert weekly_audit[THIRD_SIGNAL]["scale"] != pytest.approx(expected, rel=1e-9)
    assert weekly_audit[THIRD_SIGNAL]["scale_rows"] > weekly_audit[FIRST_SIGNAL][
        "scale_rows"
    ]
    # The frozen month therefore spends a different budget than the weekly refit.
    assert audit[THIRD_SIGNAL]["budget"] != pytest.approx(
        weekly_audit[THIRD_SIGNAL]["budget"], rel=1e-9
    )


def test_reference_returns_after_the_month_anchor_cannot_move_the_scale(
    config: ExperimentConfig,
) -> None:
    returns, dates = _probe_reference()
    shocked, shocked_dates = _probe_reference(shock_from=dt.date(2024, 1, 16))
    base = run_backtest(
        replace(fx.inputs(), reference_returns=returns, reference_dates=dates),
        fx.strategy(),
        config,
    )
    perturbed = run_backtest(
        replace(
            fx.inputs(), reference_returns=shocked, reference_dates=shocked_dates
        ),
        fx.strategy(),
        config,
    )

    assert_frame_equal(base.cvar_audit, perturbed.cvar_audit)
    assert_frame_equal(base.targets, perturbed.targets)
    assert_frame_equal(base.solves, perturbed.solves)
    assert_frame_equal(base.daily, perturbed.daily)


def test_scale_history_end_caps_the_reference_window(
    config: ExperimentConfig,
) -> None:
    shocked, shocked_dates = _probe_reference(shock_from=dt.date(2024, 1, 11))
    capped_inputs = replace(
        fx.inputs(),
        reference_returns=shocked,
        reference_dates=shocked_dates,
        scale_history_end=dt.date(2024, 1, 11),
    )
    capped = run_backtest(capped_inputs, fx.strategy(), config)

    audit = _audit_by_signal(capped)
    expected = _scale_oracle(config, stop=7, shock_from=dt.date(2024, 1, 11))
    normal = BudgetGrid.from_config(
        config, fx.strategy().multipliers
    ).multipliers[config.states.state_index("normal")]
    for day in fx.WINDOW_SIGNALS:
        assert audit[day]["scale"] == pytest.approx(expected, rel=1e-12)
        assert audit[day]["scale_as_of"] < dt.date(2024, 1, 11)
        assert audit[day]["scale_rows"] == 7
        assert audit[day]["budget"] == pytest.approx(expected * normal, rel=1e-12)

    # The cap alone excludes the later observations: the same series without it
    # reads them and produces a different scale.
    uncapped = run_backtest(
        replace(
            fx.inputs(), reference_returns=shocked, reference_dates=shocked_dates
        ),
        fx.strategy(),
        config,
    )
    assert _audit_by_signal(uncapped)[THIRD_SIGNAL]["scale"] != pytest.approx(
        expected, rel=1e-9
    )


# --------------------------------------------------------------------------- #
# Missing scores (design §18): hold the book, count the fallback
# --------------------------------------------------------------------------- #
def test_a_signal_date_without_scores_holds_the_book_unchanged(
    config: ExperimentConfig,
) -> None:
    scores = fx.scores().filter(pl.col("signal_date") != SECOND_SIGNAL)
    artifacts = run_backtest(
        replace(fx.inputs(), scores=scores), fx.strategy(), config
    )

    solve = artifacts.solves.filter(
        pl.col("signal_date") == SECOND_SIGNAL
    ).row(0, named=True)
    assert solve["solver_status"] == "no_signal_data"
    assert "score" in solve["fallback_reason"]
    assert fx.MODEL in solve["fallback_reason"]

    # No target is produced, so nothing is executed and the book is untouched.
    assert (
        artifacts.targets.filter(pl.col("signal_date") == SECOND_SIGNAL).height == 0
    )
    assert artifacts.trades.filter(pl.col("exec_date") == SECOND_EXEC).height == 0

    before = artifacts.actuals.filter(
        pl.col("trade_date") == SECOND_SIGNAL
    ).sort("ts_code")
    after = artifacts.actuals.filter(pl.col("trade_date") == SECOND_EXEC).sort(
        "ts_code"
    )
    assert before.height == 2
    assert_frame_equal(
        before.select("ts_code", "shares"), after.select("ts_code", "shares")
    )

    # The fallback is emitted and counted once per affected signal date.
    assert (
        artifacts.solves.filter(
            pl.col("solver_status") == "no_signal_data"
        ).height
        == 1
    )


def test_nonfinite_scores_are_dropped_from_the_ranking_and_counted(
    config: ExperimentConfig,
) -> None:
    scores = fx.scores().with_columns(
        pl.when(
            (pl.col("signal_date") == FIRST_SIGNAL) & (pl.col("ts_code") == "CCC")
        )
        .then(None)
        .otherwise(pl.col("score_percentile"))
        .alias("score_percentile")
    )
    artifacts = run_backtest(
        replace(fx.inputs(), scores=scores), fx.strategy(), config
    )

    solve = artifacts.solves.filter(
        pl.col("signal_date") == FIRST_SIGNAL
    ).row(0, named=True)
    assert solve["solver_status"] != "no_signal_data"
    assert "dropped_nonfinite_scores=1" in solve["fallback_reason"]

    candidates = artifacts.targets.filter(
        (pl.col("signal_date") == FIRST_SIGNAL) & pl.col("can_increase")
    )
    assert sorted(candidates["ts_code"]) == ["AAA", "BBB"]


def test_a_signal_date_whose_scores_are_all_nonfinite_falls_back(
    config: ExperimentConfig,
) -> None:
    scores = fx.scores().with_columns(
        pl.when(pl.col("signal_date") == THIRD_SIGNAL)
        .then(None)
        .otherwise(pl.col("score_percentile"))
        .alias("score_percentile")
    )
    artifacts = run_backtest(
        replace(fx.inputs(), scores=scores), fx.strategy(), config
    )

    solve = artifacts.solves.filter(
        pl.col("signal_date") == THIRD_SIGNAL
    ).row(0, named=True)
    assert solve["solver_status"] == "no_signal_data"
    assert "dropped_nonfinite_scores=3" in solve["fallback_reason"]
    assert artifacts.trades.filter(pl.col("exec_date") == THIRD_EXEC).height == 0
    assert_frame_equal(
        artifacts.actuals.filter(pl.col("trade_date") == THIRD_SIGNAL)
        .sort("ts_code")
        .select("ts_code", "shares"),
        artifacts.actuals.filter(pl.col("trade_date") == THIRD_EXEC)
        .sort("ts_code")
        .select("ts_code", "shares"),
    )


# --------------------------------------------------------------------------- #
# Optimisation candidate set (design §7.2)
# --------------------------------------------------------------------------- #
def _panel_without_returns(
    panel: pl.DataFrame, code: str, start: dt.date, end: dt.date
) -> pl.DataFrame:
    """Blank the ``pct_chg`` of ``code`` inside ``[start, end]``."""
    mask = (pl.col("ts_code") == code) & pl.col("trade_date").is_between(start, end)
    return panel.with_columns(
        pl.when(mask).then(None).otherwise(pl.col("pct_chg")).alias("pct_chg")
    )


def _invalid_aaa_panel() -> pl.DataFrame:
    """``AAA`` has no usable return on 5 of the 6 scenarios ending 2024-01-19."""
    return _panel_without_returns(
        fx.panel(), "AAA", dt.date(2024, 1, 15), SECOND_SIGNAL
    )


def test_scenario_invalid_candidate_is_dropped_and_backfilled(
    config: ExperimentConfig,
) -> None:
    artifacts = run_backtest(
        fx.inputs(panel_frame=_invalid_aaa_panel()), fx.strategy(), config
    )

    solve = artifacts.solves.filter(
        pl.col("signal_date") == SECOND_SIGNAL
    ).row(0, named=True)
    assert solve["solver_status"] not in ("no_signal_data", "no_candidates")

    rows = artifacts.targets.filter(pl.col("signal_date") == SECOND_SIGNAL)
    assert rows["ts_code"].n_unique() == rows.height
    assert set(rows["ts_code"]) == {"AAA", "BBB", "CCC"}

    # ``AAA`` is dropped, ``BBB`` keeps its rank and ``CCC`` -- the next ranked
    # eligible asset -- backfills the second slot exactly once.
    candidates = rows.filter(pl.col("can_increase"))
    assert sorted(candidates["ts_code"]) == ["BBB", "CCC"]
    assert candidates["target_weight"].min() > 0.0


def test_scenario_invalid_holding_is_forced_to_zero_until_sold(
    config: ExperimentConfig,
) -> None:
    artifacts = run_backtest(
        fx.inputs(panel_frame=_invalid_aaa_panel()), fx.strategy(), config
    )

    rows = artifacts.targets.filter(
        (pl.col("signal_date") == SECOND_SIGNAL) & (pl.col("ts_code") == "AAA")
    )
    assert rows.height == 1
    target = rows.row(0, named=True)
    assert target["target_weight"] == pytest.approx(0.0, abs=1e-12)
    assert target["is_incumbent"] is True
    assert target["can_increase"] is False

    # The asset stays in the ledger until the execution day sells it.
    held = artifacts.actuals.filter(
        (pl.col("trade_date") == SECOND_SIGNAL) & (pl.col("ts_code") == "AAA")
    )
    assert held.height == 1
    assert held["shares"].item() > 0.0
    sold = artifacts.trades.filter(
        (pl.col("exec_date") == SECOND_EXEC)
        & (pl.col("ts_code") == "AAA")
        & (pl.col("side") == "sell")
    )
    assert sold.height == 1
    assert sold["filled_notional"].item() > 0.0
    assert (
        artifacts.actuals.filter(
            (pl.col("trade_date") == SECOND_EXEC) & (pl.col("ts_code") == "AAA")
        ).height
        == 0
    )


def _scores_with_lagging_bbb() -> pl.DataFrame:
    """Push ``BBB`` below ``CCC`` on the third signal date."""
    return fx.scores().with_columns(
        pl.when(
            (pl.col("signal_date") == THIRD_SIGNAL) & (pl.col("ts_code") == "BBB")
        )
        .then(0.1)
        .otherwise(pl.col("score_percentile"))
        .alias("score_percentile")
    )


def test_holding_outside_the_top_n_is_scored_zero_and_capped(
    config: ExperimentConfig,
) -> None:
    inputs = replace(fx.inputs(), scores=_scores_with_lagging_bbb())
    artifacts = run_backtest(inputs, fx.strategy(), config)

    rows = artifacts.targets.filter(pl.col("signal_date") == THIRD_SIGNAL)
    incumbent = rows.filter(pl.col("ts_code") == "BBB").row(0, named=True)
    assert incumbent["is_incumbent"] is True
    assert incumbent["can_increase"] is False
    assert sorted(rows.filter(pl.col("can_increase"))["ts_code"]) == ["AAA", "CCC"]

    held_fraction = artifacts.actuals.filter(
        (pl.col("trade_date") == THIRD_SIGNAL) & (pl.col("ts_code") == "BBB")
    )["actual_weight"].item()
    assert incumbent["target_weight"] <= held_fraction + 1e-9

    # The request itself carries the zero score, so the objective cannot reward
    # buying a name that fell out of the model's top N.
    view = AsOfView.from_inputs(inputs, THIRD_SIGNAL)
    book = PortfolioLedger(
        trade_date=THIRD_SIGNAL,
        cash=0.5,
        positions=(Position(ts_code="BBB", shares=0.05, last_price=10.0),),
    )
    plan = plan_signal(
        view,
        book,
        fx.strategy(),
        config,
        BudgetGrid.from_config(config),
        ReferenceSeries(
            returns=inputs.reference_returns, dates=inputs.reference_dates
        ),
        scale_anchor=THIRD_SIGNAL,
    )
    assert plan.request is not None
    index = plan.request.assets.index("BBB")
    assert plan.request.scores[index] == 0.0
    assert not plan.request.can_increase[index]


def test_static_normal_budget_equals_scale_times_normal_multiplier(
    config: ExperimentConfig,
) -> None:
    strategy = fx.strategy(dynamic_budget=False, static_state="normal")
    artifacts = run_backtest(fx.inputs(), strategy, config)

    grid = BudgetGrid.from_config(config, strategy.multipliers)
    normal = grid.multipliers[config.states.state_index("normal")]
    audit = artifacts.cvar_audit
    assert audit.height == len(fx.WINDOW_SIGNALS)
    assert artifacts.solves.height == len(fx.WINDOW_SIGNALS)
    for solve, scale in zip(
        artifacts.solves.iter_rows(named=True),
        audit["scale"].to_list(),
        strict=True,
    ):
        assert solve["cvar_budget"] == pytest.approx(scale * normal, rel=1e-12)


# --------------------------------------------------------------------------- #
# Regime source (design §14.2): the rule baseline arm of the regime table
# --------------------------------------------------------------------------- #
def _first_solve_probabilities(
    inputs: BacktestInputs, config: ExperimentConfig, strategy
) -> tuple[float, ...]:
    """Probabilities the engine records for the first in-window solve.

    The book is all cash before the first execution, so replaying
    ``plan_signal`` on an empty ledger at the first window signal reproduces
    the engine's first decision exactly.
    """
    signal = fx.WINDOW_SIGNALS[0]
    plan = plan_signal(
        AsOfView.from_inputs(inputs, signal),
        PortfolioLedger(trade_date=signal, cash=1.0, positions=()),
        strategy,
        config,
        BudgetGrid.from_config(config, strategy.multipliers),
        ReferenceSeries(
            returns=inputs.reference_returns, dates=inputs.reference_dates
        ),
        scale_anchor=signal,
    )
    return tuple(float(value) for value in plan.probabilities)


def test_rule_regime_source_replaces_the_hmm_probabilities(
    config: ExperimentConfig, inputs: BacktestInputs
) -> None:
    hmm_strategy = fx.strategy()
    rule_strategy = fx.strategy(regime_source="rule")
    hmm = run_backtest(inputs, hmm_strategy, config)
    rule = run_backtest(inputs, rule_strategy, config)

    # The rule arm is the opposite one-hot of the HMM arm in the fixture, so the
    # first solve of each run must report exactly that pair of vectors.
    assert _first_solve_probabilities(inputs, config, hmm_strategy) == (
        0.0,
        1.0,
        0.0,
    )
    assert _first_solve_probabilities(inputs, config, rule_strategy) == (
        1.0,
        0.0,
        0.0,
    )

    # Different state probabilities produce a different budget and state-weighted
    # cash floor / stock cap, hence at least one different target weight.
    joined = hmm.targets.select(
        "signal_date", "ts_code", "target_weight"
    ).join(
        rule.targets.select("signal_date", "ts_code", "target_weight"),
        on=["signal_date", "ts_code"],
        suffix="_rule",
    )
    assert joined.height == hmm.targets.height == rule.targets.height
    differing = joined.filter(
        (pl.col("target_weight") - pl.col("target_weight_rule")).abs() > 1e-9
    )
    assert differing.height > 0


def test_rule_regime_source_requires_the_rule_columns(
    config: ExperimentConfig,
) -> None:
    without_rule = fx.regime().drop(
        "rule_p_low", "rule_p_normal", "rule_p_stress"
    )
    inputs = replace(fx.inputs(), regime=without_rule)
    with pytest.raises(ValueError, match="rule_p_stress"):
        run_backtest(inputs, fx.strategy(regime_source="rule"), config)


def test_rule_regime_source_rejects_a_null_rule_probability(
    config: ExperimentConfig,
) -> None:
    """A null ``rule_p_*`` cell is an invalid value, not a ``TypeError`` crash.

    The real ``regime_probabilities.parquet`` carries 54 warm-up rows with null
    rule probabilities, so the message a user sees matters: the engine must
    report the signal date and the offending values.
    """
    null_date = fx.WINDOW_SIGNALS[0]
    regime = fx.regime().with_columns(
        pl.when(pl.col("signal_date") == null_date)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.col("rule_p_normal"))
        .alias("rule_p_normal")
    )
    inputs = replace(fx.inputs(), regime=regime)

    with pytest.raises(ValueError, match=f"regime probabilities at {null_date}"):
        run_backtest(inputs, fx.strategy(regime_source="rule"), config)

    # The HMM arm never reads the rule columns, so the same frame runs normally.
    hmm = run_backtest(inputs, fx.strategy(), config)
    assert hmm.solves.height == len(fx.WINDOW_SIGNALS)


def test_unknown_regime_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="regime_source"):
        fx.strategy(regime_source="rolling")
    with pytest.raises(TypeError, match="regime_source"):
        fx.strategy(regime_source=1)


# --------------------------------------------------------------------------- #
# Reference basket valuation
# --------------------------------------------------------------------------- #
def test_reference_basket_writes_off_a_stale_price_after_five_days() -> None:
    removed = (pl.col("ts_code") == "BBB") & (pl.col("trade_date") >= fx.STALE_FROM)
    panel = fx.panel().with_columns(
        pl.when(removed).then(None).otherwise(pl.col("close")).alias("close"),
        pl.when(removed).then(None).otherwise(pl.col("vwap")).alias("vwap"),
    )
    # One signal only, so the basket is held across the stale window instead of
    # being re-entered at a fresh VWAP.
    calendar = fx.calendar().with_columns(
        (pl.col("trade_date") == fx.SIGNAL_DATES[0]).alias("is_signal_date")
    )
    returns = reference_daily_returns(
        panel,
        calendar,
        fx.scores(),
        start=fx.TRADING_START,
        end=fx.WINDOW_END,
        candidates=2,
        model=fx.MODEL,
    )
    days = [
        day
        for day in fx.trading_days()
        if fx.TRADING_START <= day <= fx.WINDOW_END
    ]
    assert returns.size == len(days)

    carried = days.index(dt.date(2024, 1, 22))
    written = days.index(fx.ZERO_WRITE_DATE)
    assert returns[carried] > -0.05
    assert returns[written] < -0.2


def test_validation_signals_read_the_scale_from_their_fold_training_window(
    config: ExperimentConfig,
) -> None:
    """A validation fold's budget must not be fitted on its own evaluation year.

    Design §11.3 calibrates each fold's ``m`` on that fold's training period.
    Before the fix the adapter passed no cap at all, so every signal of a
    validation year re-read the scale up to its own month and the budget became
    partly adaptive to the period under evaluation.
    """
    returns, dates = _probe_reference(shock_from=dt.date(2024, 1, 11))
    fold_start = dt.date(2024, 1, 11)
    folds = replace(
        config.folds,
        definitions=(
            *(
                replace(fold, validate_start=fold_start, validate_end=dt.date(2024, 1, 31))
                for fold in config.folds.definitions[:1]
            ),
        ),
    )
    folded = replace(config, folds=folds)

    capped = run_backtest(
        replace(fx.inputs(), reference_returns=returns, reference_dates=dates),
        fx.strategy(),
        folded,
    )
    audit = _audit_by_signal(capped)
    expected = _scale_oracle(folded, stop=7, shock_from=dt.date(2024, 1, 11))
    for day in fx.WINDOW_SIGNALS:
        assert audit[day]["scale"] == pytest.approx(expected, rel=1e-12)
        assert audit[day]["scale_as_of"] == dt.date(2024, 1, 10)
        assert audit[day]["scale_rows"] == 7

    # The same window without a covering fold is the locked final test: the
    # month anchor alone bounds it, so the 2024-01-11 observation enters.
    final_test = run_backtest(
        replace(fx.inputs(), reference_returns=returns, reference_dates=dates),
        fx.strategy(),
        config,
    )
    assert _audit_by_signal(final_test)[FIRST_SIGNAL]["scale_rows"] == 8
    assert _audit_by_signal(final_test)[FIRST_SIGNAL]["scale_as_of"] == dt.date(
        2024, 1, 11
    )
