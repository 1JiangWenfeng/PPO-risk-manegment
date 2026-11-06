"""Risk-first metric conventions pinned on hand-calculated paths (design §15).

Every expected number here is either hand-computed from the published formula
or read directly off a hand-built NAV path, so a silent change of sign,
annualisation base or week grouping breaks a test instead of a report table.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.evaluation.metrics import (
    MetricSet,
    build_weekly_returns,
    compute_metrics,
)
from cvar_portfolio.risk import empirical_cvar

DAY = dt.timedelta(days=1)


def _frame(
    dates: list[dt.date],
    navs: list[float],
    returns: list[float],
    *,
    cash_ratio: float = 0.5,
    cost: float = 0.0,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "trade_date": dates,
            "nav": [float(value) for value in navs],
            "daily_return": [float(value) for value in returns],
            "cash": [cash_ratio * float(value) for value in navs],
            "cost": [float(cost)] * len(dates),
        },
        schema_overrides={"trade_date": pl.Date},
    )


def _path(
    returns: list[float],
    *,
    nav0: float = 1.0,
    start: dt.date = dt.date(2024, 1, 1),
    dates: list[dt.date] | None = None,
    cash_ratio: float = 0.5,
    cost: float = 0.0,
) -> pl.DataFrame:
    """Daily frame whose NAV compounds ``returns`` from ``nav0``."""
    navs: list[float] = []
    nav = nav0
    for value in returns:
        nav *= 1.0 + value
        navs.append(nav)
    if dates is None:
        dates = [start + index * DAY for index in range(len(returns))]
    return _frame(dates, navs, returns, cash_ratio=cash_ratio, cost=cost)


def _nav_path(
    navs: list[float], *, start: dt.date = dt.date(2024, 1, 1)
) -> pl.DataFrame:
    """Daily frame read off a hand-written NAV path; day one earns 0%."""
    returns = [0.0] + [
        navs[index] / navs[index - 1] - 1.0 for index in range(1, len(navs))
    ]
    dates = [start + index * DAY for index in range(len(navs))]
    return _frame(dates, navs, returns)


def _calendar(daily: pl.DataFrame, week_ids: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {"trade_date": daily["trade_date"], "week_id": week_ids},
        schema_overrides={"trade_date": pl.Date, "week_id": pl.String},
    )


def _one_week(daily: pl.DataFrame) -> pl.DataFrame:
    return build_weekly_returns(daily, _calendar(daily, ["W"] * daily.height))


def _trades(rows: list[tuple[dt.date, str, float]]) -> pl.DataFrame:
    """Trade ledger with one non-negative ``filled_notional`` row per leg."""
    return pl.DataFrame(
        {
            "exec_date": [row[0] for row in rows],
            "side": [row[1] for row in rows],
            "filled_notional": [row[2] for row in rows],
        },
        schema_overrides={"exec_date": pl.Date},
    )


def test_realized_cvar_is_a_positive_loss_on_a_losing_path() -> None:
    # Sorted: -0.10, -0.02, 0.01, 0.03. quantile(0.05) = -0.088, so the tail
    # is the single -10% day and the reported CVaR is +0.10, not -0.10.
    daily = _path([0.01, -0.02, 0.03, -0.10])

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.realized_daily_cvar == pytest.approx(0.10)
    assert metrics.realized_daily_cvar > 0.0
    assert metrics.worst_daily_return == pytest.approx(-0.10)
    assert metrics.n_days == 4
    assert metrics.start == dt.date(2024, 1, 1)
    assert metrics.end == dt.date(2024, 1, 4)


def test_metric_set_names_the_confidence_level_it_was_computed_at() -> None:
    """The realised CVaR field carries the level and window it used.

    The robustness arms of the matrix reuse this path at ``alpha=0.90`` and a
    100-day window, so a field named for 95% and 252 days would mislabel the
    report table built straight from ``metrics.json``. The two alphas must give
    different numbers here, otherwise the equality below could hold for a value
    computed at the wrong level.
    """
    returns = [
        0.01,
        -0.02,
        0.03,
        -0.10,
        0.04,
        -0.06,
        0.02,
        -0.03,
        -0.05,
        0.01,
        0.02,
        -0.01,
    ]
    daily = _path(returns)
    expected = empirical_cvar(np.array(returns), 0.90)
    # 90% averages the two worst days (-10%, -6%), 95% only the worst (-10%):
    # computing at 0.95 while claiming 0.90 would report 0.10 instead of 0.08.
    assert empirical_cvar(np.array(returns), 0.95) == pytest.approx(0.10)
    assert expected == pytest.approx(0.08)

    metrics = compute_metrics(
        daily, _one_week(daily), cvar_alpha=0.90, cvar_window=100
    )

    assert metrics.cvar_alpha == pytest.approx(0.90)
    assert metrics.cvar_window == 100
    assert metrics.realized_daily_cvar == pytest.approx(expected)
    names = [field.name for field in dataclasses.fields(MetricSet)]
    assert [name for name in names if "cvar_95" in name] == []


def test_max_drawdown_and_duration_stop_at_recovery() -> None:
    # 100 -> 90 -> 95 -> 100: trough is day 1, recovery day 3, 3 days of drawdown.
    recovered = _nav_path([100.0, 90.0, 95.0, 100.0])

    metrics = compute_metrics(recovered, _one_week(recovered))

    assert metrics.max_drawdown == pytest.approx(0.10)
    assert metrics.max_drawdown_duration == 3


def test_max_drawdown_duration_runs_to_the_final_day_without_recovery() -> None:
    # 100 -> 90 -> 80: the peak is day 0, nothing recovers, so the duration is
    # counted to the final day (2 trading days later).
    unrecovered = _nav_path([100.0, 90.0, 80.0])

    metrics = compute_metrics(unrecovered, _one_week(unrecovered))

    assert metrics.max_drawdown == pytest.approx(0.20)
    assert metrics.max_drawdown_duration == 2


def test_annualisation_identity_on_a_252_day_ten_percent_path() -> None:
    growth = 1.1 ** (1.0 / 251.0) - 1.0
    daily = _path([0.0] + [growth] * 251)

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.n_days == 252
    assert daily["nav"][-1] == pytest.approx(1.1)
    # 252 valued days cancel the annualisation exponent exactly.
    assert metrics.annualized_return_net == pytest.approx(0.10)


def test_gross_return_adds_the_deducted_costs_back_to_the_terminal_nav() -> None:
    growth = 1.1 ** (1.0 / 251.0) - 1.0
    daily = _path([0.0] + [growth] * 251, cost=0.001)

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.cumulative_cost == pytest.approx(0.252)
    # Gross terminal value is nav_end plus the costs already deducted from it.
    assert metrics.annualized_return_gross == pytest.approx(1.1 + 0.252 - 1.0)


def test_sharpe_sortino_and_calmar_on_a_two_value_fixture() -> None:
    returns = np.array([0.02, -0.01])
    daily = _path([0.02, -0.01])

    metrics = compute_metrics(daily, _one_week(daily))

    nav = np.array([1.02, 1.02 * 0.99])
    drawdown = (nav[0] - nav[1]) / nav[0]
    annualised_net = (nav[-1] / nav[0]) ** (252.0 / 2.0) - 1.0
    sample_std = float(np.std(returns, ddof=1))
    mean_excess = float(np.mean(returns))
    downside = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))

    assert metrics.annualized_volatility == pytest.approx(sample_std * math.sqrt(252))
    assert metrics.sharpe == pytest.approx(mean_excess / sample_std * math.sqrt(252))
    assert metrics.sortino == pytest.approx(
        mean_excess * 252.0 / (downside * math.sqrt(252))
    )
    assert metrics.calmar == pytest.approx(annualised_net / drawdown)
    assert metrics.max_drawdown == pytest.approx(drawdown)


def test_sharpe_uses_the_per_day_risk_free_rate() -> None:
    daily = _path([0.02, -0.01])
    free = compute_metrics(daily, _one_week(daily), risk_free=0.0)
    charged = compute_metrics(daily, _one_week(daily), risk_free=0.0252)

    excess = np.array([0.02, -0.01]) - 0.0252 / 252.0
    expected = float(np.mean(excess)) / float(np.std([0.02, -0.01], ddof=1))
    assert free.sharpe > charged.sharpe
    assert charged.sharpe == pytest.approx(expected * math.sqrt(252))


def test_calmar_is_zero_and_finite_without_a_drawdown() -> None:
    # A monotonically rising path has no drawdown, so the ratio is undefined;
    # the convention is to report 0.0 rather than inf.
    daily = _path([0.01, 0.02, 0.01])

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.max_drawdown == 0.0
    assert metrics.calmar == 0.0
    assert math.isfinite(metrics.calmar)


def test_sortino_is_zero_and_finite_without_negative_excess_returns() -> None:
    # Every day beats a zero risk-free rate, so the downside deviation is zero
    # and Sortino is undefined; the convention is a finite 0.0.
    daily = _path([0.01, 0.02])

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.sortino == 0.0
    assert math.isfinite(metrics.sortino)


def test_weekly_returns_follow_the_calendar_week_assignment() -> None:
    # Monday 2024-01-01 to Friday 2024-01-05 is one week; Monday 2024-01-08
    # belongs to the next week and must not be folded into the first one.
    dates = [dt.date(2024, 1, day) for day in (1, 2, 3, 4, 5, 8, 9)]
    daily = _path([-0.01, -0.02, 0.0, 0.0, 0.05, 0.10, -0.03], dates=dates)
    calendar = _calendar(
        daily,
        ["2024-W01"] * 5 + ["2024-W02"] * 2,
    )

    weekly = build_weekly_returns(daily, calendar)

    assert weekly.columns == ["week_id", "week_start", "week_end", "week_return"]
    assert weekly["week_id"].to_list() == ["2024-W01", "2024-W02"]
    assert weekly["week_start"].to_list() == [
        dt.date(2024, 1, 1),
        dt.date(2024, 1, 8),
    ]
    assert weekly["week_end"].to_list() == [
        dt.date(2024, 1, 5),
        dt.date(2024, 1, 9),
    ]
    first = 0.99 * 0.98 * 1.0 * 1.0 * 1.05 - 1.0
    second = 1.10 * 0.97 - 1.0
    assert weekly["week_return"].to_list() == [
        pytest.approx(first),
        pytest.approx(second),
    ]

    metrics = compute_metrics(daily, weekly)
    assert metrics.worst_weekly_return == pytest.approx(min(first, second))
    assert metrics.n_weeks == 2


def test_weekly_grouping_never_invents_iso_weeks() -> None:
    # Thursday, Friday and the following Monday share one calendar week id:
    # the grouping must follow the calendar instead of re-deriving ISO weeks.
    dates = [dt.date(2024, 1, 4), dt.date(2024, 1, 5), dt.date(2024, 1, 8)]
    daily = _path([0.01, 0.02, -0.01], dates=dates)
    calendar = _calendar(daily, ["block-7"] * 3)

    weekly = build_weekly_returns(daily, calendar)

    assert weekly.height == 1
    assert weekly["week_id"].to_list() == ["block-7"]
    assert weekly["week_start"].to_list() == [dt.date(2024, 1, 4)]
    assert weekly["week_end"].to_list() == [dt.date(2024, 1, 8)]
    assert weekly["week_return"].to_list()[0] == pytest.approx(
        1.01 * 1.02 * 0.99 - 1.0
    )


def test_weekly_returns_reject_daily_rows_outside_the_calendar() -> None:
    daily = _path([0.01, 0.02])
    calendar = _calendar(daily.head(1), ["2024-W01"])

    with pytest.raises(ValueError, match="calendar"):
        build_weekly_returns(daily, calendar)


def test_weekly_returns_reject_a_null_week_id() -> None:
    daily = _path([0.01, 0.02])
    calendar = pl.DataFrame(
        {"trade_date": daily["trade_date"], "week_id": [None, "W"]},
        schema_overrides={"trade_date": pl.Date, "week_id": pl.String},
    )

    with pytest.raises(ValueError, match="week_id"):
        build_weekly_returns(daily, calendar)


def test_weekly_returns_reject_a_calendar_repeating_a_date() -> None:
    daily = _path([0.01])
    calendar = pl.DataFrame(
        {"trade_date": [daily["trade_date"][0]] * 2, "week_id": ["W", "W"]},
        schema_overrides={"trade_date": pl.Date, "week_id": pl.String},
    )

    with pytest.raises(ValueError, match="repeats"):
        build_weekly_returns(daily, calendar)


def test_weekly_returns_reject_a_daily_frame_repeating_a_date() -> None:
    daily = _path([0.01, 0.02])
    repeated = pl.concat([daily, daily.head(1)])
    calendar = _calendar(daily, ["W", "W"])

    with pytest.raises(ValueError, match="repeats"):
        build_weekly_returns(repeated, calendar)


def test_weekly_frame_outside_the_daily_slice_is_rejected() -> None:
    # A full-sample weekly frame handed to a three-day slice must not let a
    # 2019 week masquerade as the slice's worst week.
    daily = _path([0.01, -0.02, 0.0])
    stale = pl.DataFrame(
        {
            "week_id": ["2019-W01", "2024-W01"],
            "week_start": [dt.date(2018, 12, 31), dt.date(2024, 1, 1)],
            "week_end": [dt.date(2019, 1, 4), dt.date(2024, 1, 3)],
            "week_return": [-0.50, 0.01],
        },
        schema_overrides={"week_start": pl.Date, "week_end": pl.Date},
    )

    # The message names the offending week, not just the daily range.
    with pytest.raises(ValueError, match=r"2018-12-31\.\.2019-01-04"):
        compute_metrics(daily, stale)


def test_weekly_frame_ending_after_the_daily_slice_is_rejected() -> None:
    daily = _path([0.01, 0.0], start=dt.date(2024, 1, 2))
    overrun = pl.DataFrame(
        {
            "week_id": ["2024-W01"],
            "week_start": [dt.date(2024, 1, 2)],
            "week_end": [dt.date(2024, 1, 5)],
            "week_return": [0.01],
        },
        schema_overrides={"week_start": pl.Date, "week_end": pl.Date},
    )

    with pytest.raises(ValueError, match="2024-01-05"):
        compute_metrics(daily, overrun)


def test_three_violation_layers_stay_separate_columns() -> None:
    # Realised layer: a 2-day rolling CVaR of -0.05 against a 0.04 budget.
    daily = _path([-0.05, 0.01, 0.02])
    audit = pl.DataFrame(
        {
            "signal_date": daily["trade_date"][:2],
            "budget": [0.04, 0.04],
            "target_violation": [0.0, 0.0],
            "actual_violation": [0.002, 0.0],
        },
        schema_overrides={"signal_date": pl.Date},
    )

    metrics = compute_metrics(
        daily, _one_week(daily), audit=audit, cvar_window=2
    )

    assert metrics.target_violation_frequency == 0.0
    assert metrics.target_violation_mean == 0.0
    assert metrics.target_violation_max == 0.0

    assert metrics.actual_violation_frequency == pytest.approx(0.5)
    assert metrics.actual_violation_mean == pytest.approx(0.001)
    assert metrics.actual_violation_max == pytest.approx(0.002)

    assert metrics.realized_violation_frequency == pytest.approx(0.5)
    assert metrics.realized_violation_mean == pytest.approx(0.005)
    assert metrics.realized_violation_max == pytest.approx(0.01)

    # Both layers had input data, so a zero here would mean "compliant".
    assert metrics.audit_layers_measured is True
    assert metrics.realized_layer_measured is True


def test_absent_audit_is_reported_as_unmeasured_not_compliant() -> None:
    daily = _path([0.01, -0.02, 0.0])

    metrics = compute_metrics(daily, _one_week(daily), cvar_window=2)

    assert metrics.audit_layers_measured is False
    assert metrics.realized_layer_measured is False
    assert metrics.target_violation_frequency == 0.0
    assert metrics.actual_violation_frequency == 0.0
    assert metrics.realized_violation_frequency == 0.0


def test_a_measured_compliant_run_reports_zero_with_measured_true() -> None:
    daily = _path([0.01, -0.02, 0.0])
    audit = pl.DataFrame(
        {
            "signal_date": daily["trade_date"],
            "budget": [0.50, 0.50, 0.50],
            "target_violation": [0.0, 0.0, 0.0],
            "actual_violation": [0.0, 0.0, 0.0],
        },
        schema_overrides={"signal_date": pl.Date},
    )

    metrics = compute_metrics(
        daily, _one_week(daily), audit=audit, cvar_window=2
    )

    assert metrics.audit_layers_measured is True
    assert metrics.realized_layer_measured is True
    assert metrics.target_violation_frequency == 0.0
    assert metrics.target_violation_max == 0.0
    assert metrics.actual_violation_frequency == 0.0
    assert metrics.actual_violation_max == 0.0
    assert metrics.realized_violation_frequency == 0.0
    assert metrics.realized_violation_max == 0.0


def test_realized_layer_is_unmeasured_until_a_full_window_exists() -> None:
    daily = _path([0.01, -0.02, 0.0])
    audit = pl.DataFrame(
        {
            "signal_date": daily["trade_date"],
            "budget": [0.50, 0.50, 0.50],
            "target_violation": [0.0, 0.0, 0.0],
            "actual_violation": [0.0, 0.0, 0.0],
        },
        schema_overrides={"signal_date": pl.Date},
    )

    metrics = compute_metrics(
        daily, _one_week(daily), audit=audit, cvar_window=10
    )

    # The audit was supplied, but three days cannot fill a ten-day window.
    assert metrics.audit_layers_measured is True
    assert metrics.realized_layer_measured is False
    assert metrics.realized_violation_frequency == 0.0
    assert metrics.realized_violation_max == 0.0


def test_violation_layers_ignore_unmeasured_dates() -> None:
    # A null target/actual measurement means "not measured", so it leaves the
    # denominator instead of being counted as a compliant date.
    daily = _path([0.0, -0.02])
    audit = pl.DataFrame(
        {
            "signal_date": daily["trade_date"],
            "budget": [0.05, 0.05],
            "target_violation": [None, 0.01],
            "actual_violation": [0.01, None],
        },
        schema_overrides={"signal_date": pl.Date},
    )

    metrics = compute_metrics(daily, _one_week(daily), audit=audit)

    assert metrics.target_violation_frequency == pytest.approx(1.0)
    assert metrics.target_violation_mean == pytest.approx(0.01)
    assert metrics.actual_violation_frequency == pytest.approx(1.0)
    assert metrics.actual_violation_max == pytest.approx(0.01)


def test_stress_metrics_are_none_without_regime_states() -> None:
    daily = _path([-0.10, 0.05, -0.02, 0.01, -0.03])

    metrics = compute_metrics(daily, _one_week(daily))

    assert metrics.stress_cvar is None
    assert metrics.stress_max_drawdown is None
    assert metrics.stress_volatility is None
    assert metrics.stress_loss_day_ratio is None


def test_stress_metrics_use_only_the_stress_state_days() -> None:
    # The -20% day 1 is the worst day of the path but is a normal-state day,
    # so it must not enter any stress figure: stress CVaR stays at 0.10 while
    # the full-sample CVaR is 0.20.
    daily = _path([-0.10, -0.20, -0.02, 0.01, 0.03, -0.03])
    states = pl.DataFrame(
        {
            "trade_date": daily["trade_date"],
            "state": [
                "stress",
                "normal",
                "stress",
                "normal",
                "stress",
                "normal",
            ],
        },
        schema_overrides={"trade_date": pl.Date},
    )

    metrics = compute_metrics(daily, _one_week(daily), states=states)

    stress_nav = [0.90, 0.90 * 0.80 * 0.98, 0.90 * 0.80 * 0.98 * 1.01 * 1.03]
    stress_returns = np.array([-0.10, -0.02, 0.03])
    assert metrics.realized_daily_cvar == pytest.approx(0.20)
    assert metrics.stress_cvar == pytest.approx(0.10)
    assert metrics.stress_max_drawdown == pytest.approx(
        (stress_nav[0] - stress_nav[1]) / stress_nav[0]
    )
    assert metrics.stress_volatility == pytest.approx(
        float(np.std(stress_returns, ddof=1)) * math.sqrt(252)
    )
    assert metrics.stress_loss_day_ratio == pytest.approx(2.0 / 3.0)


def test_stress_metrics_are_none_when_no_day_is_in_stress() -> None:
    daily = _path([0.01, 0.02])
    states = pl.DataFrame(
        {
            "trade_date": daily["trade_date"],
            "state": ["normal", "low"],
        },
        schema_overrides={"trade_date": pl.Date},
    )

    metrics = compute_metrics(daily, _one_week(daily), states=states)

    assert metrics.stress_cvar is None


def test_implementation_metrics_read_the_audit_tables() -> None:
    daily = _path([0.01, 0.0, -0.02])
    dates = daily["trade_date"]
    targets = pl.DataFrame(
        {
            "signal_date": dates,
            "ts_code": ["A"] * 3,
            "target_weight": [0.50, 0.50, 0.50],
            "cash_weight": [0.50, 0.50, 0.50],
        },
        schema_overrides={"signal_date": pl.Date},
    )
    actuals = pl.DataFrame(
        {
            "trade_date": dates,
            "ts_code": ["A"] * 3,
            "actual_weight": [0.40, 0.50, 0.50],
        },
        schema_overrides={"trade_date": pl.Date},
    )
    trades = pl.DataFrame(
        {
            "exec_date": dates,
            "side": ["buy", "buy", "buy"],
            "filled_notional": [0.10, 0.10, 0.10],
            "unfilled_notional": [0.05, 0.0, 0.0],
        },
        schema_overrides={"exec_date": pl.Date},
    )
    solves = pl.DataFrame(
        {
            "signal_date": dates,
            "solver_status": ["optimal", "failed", "no_signal_data"],
            "cvar_budget_violation": [0.0, 1e-6, 0.0],
            "fallback_reason": ["", "", "no score"],
        },
        schema_overrides={"signal_date": pl.Date},
    )

    metrics = compute_metrics(
        daily,
        _one_week(daily),
        trades=trades,
        solves=solves,
        targets=targets,
        actuals=actuals,
    )

    assert metrics.fill_rate == pytest.approx(0.30 / 0.35)
    assert metrics.unfilled_notional == pytest.approx(0.05)
    assert metrics.solve_failure_rate == pytest.approx(1.0 / 3.0)
    assert metrics.fallback_rate == pytest.approx(1.0 / 3.0)
    assert metrics.tolerance_violation_rate == pytest.approx(1.0 / 3.0)
    assert metrics.target_actual_deviation == pytest.approx(0.10 / 3.0)
    assert metrics.mean_cash_ratio == pytest.approx(0.5)
    # A cash-funded buy of 0.10 has sell = 0, so the executed one-way turnover
    # is max(0.10, 0.0) / nav = 0.10 / nav, scaled by 252 / 3. Half the summed
    # notional would halve it.
    navs = [1.01, 1.01, 1.01 * 0.98]
    expected_turnover = sum(0.10 / nav for nav in navs) * 252.0 / 3.0
    assert metrics.turnover_annualized == pytest.approx(expected_turnover)


def test_turnover_of_a_full_rotation_is_one_not_two() -> None:
    # 100% in A to 100% in B on a flat NAV of 1.0: one sell leg and one buy leg
    # of 1.0 each. The design's one-way definition (0.5 * sum |w_new - w_pre|
    # over stocks *and* cash) gives 0.5 * (1.0 + 1.0 + |1.0 - 1.0|) = 1.0;
    # summing both legs reported 2.0.
    daily = _path([0.0] * 252)
    day = daily["trade_date"][0]
    trades = _trades([(day, "sell", 1.0), (day, "buy", 1.0)])

    metrics = compute_metrics(daily, _one_week(daily), trades=trades)

    assert metrics.turnover_annualized == pytest.approx(1.0)
    assert metrics.turnover_annualized != pytest.approx(2.0)


def test_turnover_of_a_stock_sleeve_rotation_keeps_cash_unchanged() -> None:
    # 50% A + 50% cash -> 50% B + 50% cash: stocks move by |dw| = 0.5 + 0.5,
    # cash does not move, so 0.5 * sum |dw| = 0.5 * 1.0 = 0.5. Both legs are
    # equal, hence max(buy, sell) = 0.5 too. n_days = 252 leaves the
    # annualisation at 1x.
    daily = _path([0.0] * 252)
    day = daily["trade_date"][0]
    trades = _trades([(day, "sell", 0.5), (day, "buy", 0.5)])

    metrics = compute_metrics(daily, _one_week(daily), trades=trades)

    assert metrics.turnover_annualized == pytest.approx(0.5)


def test_turnover_from_all_cash_to_fully_invested_is_one() -> None:
    # 100% cash -> 100% stock: buy = 1.0, sell = 0.0, the cash leg is -1.0, so
    # 0.5 * (1.0 + 0.0 + 1.0) = max(1.0, 0.0) = 1.0. The previous formula,
    # 0.5 * (buy + sell) = 0.5, is exactly the bug this pins.
    daily = _path([0.0] * 252)
    day = daily["trade_date"][0]
    trades = _trades([(day, "buy", 1.0)])

    metrics = compute_metrics(daily, _one_week(daily), trades=trades)

    assert metrics.turnover_annualized == pytest.approx(1.0)
    previous_formula = 0.5 * (1.0 + 0.0) / 1.0 * 252.0 / 252.0
    assert previous_formula == pytest.approx(0.5)
    assert metrics.turnover_annualized != pytest.approx(previous_formula)


def test_turnover_from_all_cash_to_ninety_percent_respects_the_cash_floor() -> None:
    # 100% cash -> 90% stock with a 10% cash floor: buy = 0.9, sell = 0.0, so
    # the one-way turnover is max(0.9, 0.0) = 0.9.
    daily = _path([0.0] * 252)
    day = daily["trade_date"][0]
    trades = _trades([(day, "buy", 0.9)])

    metrics = compute_metrics(daily, _one_week(daily), trades=trades)

    assert metrics.turnover_annualized == pytest.approx(0.9)


def test_turnover_annualisation_and_nav_denominator_are_hand_pinned() -> None:
    # Four valued days with navs 1.0, 1.0, 1.10, 1.045. Day 0 builds 90% stock
    # from cash: 0.9 / 1.0 = 0.90. Day 2 sells 0.55 and buys 0.15: the legs are
    # unequal, so max(0.15, 0.55) / 1.10 = 0.50, not 0.5 * 0.70 / 1.10 = 0.35.
    # Window total 1.40 annualises by 252 / 4 = 63 to 88.2.
    daily = _path([0.0, 0.0, 0.10, -0.05])
    days = daily["trade_date"].to_list()
    assert daily["nav"].to_list() == pytest.approx([1.0, 1.0, 1.10, 1.045])
    trades = _trades(
        [
            (days[0], "buy", 0.9),
            (days[2], "sell", 0.55),
            (days[2], "buy", 0.15),
        ]
    )

    metrics = compute_metrics(daily, _one_week(daily), trades=trades)

    assert metrics.turnover_annualized == pytest.approx((0.9 + 0.5) * 252.0 / 4.0)
    assert metrics.turnover_annualized == pytest.approx(88.2)


def test_turnover_requires_the_trade_side() -> None:
    daily = _path([0.0, 0.0])
    trades = pl.DataFrame(
        {
            "exec_date": daily["trade_date"],
            "filled_notional": [0.1, 0.1],
        },
        schema_overrides={"exec_date": pl.Date},
    )

    with pytest.raises(ValueError, match="side"):
        compute_metrics(daily, _one_week(daily), trades=trades)


def test_metric_set_is_frozen_and_requires_every_field() -> None:
    with pytest.raises(TypeError):
        MetricSet()  # type: ignore[call-arg]

    daily = _path([0.0, 0.01])
    metrics = compute_metrics(daily, _one_week(daily))
    with pytest.raises(dataclasses.FrozenInstanceError):
        metrics.n_days = 3  # type: ignore[misc]


def test_compute_metrics_rejects_an_empty_path() -> None:
    empty = pl.DataFrame(
        {
            "trade_date": [],
            "nav": [],
            "daily_return": [],
            "cash": [],
        },
        schema={
            "trade_date": pl.Date,
            "nav": pl.Float64,
            "daily_return": pl.Float64,
            "cash": pl.Float64,
        },
    )
    weekly = pl.DataFrame(
        {
            "week_id": [],
            "week_start": [],
            "week_end": [],
            "week_return": [],
        },
        schema={
            "week_id": pl.String,
            "week_start": pl.Date,
            "week_end": pl.Date,
            "week_return": pl.Float64,
        },
    )

    with pytest.raises(ValueError, match="empty"):
        compute_metrics(empty, weekly)
