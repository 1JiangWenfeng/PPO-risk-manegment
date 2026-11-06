"""Risk-first evaluation of one backtest path (design §15).

Sign convention
---------------
Two conventions run through this module and are never mixed:

* **returns are return-signed** -- ``daily_return``, ``worst_daily_return`` and
  ``worst_weekly_return`` are negative on a losing day or week;
* **risk magnitudes are loss-signed** -- every CVaR figure (including
  ``realized_daily_cvar``), ``max_drawdown`` and every budget-violation
  magnitude is a positive loss.

``empirical_cvar`` already reports tail loss as a positive number, and a
violation is ``max(0, measured - budget)``, so a losing path can never produce a
negative risk metric and a negative return is never reported as a risk figure.

Annualisation
-------------
252 trading days. ``annualized_return_net = (nav_end / nav_start) ** (252 /
n_days) - 1`` where ``n_days`` is the number of valued rows. The gross variant
replaces the terminal value with ``nav_end + cumulative_cost`` because the
execution costs are already deducted from the net NAV. ``n_days`` counts every
valued row, the first included, but the growth factor starts from ``nav[0]``
-- the first mark, whose ``daily_return`` was already earned against the
pre-run mark -- so the path spans ``n_days - 1`` return periods. The exponent
``252 / n_days`` is therefore one period too long and understates the
annualised return slightly; on a 252-day sample the gap is exactly one period.
Volatility, Sharpe and Sortino all use the sample standard deviation
(``ddof=1``); Sharpe divides the mean per-day excess return by it and Sortino
the annualised mean excess return by the downside deviation
``sqrt(mean(min(excess, 0) ** 2))``, reporting ``0.0`` when no excess return is
negative (the ratio is undefined, and a finite ``0.0`` is the frozen
convention). Calmar divides the net annualised return by the maximum drawdown
and is ``0.0`` when the path never draws down.

Turnover
--------
One-way *executed* turnover, as defined in design §12.2:
``0.5 * sum |w_new - w_pre|`` where the weight vector holds every stock *and*
the cash position. Per execution day, with ``buy`` and ``sell`` the filled
notional of each leg over NAV (both non-negative), the identity is::

    sum_stocks |dw| = buy + sell               # every traded dollar moves one stock
    |dw_cash|       = |buy - sell|             # cash pays for the net purchase
    turnover        = 0.5 * (buy + sell + |buy - sell|)
                    = max(buy, sell)

A 100%-cash -> 100%-stock build therefore reports ``1.0`` (``buy = 1``,
``sell = 0``), and a rotation whose legs are equal reports its traded amount
because the cash leg is unchanged. ``0.5 * (buy + sell)`` -- summing the legs
without the cash leg -- understates a cash-funded build, reporting ``0.5`` for
that same build. Only ``filled_notional`` enters, so this is *executed*
turnover: it is smaller than the target turnover implied by the solved weights
when orders are blocked or scaled. The window total is annualised by
``252 / n_days``.

Drawdown
--------
Measured on the NAV path. The duration counts trading days from the peak that
precedes the trough to the first day the NAV recovers that peak, or to the final
day when it never does.

Violation layers
----------------
The three budget layers stay in six separate columns and are never merged:

1. ``target_*`` -- solver target weights in the signal-date scenarios, read from
   the ``target_violation`` column of the CVaR audit;
2. ``actual_*`` -- post-execution actual weights in the same scenarios, read
   from the ``actual_violation`` column of the audit; the engine measures it on
   the execution day, so it is attributed to the execution date, not the signal
   date;
3. ``realized_*`` -- the rolling ``cvar_window``-day empirical CVaR of the
   realised daily returns minus the most recent budget at or before that date,
   counted only once the window is full.

A null measurement is not a compliant date: it leaves the denominator. When no
usable audit table was supplied, or the slice is shorter than ``cvar_window``,
the layer's fields stay ``0.0`` and its flag (``audit_layers_measured`` for
layers 1 and 2, ``realized_layer_measured`` for layer 3) is ``False``: a
``0.0`` reported with ``measured=False`` means "not measured", never
"compliant".

Stress metrics
--------------
``stress_*`` is ``None`` unless a ``states`` table (``trade_date, state``) is
supplied; when it is, those four figures use only the days whose state is
``"stress"``.
"""

from __future__ import annotations

import datetime as dt
from bisect import bisect_right
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from ..contracts import (
    COL_ACTUAL_WEIGHT,
    COL_BUDGET,
    COL_CASH,
    COL_CASH_WEIGHT,
    COL_COST,
    COL_CVAR_BUDGET_VIOLATION,
    COL_EXEC_DATE,
    COL_FILLED_NOTIONAL,
    COL_NAV,
    COL_SIDE,
    COL_SIGNAL_DATE,
    COL_SOLVER_STATUS,
    COL_TARGET_WEIGHT,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_UNFILLED_NOTIONAL,
)
from ..risk import empirical_cvar

__all__ = [
    "ANNUALIZATION_DAYS",
    "DAILY_RETURN_COLUMN",
    "MetricSet",
    "SOLVE_FAILURE_STATUSES",
    "SOLVE_FALLBACK_STATUSES",
    "STRESS_STATE",
    "TOLERANCE_VIOLATION_THRESHOLD",
    "WEEK_END_COLUMN",
    "WEEK_RETURN_COLUMN",
    "WEEK_START_COLUMN",
    "audit_by_execution_date",
    "build_weekly_returns",
    "compute_metrics",
]

#: Trading days per year used by every annualisation.
ANNUALIZATION_DAYS: Final = 252

#: Column name of the daily return inside the backtest's ``daily`` frame.
DAILY_RETURN_COLUMN: Final = "daily_return"

#: Column name of the compounded weekly return of :func:`build_weekly_returns`.
WEEK_RETURN_COLUMN: Final = "week_return"

#: First trade date of a week in the output of :func:`build_weekly_returns`.
WEEK_START_COLUMN: Final = "week_start"

#: Last trade date of a week in the output of :func:`build_weekly_returns`.
WEEK_END_COLUMN: Final = "week_end"

#: Audit column holding the solver-target CVaR violation of a signal date.
TARGET_VIOLATION_COLUMN: Final = "target_violation"

#: Audit column holding the post-execution CVaR violation of an execution day.
ACTUAL_VIOLATION_COLUMN: Final = "actual_violation"

#: Regime state whose days feed the ``stress_*`` metrics.
STRESS_STATE: Final = "stress"

#: Solve statuses that count as a numerical failure.
SOLVE_FAILURE_STATUSES: Final = ("infeasible", "failed")

#: Solve statuses that count as an intentional fallback, not a failure.
SOLVE_FALLBACK_STATUSES: Final = ("no_signal_data", "no_candidates", "no_trade")

#: Residual above which a solved CVaR budget counts as a tolerance violation.
TOLERANCE_VIOLATION_THRESHOLD: Final = 1e-8


@dataclass(frozen=True, slots=True)
class MetricSet:
    """Every risk-first metric of one strategy over one date range.

    The risk block is primary, the return block secondary and the implementation
    block diagnostic; the three budget-violation layers are separate fields.
    ``worst_daily_return`` and ``worst_weekly_return`` are return-signed, so a
    loss is negative; every CVaR, drawdown and violation field is a positive
    loss.

    ``audit_layers_measured`` is ``True`` only when a usable audit table
    supplied at least one measured target or actual violation, and
    ``realized_layer_measured`` only when at least one full ``cvar_window``
    exists. A ``0.0`` in a layer whose flag is ``False`` means "not measured",
    never "compliant". ``stress_*`` is ``None`` when no regime-state table was
    supplied.

    ``realized_daily_cvar`` is named for the metric, not for one protocol
    point: the robustness arms run it at another confidence level and over
    another window, so the level and the window it was actually computed with
    travel with the value as ``cvar_alpha`` and ``cvar_window``. They are
    metadata, not comparison metrics: they are absent from
    ``PRIMARY_RISK_METRICS`` and ``SECONDARY_RETURN_METRICS`` because no
    strategy difference between two confidence levels or two windows is being
    compared.
    """

    realized_daily_cvar: float
    cvar_alpha: float
    cvar_window: int
    max_drawdown: float
    max_drawdown_duration: int
    worst_daily_return: float
    worst_weekly_return: float
    target_violation_frequency: float
    target_violation_mean: float
    target_violation_max: float
    actual_violation_frequency: float
    actual_violation_mean: float
    actual_violation_max: float
    realized_violation_frequency: float
    realized_violation_mean: float
    realized_violation_max: float
    audit_layers_measured: bool
    realized_layer_measured: bool
    stress_cvar: float | None
    stress_max_drawdown: float | None
    stress_volatility: float | None
    stress_loss_day_ratio: float | None
    annualized_return_net: float
    annualized_return_gross: float
    annualized_volatility: float
    sharpe: float
    sortino: float
    calmar: float
    cumulative_cost: float
    turnover_annualized: float
    mean_cash_ratio: float
    fill_rate: float
    unfilled_notional: float
    solve_failure_rate: float
    fallback_rate: float
    tolerance_violation_rate: float
    target_actual_deviation: float
    n_days: int
    n_weeks: int
    start: dt.date
    end: dt.date


# --------------------------------------------------------------------------- #
# Input checking
# --------------------------------------------------------------------------- #
def _require_columns(
    frame: pl.DataFrame, columns: tuple[str, ...], label: str
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required column(s): {missing}")


def _column_values(frame: pl.DataFrame, column: str) -> np.ndarray:
    """Finite float values of ``column``; nulls are dropped, NaN is rejected."""
    values = frame[column].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
    if values.size and not np.isfinite(values).all():
        raise ValueError(f"column {column!r} holds a non-finite value")
    return values.astype(float, copy=False)


def _audit_values(audit: pl.DataFrame | None, column: str) -> np.ndarray:
    """Violation measurements of one audit layer; empty when unmeasured."""
    if audit is None or column not in audit.columns:
        return np.empty(0)
    return _column_values(audit, column)


def _weekly_returns(
    weekly: pl.DataFrame, first: dt.date, last: dt.date
) -> np.ndarray:
    """Weekly returns, after proving every week lies inside the daily slice.

    A full-sample weekly frame passed next to an aligned daily slice would let a
    week from another year pose as the slice's worst week, so both ends of every
    week must sit inside ``[first, last]``.
    """
    _require_columns(
        weekly,
        (WEEK_RETURN_COLUMN, WEEK_START_COLUMN, WEEK_END_COLUMN),
        "weekly",
    )
    for column in (WEEK_START_COLUMN, WEEK_END_COLUMN):
        for value in weekly[column].to_list():
            if value is None:
                raise ValueError(
                    f"weekly {column} is null: a week needs both ends"
                )
            if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
                raise TypeError(
                    f"weekly {column} must hold dates, got "
                    f"{type(value).__name__}"
                )
    for row in weekly.select(
        WEEK_START_COLUMN, WEEK_END_COLUMN
    ).iter_rows(named=True):
        week_start = row[WEEK_START_COLUMN]
        week_end = row[WEEK_END_COLUMN]
        if week_start > week_end or week_start < first or week_end > last:
            raise ValueError(
                f"weekly week {week_start.isoformat()}..{week_end.isoformat()} "
                f"lies outside the daily range {first.isoformat()}.."
                f"{last.isoformat()}: build the weekly frame from the same "
                "daily slice"
            )
    return _column_values(weekly, WEEK_RETURN_COLUMN)


def _daily_path(
    daily: pl.DataFrame,
) -> tuple[list[dt.date], np.ndarray, np.ndarray]:
    """Validated dates, NAV path and daily returns of a ``daily`` frame."""
    if not isinstance(daily, pl.DataFrame):
        raise TypeError(f"daily must be a polars DataFrame, got {type(daily)}")
    _require_columns(daily, (COL_TRADE_DATE, COL_NAV, DAILY_RETURN_COLUMN), "daily")
    if daily.height == 0:
        raise ValueError("daily is empty: there is no path to evaluate")
    dates = daily[COL_TRADE_DATE].to_list()
    for value in dates:
        if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
            raise TypeError(
                f"{COL_TRADE_DATE} must hold dates, got {type(value).__name__}"
            )
    if any(later <= earlier for earlier, later in zip(dates, dates[1:])):
        raise ValueError(f"daily {COL_TRADE_DATE} must be strictly ascending")
    nav = _column_values(daily, COL_NAV)
    returns = _column_values(daily, DAILY_RETURN_COLUMN)
    if nav.size != len(dates):
        raise ValueError("daily nav is null: every valued day needs a NAV")
    if returns.size != len(dates):
        raise ValueError("daily return is null: every day needs a return")
    if (nav <= 0.0).any():
        raise ValueError("daily nav must stay positive")
    return dates, nav, returns


# --------------------------------------------------------------------------- #
# Drawdown
# --------------------------------------------------------------------------- #
def _drawdown(nav: np.ndarray) -> tuple[float, int]:
    """Return ``(max drawdown magnitude, duration in trading days)``."""
    if nav.size < 2:
        return 0.0, 0
    peak = np.maximum.accumulate(nav)
    depth = (peak - nav) / peak
    trough = int(np.argmax(depth))
    magnitude = float(depth[trough])
    if magnitude <= 0.0:
        return 0.0, 0
    peak_value = float(peak[trough])
    peak_index = int(np.flatnonzero(nav[: trough + 1] == peak_value)[-1])
    recovery = np.flatnonzero(nav[trough + 1 :] >= peak_value)
    end = trough + 1 + int(recovery[0]) if recovery.size else nav.size - 1
    return magnitude, end - peak_index


# --------------------------------------------------------------------------- #
# Violation layers
# --------------------------------------------------------------------------- #
def _execution_day(days: list[dt.date], signal: dt.date) -> dt.date | None:
    """First trading day of the run's own grid strictly after ``signal``."""
    position = bisect_right(days, signal)
    return days[position] if position < len(days) else None


def audit_by_execution_date(
    audit: pl.DataFrame, daily: pl.DataFrame, start: dt.date, end: dt.date
) -> pl.DataFrame:
    """Audit rows whose execution day falls inside ``[start, end]``.

    The audit table is keyed by ``signal_date`` and carries no execution-date
    column: the engine writes ``actual_violation`` when the target is filled,
    which is the next trading day of the run's own ``daily`` grid. Filtering
    the actual layer on the signal date instead would pull ``common_end + 1``'s
    execution into the slice and drop the one executed on ``common_start``.
    """
    if audit.height == 0:
        return audit
    if COL_SIGNAL_DATE not in audit.columns:
        raise ValueError(
            f"cvar_audit has no {COL_SIGNAL_DATE!r} column to execute from"
        )
    days = sorted(set(daily[COL_TRADE_DATE].to_list()))
    keep: list[bool] = []
    for signal in audit[COL_SIGNAL_DATE].to_list():
        execution = None if signal is None else _execution_day(days, signal)
        keep.append(execution is not None and start <= execution <= end)
    return audit.filter(pl.Series(keep))


def _violation_stats(values: np.ndarray) -> tuple[float, float, float]:
    """``(frequency, mean, max)`` of non-negative violation magnitudes."""
    if values.size == 0:
        return 0.0, 0.0, 0.0
    return (
        float((values > 0.0).mean()),
        float(values.mean()),
        float(values.max()),
    )


def _realized_violations(
    dates: list[dt.date],
    returns: np.ndarray,
    audit: pl.DataFrame | None,
    alpha: float,
    window: int,
) -> np.ndarray:
    """Rolling realised CVaR minus the latest budget, once the window is full."""
    if audit is None or COL_BUDGET not in audit.columns:
        return np.empty(0)
    if COL_SIGNAL_DATE not in audit.columns:
        return np.empty(0)
    budgets = audit.drop_nulls([COL_BUDGET, COL_SIGNAL_DATE]).sort(COL_SIGNAL_DATE)
    if budgets.height == 0:
        return np.empty(0)
    signal_dates = budgets[COL_SIGNAL_DATE].to_list()
    budget_values = budgets[COL_BUDGET].cast(pl.Float64, strict=False).to_numpy()
    if returns.size < window:
        return np.empty(0)
    violations: list[float] = []
    for index in range(window - 1, returns.size):
        position = bisect_right(signal_dates, dates[index]) - 1
        if position < 0:
            continue
        realized = empirical_cvar(returns[index - window + 1 : index + 1], alpha)
        violations.append(max(0.0, realized - float(budget_values[position])))
    return np.asarray(violations, dtype=float)


# --------------------------------------------------------------------------- #
# Stress state
# --------------------------------------------------------------------------- #
def _stress_metrics(
    dates: list[dt.date],
    nav: np.ndarray,
    returns: np.ndarray,
    states: pl.DataFrame | None,
    alpha: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Stress-state CVaR, drawdown, volatility and loss-day ratio."""
    if states is None:
        return None, None, None, None
    if not isinstance(states, pl.DataFrame):
        raise TypeError(f"states must be a polars DataFrame, got {type(states)}")
    _require_columns(states, (COL_TRADE_DATE, "state"), "states")
    stress_days = set(
        states.filter(pl.col("state") == STRESS_STATE)[COL_TRADE_DATE].to_list()
    )
    mask = np.array([day in stress_days for day in dates], dtype=bool)
    if not mask.any():
        return None, None, None, None
    stress_returns = returns[mask]
    stress_nav = nav[mask]
    volatility = (
        float(np.std(stress_returns, ddof=1) * np.sqrt(ANNUALIZATION_DAYS))
        if stress_returns.size > 1
        else 0.0
    )
    return (
        empirical_cvar(stress_returns, alpha),
        _drawdown(stress_nav)[0],
        volatility,
        float((stress_returns < 0.0).mean()),
    )


# --------------------------------------------------------------------------- #
# Implementation metrics
# --------------------------------------------------------------------------- #
def _turnover_annualized(
    trades: pl.DataFrame | None,
    dates: list[dt.date],
    nav: np.ndarray,
    n_days: int,
) -> float:
    """Executed one-way turnover over the window, annualised by ``252 / n_days``.

    Design §12.2 measures turnover as ``0.5 * sum |w_new - w_pre|`` over stocks
    *and* cash. Per execution day, with ``buy`` and ``sell`` the filled notional
    of each non-negative ledger leg over NAV::

        sum_stocks |dw| = buy + sell
        |dw_cash|       = |buy - sell|          # cash pays for net purchases
        turnover        = 0.5 * (buy + sell + |buy - sell|)
                        = max(buy, sell)

    The cash weight is therefore explicit, not dropped: a 100%-cash ->
    100%-stock build is ``max(1, 0) = 1.0``, while half the summed notional
    would wrongly report ``0.5``. Summing both legs without the ``0.5`` would
    report a self-funded A -> B rotation as ``2.0``.

    Only ``filled_notional`` enters, so the result is *executed* turnover: it is
    smaller than the target turnover of the solved weights whenever an order is
    blocked or scaled.
    """
    if trades is None or trades.height == 0:
        return 0.0
    _require_columns(
        trades, (COL_EXEC_DATE, COL_SIDE, COL_FILLED_NOTIONAL), "trades"
    )
    nav_of = dict(zip(dates, nav, strict=True))
    buys: dict[dt.date, float] = {}
    sells: dict[dt.date, float] = {}
    for row in trades.select(
        COL_EXEC_DATE, COL_SIDE, COL_FILLED_NOTIONAL
    ).iter_rows(named=True):
        day = row[COL_EXEC_DATE]
        value = row[COL_FILLED_NOTIONAL]
        if day is None or value is None or not np.isfinite(float(value)):
            continue
        side = row[COL_SIDE]
        if side == "buy":
            legs = buys
        elif side == "sell":
            legs = sells
        else:
            raise ValueError(
                f"trade {COL_SIDE} must be 'buy' or 'sell', got {side!r}"
            )
        legs[day] = legs.get(day, 0.0) + abs(float(value))
    traded = sum(
        max(buys.get(day, 0.0), sells.get(day, 0.0)) / nav_of[day]
        for day in set(buys) | set(sells)
        if day in nav_of
    )
    return float(traded * ANNUALIZATION_DAYS / n_days)


def _fill_metrics(trades: pl.DataFrame | None) -> tuple[float, float]:
    """Notional-weighted fill rate and the total unfilled notional."""
    if trades is None or trades.height == 0:
        return 0.0, 0.0
    _require_columns(trades, (COL_FILLED_NOTIONAL,), "trades")
    filled = float(np.abs(_column_values(trades, COL_FILLED_NOTIONAL)).sum())
    unfilled = (
        float(np.abs(_column_values(trades, COL_UNFILLED_NOTIONAL)).sum())
        if COL_UNFILLED_NOTIONAL in trades.columns
        else 0.0
    )
    total = filled + unfilled
    return (filled / total if total > 0.0 else 0.0), unfilled


def _solve_rates(solves: pl.DataFrame | None) -> tuple[float, float, float]:
    """Solve failure rate, fallback rate and tolerance-violation rate."""
    if solves is None or solves.height == 0:
        return 0.0, 0.0, 0.0
    _require_columns(solves, (COL_SOLVER_STATUS,), "solves")
    statuses = [str(value) for value in solves[COL_SOLVER_STATUS].to_list()]
    count = len(statuses)
    failure = sum(1 for value in statuses if value in SOLVE_FAILURE_STATUSES)
    fallback = sum(1 for value in statuses if value in SOLVE_FALLBACK_STATUSES)
    tolerance = 0.0
    if COL_CVAR_BUDGET_VIOLATION in solves.columns:
        values = _column_values(solves, COL_CVAR_BUDGET_VIOLATION)
        if values.size:
            tolerance = float((values > TOLERANCE_VIOLATION_THRESHOLD).mean())
    return failure / count, fallback / count, tolerance


def _target_actual_deviation(
    targets: pl.DataFrame | None,
    actuals: pl.DataFrame | None,
    dates: list[dt.date],
) -> float:
    """Mean ``0.5 * sum |target - actual|`` over assets and cash."""
    if targets is None or actuals is None:
        return 0.0
    if targets.height == 0 or actuals.height == 0:
        return 0.0
    _require_columns(
        targets,
        (COL_SIGNAL_DATE, COL_TS_CODE, COL_TARGET_WEIGHT, COL_CASH_WEIGHT),
        "targets",
    )
    _require_columns(
        actuals, (COL_TRADE_DATE, COL_TS_CODE, COL_ACTUAL_WEIGHT), "actuals"
    )
    signal_dates = sorted(targets[COL_SIGNAL_DATE].drop_nulls().unique().to_list())
    if not signal_dates:
        return 0.0
    deviations: list[float] = []
    for day in dates:
        position = bisect_right(signal_dates, day) - 1
        if position < 0:
            continue
        desired = targets.filter(pl.col(COL_SIGNAL_DATE) == signal_dates[position])
        held = actuals.filter(pl.col(COL_TRADE_DATE) == day)
        if desired.height == 0 or held.height == 0:
            continue
        target_of = {
            str(code): float(weight)
            for code, weight in zip(
                desired[COL_TS_CODE].to_list(),
                desired[COL_TARGET_WEIGHT].to_list(),
                strict=True,
            )
            if weight is not None
        }
        actual_of = {
            str(code): float(weight)
            for code, weight in zip(
                held[COL_TS_CODE].to_list(),
                held[COL_ACTUAL_WEIGHT].to_list(),
                strict=True,
            )
            if weight is not None
        }
        stock = sum(
            abs(target_of.get(code, 0.0) - actual_of.get(code, 0.0))
            for code in set(target_of) | set(actual_of)
        )
        cash = desired[COL_CASH_WEIGHT].drop_nulls().to_list()
        cash_target = (
            float(cash[0]) if cash else 1.0 - float(sum(target_of.values()))
        )
        cash_actual = 1.0 - float(sum(actual_of.values()))
        deviations.append(0.5 * (stock + abs(cash_target - cash_actual)))
    return float(np.mean(deviations)) if deviations else 0.0


# --------------------------------------------------------------------------- #
# Weekly aggregation
# --------------------------------------------------------------------------- #
def build_weekly_returns(
    daily: pl.DataFrame, calendar: pl.DataFrame
) -> pl.DataFrame:
    """Compounded weekly returns using the calendar's own week assignment.

    ``week_return = nav_end / nav_before_first_day - 1``, which equals
    ``prod(1 + daily_return) - 1`` over the week because every daily return is
    measured against the previous mark. The grouping comes from the trading
    calendar's ``week_id`` and never from a re-derived ISO week, so a week the
    calendar lets span a weekend stays whole.

    Args:
        daily: Daily valuation with ``trade_date`` and ``daily_return``.
        calendar: Trading calendar with ``trade_date, week_id``.

    Returns:
        One row per week: ``week_id, week_start, week_end, week_return``,
        ascending by ``week_start``. ``week_start`` and ``week_end`` are the
        first and last dates present in ``daily``, so an aligned slice reports
        the range it actually covers.

    Raises:
        ValueError: If a required column is missing, ``daily`` or ``calendar``
            repeats a date, a daily date has no calendar week, or the calendar
            holds a null ``week_id``.
        TypeError: If a ``trade_date`` is not a date.
    """
    if not isinstance(daily, pl.DataFrame) or not isinstance(calendar, pl.DataFrame):
        raise TypeError("daily and calendar must be polars DataFrames")
    _require_columns(daily, (COL_TRADE_DATE, DAILY_RETURN_COLUMN), "daily")
    _require_columns(calendar, (COL_TRADE_DATE, "week_id"), "calendar")
    if daily.height == 0:
        raise ValueError("daily is empty: there is no week to aggregate")
    for value in daily[COL_TRADE_DATE].to_list():
        if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
            raise TypeError(
                f"{COL_TRADE_DATE} must hold dates, got {type(value).__name__}"
            )
    if daily[COL_TRADE_DATE].n_unique() != daily.height:
        raise ValueError("daily repeats a trade_date")
    days = calendar[COL_TRADE_DATE].to_list()
    if len(set(days)) != len(days):
        raise ValueError("the calendar repeats a trade_date")
    if calendar["week_id"].null_count():
        raise ValueError("the calendar holds a null week_id")
    weeks = dict(zip(days, calendar["week_id"].to_list(), strict=True))
    missing = [
        day for day in daily[COL_TRADE_DATE].to_list() if day not in weeks
    ]
    if missing:
        raise ValueError(
            f"daily holds {len(missing)} trade date(s) absent from the calendar: "
            f"{[day.isoformat() for day in missing[:3]]}"
        )
    joined = (
        daily.select(COL_TRADE_DATE, DAILY_RETURN_COLUMN)
        .with_columns(
            pl.col(COL_TRADE_DATE)
            .replace_strict(weeks, return_dtype=pl.String)
            .alias("week_id")
        )
        .sort(COL_TRADE_DATE)
    )
    return (
        joined.group_by("week_id", maintain_order=True)
        .agg(
            pl.col(COL_TRADE_DATE).min().alias("week_start"),
            pl.col(COL_TRADE_DATE).max().alias("week_end"),
            (
                (pl.col(DAILY_RETURN_COLUMN).cast(pl.Float64) + 1.0).product()
                - 1.0
            ).alias(WEEK_RETURN_COLUMN),
        )
        .sort("week_start")
        .select("week_id", "week_start", "week_end", WEEK_RETURN_COLUMN)
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(
    daily: pl.DataFrame,
    weekly: pl.DataFrame,
    *,
    risk_free: float = 0.0,
    states: pl.DataFrame | None = None,
    cvar_alpha: float = 0.95,
    cvar_window: int = 252,
    audit: pl.DataFrame | None = None,
    actual_audit: pl.DataFrame | None = None,
    targets: pl.DataFrame | None = None,
    actuals: pl.DataFrame | None = None,
    trades: pl.DataFrame | None = None,
    solves: pl.DataFrame | None = None,
) -> MetricSet:
    """Compute the risk-first metric set of one backtest path.

    Args:
        daily: Daily valuation with ``trade_date, nav, daily_return`` and,
            optionally, ``cash`` and ``cost``.
        weekly: Output of :func:`build_weekly_returns`. Every
            ``week_start``/``week_end`` must lie inside the daily range, so a
            full-sample weekly frame cannot stand in for an aligned slice.
        risk_free: Annualised risk-free rate; divided by 252 per day. Zero by
            default, matching the frozen evaluation protocol.
        states: Optional ``trade_date, state`` regime table; without it every
            ``stress_*`` metric is ``None``.
        cvar_alpha: CVaR confidence level, ``0.95`` by default.
        cvar_window: Rolling window of the realised violation layer; that layer
            stays empty -- and ``realized_layer_measured`` stays ``False`` --
            until a full window exists.
        audit: CVaR audit table (``signal_date, budget, target_violation,
            actual_violation``) attributed to signal dates; it feeds the target
            layer and the budgets of the realised layer. Without it both audit
            layers read zero and ``audit_layers_measured`` is ``False``.
        actual_audit: The same audit rows attributed to their *execution*
            dates, feeding only the actual layer. ``None`` reuses ``audit``,
            which is correct only if that table is already keyed by execution
            day. Comparisons pass the two date keys separately because the
            engine measures ``actual_violation`` on the execution day.
        targets: Target-weight table used for the target/actual deviation.
        actuals: Post-execution weight table used for the same deviation.
        trades: Execution ledger used for fill rate, unfilled notional and
            turnover.
        solves: Solve log used for the failure, fallback and tolerance rates.

    Returns:
        A :class:`MetricSet` over every row of ``daily``. Metrics whose input
        table was not supplied are reported as ``0.0`` rather than guessed; the
        two ``*_measured`` flags say which zeros mean "not measured" instead of
        "compliant".

    Raises:
        ValueError: If a required column is missing, the path is empty or
            non-finite, a week leaves the daily range, or a parameter is out of
            range.
        TypeError: If a date column or ``states`` has the wrong type.
    """
    if isinstance(cvar_window, bool) or not isinstance(cvar_window, int):
        raise TypeError(f"cvar_window must be an int, got {type(cvar_window)}")
    if cvar_window < 1:
        raise ValueError(f"cvar_window must be positive, got {cvar_window}")
    alpha = float(cvar_alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"cvar_alpha must be in (0, 1), got {alpha}")
    if isinstance(risk_free, bool) or not isinstance(risk_free, (int, float)):
        raise TypeError(f"risk_free must be a number, got {type(risk_free)}")
    if weekly is None or not isinstance(weekly, pl.DataFrame):
        raise TypeError("weekly must be a polars DataFrame")

    dates, nav, returns = _daily_path(daily)
    n_days = len(dates)
    weekly_returns = _weekly_returns(weekly, dates[0], dates[-1])

    drawdown, duration = _drawdown(nav)
    cumulative_cost = (
        float(_column_values(daily, COL_COST).sum())
        if COL_COST in daily.columns
        else 0.0
    )
    cash_ratio = (
        float(np.mean(_column_values(daily, COL_CASH) / nav))
        if COL_CASH in daily.columns
        else 0.0
    )

    growth = float(nav[-1] / nav[0])
    annualized_net = growth ** (ANNUALIZATION_DAYS / n_days) - 1.0
    annualized_gross = (
        float((nav[-1] + cumulative_cost) / nav[0])
        ** (ANNUALIZATION_DAYS / n_days)
        - 1.0
    )

    sample_std = float(np.std(returns, ddof=1)) if n_days > 1 else 0.0
    volatility = sample_std * np.sqrt(ANNUALIZATION_DAYS)
    excess = returns - float(risk_free) / ANNUALIZATION_DAYS
    mean_excess = float(np.mean(excess))
    sharpe = (
        mean_excess / sample_std * np.sqrt(ANNUALIZATION_DAYS)
        if sample_std > 0.0
        else 0.0
    )
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    sortino = (
        mean_excess * ANNUALIZATION_DAYS / (downside * np.sqrt(ANNUALIZATION_DAYS))
        if downside > 0.0
        else 0.0
    )
    calmar = annualized_net / drawdown if drawdown > 0.0 else 0.0

    target_values = _audit_values(audit, TARGET_VIOLATION_COLUMN)
    actual_values = _audit_values(
        audit if actual_audit is None else actual_audit,
        ACTUAL_VIOLATION_COLUMN,
    )
    realized_values = _realized_violations(
        dates, returns, audit, alpha, cvar_window
    )
    target_frequency, target_mean, target_max = _violation_stats(target_values)
    actual_frequency, actual_mean, actual_max = _violation_stats(actual_values)
    realized_frequency, realized_mean, realized_max = _violation_stats(
        realized_values
    )
    stress_cvar, stress_drawdown, stress_volatility, stress_loss_ratio = (
        _stress_metrics(dates, nav, returns, states, alpha)
    )
    fill_rate, unfilled = _fill_metrics(trades)
    solve_failure, fallback, tolerance = _solve_rates(solves)

    return MetricSet(
        realized_daily_cvar=empirical_cvar(returns, alpha),
        cvar_alpha=alpha,
        cvar_window=cvar_window,
        max_drawdown=drawdown,
        max_drawdown_duration=duration,
        worst_daily_return=float(returns.min()),
        worst_weekly_return=(
            float(weekly_returns.min()) if weekly_returns.size else 0.0
        ),
        target_violation_frequency=target_frequency,
        target_violation_mean=target_mean,
        target_violation_max=target_max,
        actual_violation_frequency=actual_frequency,
        actual_violation_mean=actual_mean,
        actual_violation_max=actual_max,
        realized_violation_frequency=realized_frequency,
        realized_violation_mean=realized_mean,
        realized_violation_max=realized_max,
        audit_layers_measured=bool(target_values.size or actual_values.size),
        realized_layer_measured=bool(realized_values.size),
        stress_cvar=stress_cvar,
        stress_max_drawdown=stress_drawdown,
        stress_volatility=stress_volatility,
        stress_loss_day_ratio=stress_loss_ratio,
        annualized_return_net=annualized_net,
        annualized_return_gross=annualized_gross,
        annualized_volatility=float(volatility),
        sharpe=float(sharpe),
        sortino=float(sortino),
        calmar=float(calmar),
        cumulative_cost=cumulative_cost,
        turnover_annualized=_turnover_annualized(trades, dates, nav, n_days),
        mean_cash_ratio=cash_ratio,
        fill_rate=fill_rate,
        unfilled_notional=unfilled,
        solve_failure_rate=solve_failure,
        fallback_rate=fallback,
        tolerance_violation_rate=tolerance,
        target_actual_deviation=_target_actual_deviation(targets, actuals, dates),
        n_days=n_days,
        n_weeks=weekly.height,
        start=dates[0],
        end=dates[-1],
    )
