"""The three pre-registered core comparisons (design §14.1, §15).

Every comparison is "treatment versus control" on the intersection of the two
daily date grids. Nothing is dropped silently: the unpaired dates are counted
per strategy in ``alignment_table`` and exposed as
:attr:`CoreComparison.dropped_dates`. Metrics are always recomputed on the
aligned slice, never copied from a full-sample run, because a path metric such
as CVaR or maximum drawdown changes when a date leaves the sample.

The primary risk block lists the three violation layers separately
(``target_*``, ``actual_*``, ``realized_*``). ``configs/main.yaml`` still names
a single ``cvar_budget_violation_frequency``; merging the layers would hide
which stage of the budget promise failed, so the layered names are used here.

Each audit layer keeps its own date key. The audit table is dated by
``signal_date``, but ``actual_violation`` is measured when the target is filled,
on the next trading day. The target layer is therefore filtered on the signal
date and the actual layer on the derived execution date, exactly as
``alignment_table`` reports the common window it covers and the two row counts.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import polars as pl

from ..backtest.engine import BacktestArtifacts
from ..contracts import (
    COL_EXEC_DATE,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
)
from .metrics import MetricSet, build_weekly_returns, compute_metrics

__all__ = [
    "CORE_STRATEGIES",
    "ComparisonBundle",
    "CoreComparison",
    "METADATA_FIELDS",
    "PRIMARY_RISK_METRICS",
    "SECONDARY_RETURN_METRICS",
    "audit_by_execution_date",
    "build_core_comparisons",
]

#: The four core strategies of design §14.1.
CORE_STRATEGIES: Final[tuple[str, ...]] = (
    "main",
    "static_cvar",
    "factor_alpha",
    "soft_cvar",
)

#: ``MetricSet`` fields describing how the metrics were computed, not metrics:
#: no confidence-level or window difference between strategies is compared.
METADATA_FIELDS: Final[frozenset[str]] = frozenset({"cvar_alpha", "cvar_window"})

#: Primary (risk) metrics of every comparison, one entry per MetricSet field.
PRIMARY_RISK_METRICS: Final[tuple[str, ...]] = (
    "realized_daily_cvar",
    "max_drawdown",
    "max_drawdown_duration",
    "worst_daily_return",
    "worst_weekly_return",
    "target_violation_frequency",
    "target_violation_mean",
    "target_violation_max",
    "actual_violation_frequency",
    "actual_violation_mean",
    "actual_violation_max",
    "realized_violation_frequency",
    "realized_violation_mean",
    "realized_violation_max",
    "stress_cvar",
    "stress_max_drawdown",
    "stress_volatility",
    "stress_loss_day_ratio",
)

#: Secondary (return) metrics of every comparison.
SECONDARY_RETURN_METRICS: Final[tuple[str, ...]] = (
    "annualized_return_net",
    "annualized_return_gross",
    "annualized_volatility",
    "sharpe",
    "sortino",
    "calmar",
    "cumulative_cost",
)

#: ``(comparison_id, treatment, control, hypothesis)`` of design §14.1.
_CORE_PAIRS: Final[tuple[tuple[str, str, str, str], ...]] = (
    (
        "regime_value",
        "main",
        "static_cvar",
        "Dynamic HMM state budgets keep tail loss and budget violations "
        "smaller than a static normal-state budget without giving up return.",
    ),
    (
        "alpha_value",
        "main",
        "factor_alpha",
        "LambdaRank scores add return and ranking value over fixed-factor "
        "scores under identical risk controls.",
    ),
    (
        "hard_vs_soft",
        "main",
        "soft_cvar",
        "A hard CVaR constraint dominates a soft CVaR penalty on tail risk and "
        "budget compliance.",
    ),
)


@dataclass(frozen=True, slots=True)
class CoreComparison:
    """One paired comparison of a treatment against its control.

    ``common_start`` and ``common_end`` bound the intersection both strategies
    were evaluated on; ``dropped_dates`` counts, per strategy, the dates that
    fell outside it. ``differences`` holds ``treatment - control`` for every
    numeric metric of the aligned slices except the :data:`METADATA_FIELDS`,
    which describe how the metrics were computed rather than a strategy
    outcome.
    """

    comparison_id: str
    treatment: str
    control: str
    hypothesis: str
    primary_risk_metrics: tuple[str, ...]
    secondary_return_metrics: tuple[str, ...]
    common_start: dt.date
    common_end: dt.date
    dropped_dates: dict[str, int]
    treatment_metrics: MetricSet
    control_metrics: MetricSet
    differences: dict[str, float]


@dataclass(frozen=True, slots=True)
class ComparisonBundle:
    """The three core comparisons plus their long-form and alignment tables."""

    comparisons: tuple[CoreComparison, ...]
    metric_table: pl.DataFrame
    alignment_table: pl.DataFrame


def _between(
    frame: pl.DataFrame, column: str, start: dt.date, end: dt.date
) -> pl.DataFrame:
    """Rows whose ``column`` falls inside ``[start, end]``."""
    if column not in frame.columns:
        if frame.height:
            raise ValueError(f"table has no {column!r} column to align on")
        return frame
    return frame.filter((pl.col(column) >= start) & (pl.col(column) <= end))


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


def _aligned_metrics(
    run: BacktestArtifacts,
    dates: list[dt.date],
    calendar: pl.DataFrame,
    risk_free: float,
    *,
    states: pl.DataFrame | None = None,
    cvar_alpha: float = 0.95,
    cvar_window: int = 252,
) -> tuple[MetricSet, int, int]:
    """Recompute every metric of ``run`` on the aligned ``dates`` only.

    Returns the metric set plus the audit row counts of the two solver-side
    layers: the target rows dated by signal and the actual rows dated by
    execution.
    """
    daily = run.daily.filter(pl.col(COL_TRADE_DATE).is_in(dates)).sort(
        COL_TRADE_DATE
    )
    weekly = build_weekly_returns(daily, calendar)
    start, end = dates[0], dates[-1]
    target_audit = _between(run.cvar_audit, COL_SIGNAL_DATE, start, end)
    actual_audit = audit_by_execution_date(
        run.cvar_audit, run.daily, start, end
    )
    metrics = compute_metrics(
        daily,
        weekly,
        risk_free=risk_free,
        states=states,
        cvar_alpha=cvar_alpha,
        cvar_window=cvar_window,
        audit=target_audit,
        actual_audit=actual_audit,
        targets=_between(run.targets, COL_SIGNAL_DATE, start, end),
        actuals=run.actuals.filter(pl.col(COL_TRADE_DATE).is_in(dates)),
        trades=_between(run.trades, COL_EXEC_DATE, start, end),
        solves=_between(run.solves, COL_SIGNAL_DATE, start, end),
    )
    return metrics, target_audit.height, actual_audit.height


def _differences(treatment: MetricSet, control: MetricSet) -> dict[str, float]:
    """``treatment - control`` for every numeric metric both sides report.

    :data:`METADATA_FIELDS` are skipped before the type check: they record how
    the metrics were computed and their identical values across strategies are
    not a measured difference.
    """
    result: dict[str, float] = {}
    for field in dataclasses.fields(MetricSet):
        if field.name in METADATA_FIELDS:
            continue
        left = getattr(treatment, field.name)
        right = getattr(control, field.name)
        if isinstance(left, float) and isinstance(right, float):
            result[field.name] = left - right
    return result


def _metric_rows(strategy: str, metrics: MetricSet) -> list[tuple[str, str, float]]:
    """Long-form ``(strategy, metric, value)`` rows of one metric set.

    Float fields are reported as they are; the two ``*_measured`` flags are
    reported as ``1.0``/``0.0`` because the table's only value column is
    ``Float64``. Dropping them would make a ``0.0`` violation count in a report
    ambiguous between "not measured" and "compliant". :data:`METADATA_FIELDS`
    are skipped for the same reason as in :func:`_differences`: a ``0.95``
    alpha row is not a metric any strategy can be ranked on.
    """
    rows: list[tuple[str, str, float]] = []
    for field in dataclasses.fields(MetricSet):
        if field.name in METADATA_FIELDS:
            continue
        value = getattr(metrics, field.name)
        if isinstance(value, float):
            rows.append((strategy, field.name, value))
        elif isinstance(value, bool):
            rows.append((strategy, field.name, 1.0 if value else 0.0))
    return rows


def build_core_comparisons(
    runs: dict[str, BacktestArtifacts],
    *,
    calendar: pl.DataFrame,
    risk_free: float = 0.0,
    states: Mapping[str, pl.DataFrame] | None = None,
    cvar_alpha: float = 0.95,
    cvar_window: int = 252,
) -> ComparisonBundle:
    """Build the regime, alpha and hard-versus-soft comparisons.

    Args:
        runs: Finished backtest artifacts keyed by strategy name; all of
            :data:`CORE_STRATEGIES` must be present.
        calendar: Trading calendar with ``trade_date, week_id`` used to rebuild
            each strategy's weekly returns on its aligned slice.
        risk_free: Annualised risk-free rate handed to
            :func:`~cvar_portfolio.evaluation.metrics.compute_metrics`.
        states: Optional ``strategy -> (trade_date, state)`` regime table. A
            strategy missing from the mapping keeps ``stress_*`` as ``None``,
            exactly as calling ``compute_metrics`` without ``states`` does.
        cvar_alpha: CVaR confidence level handed to ``compute_metrics``.
        cvar_window: Rolling window of the realised violation layer.

    Returns:
        A :class:`ComparisonBundle` with the three comparisons in design order,
        a long-form ``strategy, metric, value`` table and a per-comparison
        alignment table. The long-form table carries every float metric except
        the :data:`METADATA_FIELDS` -- ``cvar_alpha``/``cvar_window`` describe
        how the metrics were computed, not a strategy outcome -- plus the
        ``audit_layers_measured`` and ``realized_layer_measured`` flags as
        ``1.0``/``0.0``, so a report can tell a "not measured" zero from a
        compliant one. The alignment table reports the common window
        (``common_start``/``common_end``), the common and dropped daily dates,
        plus ``n_target_audit_rows`` (rows dated by signal) and
        ``n_actual_audit_rows`` (rows dated by execution), so the two solver
        layers can be checked against the slice they claim to cover. A strategy
        that takes part in several comparisons is listed once in
        ``metric_table``, from the first comparison it appears in; its aligned
        slice is therefore reported explicitly rather than averaged.

    Raises:
        KeyError: Naming the core strategy that is absent from ``runs``.
        ValueError: If two strategies share no daily date.
        TypeError: If a run is not a :class:`BacktestArtifacts`.
    """
    for name in CORE_STRATEGIES:
        if name not in runs:
            raise KeyError(f"missing core strategy run(s): {name}")
    for name in CORE_STRATEGIES:
        if not isinstance(runs[name], BacktestArtifacts):
            raise TypeError(f"run {name!r} must be a BacktestArtifacts")

    comparisons: list[CoreComparison] = []
    metric_rows: list[tuple[str, str, float]] = []
    alignment_rows: list[
        tuple[str, str, dt.date, dt.date, int, int, int, int]
    ] = []
    seen: set[tuple[str, str]] = set()

    for comparison_id, treatment, control, hypothesis in _CORE_PAIRS:
        left = runs[treatment]
        right = runs[control]
        left_dates = set(left.daily[COL_TRADE_DATE].to_list())
        right_dates = set(right.daily[COL_TRADE_DATE].to_list())
        common = sorted(left_dates & right_dates)
        if not common:
            raise ValueError(
                f"{comparison_id}: {treatment} and {control} share no daily date"
            )
        dropped = {
            treatment: len(left_dates - set(common)),
            control: len(right_dates - set(common)),
        }
        aligned = _aligned_metrics(
            left,
            common,
            calendar,
            risk_free,
            states=None if states is None else states.get(treatment),
            cvar_alpha=cvar_alpha,
            cvar_window=cvar_window,
        )
        treatment_metrics, treatment_targets, treatment_actuals = aligned
        control_metrics, control_targets, control_actuals = _aligned_metrics(
            right,
            common,
            calendar,
            risk_free,
            states=None if states is None else states.get(control),
            cvar_alpha=cvar_alpha,
            cvar_window=cvar_window,
        )
        comparisons.append(
            CoreComparison(
                comparison_id=comparison_id,
                treatment=treatment,
                control=control,
                hypothesis=hypothesis,
                primary_risk_metrics=PRIMARY_RISK_METRICS,
                secondary_return_metrics=SECONDARY_RETURN_METRICS,
                common_start=common[0],
                common_end=common[-1],
                dropped_dates=dropped,
                treatment_metrics=treatment_metrics,
                control_metrics=control_metrics,
                differences=_differences(treatment_metrics, control_metrics),
            )
        )
        for name, metrics, n_targets, n_actuals in (
            (treatment, treatment_metrics, treatment_targets, treatment_actuals),
            (control, control_metrics, control_targets, control_actuals),
        ):
            alignment_rows.append(
                (
                    comparison_id,
                    name,
                    common[0],
                    common[-1],
                    len(common),
                    dropped[name],
                    n_targets,
                    n_actuals,
                )
            )
            for row in _metric_rows(name, metrics):
                if (row[0], row[1]) in seen:
                    continue
                seen.add((row[0], row[1]))
                metric_rows.append(row)

    metric_table = pl.DataFrame(
        {
            "strategy": [row[0] for row in metric_rows],
            "metric": [row[1] for row in metric_rows],
            "value": [row[2] for row in metric_rows],
        },
        schema={"strategy": pl.String, "metric": pl.String, "value": pl.Float64},
    )
    alignment_table = pl.DataFrame(
        {
            "comparison_id": [row[0] for row in alignment_rows],
            "strategy": [row[1] for row in alignment_rows],
            "common_start": [row[2] for row in alignment_rows],
            "common_end": [row[3] for row in alignment_rows],
            "n_common_dates": [row[4] for row in alignment_rows],
            "n_dropped": [row[5] for row in alignment_rows],
            "n_target_audit_rows": [row[6] for row in alignment_rows],
            "n_actual_audit_rows": [row[7] for row in alignment_rows],
        },
        schema={
            "comparison_id": pl.String,
            "strategy": pl.String,
            "common_start": pl.Date,
            "common_end": pl.Date,
            "n_common_dates": pl.Int64,
            "n_dropped": pl.Int64,
            "n_target_audit_rows": pl.Int64,
            "n_actual_audit_rows": pl.Int64,
        },
    )
    return ComparisonBundle(
        comparisons=tuple(comparisons),
        metric_table=metric_table,
        alignment_table=alignment_table,
    )
