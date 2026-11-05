"""Risk-first evaluation of finished backtest artifacts (design §15).

Modules:

* :mod:`cvar_portfolio.evaluation.metrics` -- the metric set of one path, with
  the three CVaR budget-violation layers kept apart;
* :mod:`cvar_portfolio.evaluation.comparisons` -- the three pre-registered
  core comparisons on paired date intersections.

Nothing here trains, re-optimises or re-runs a backtest: evaluation only reads
immutable :class:`~cvar_portfolio.backtest.engine.BacktestArtifacts`, so it can
never alter the frozen model selection.
"""

from __future__ import annotations

from .comparisons import (
    CORE_STRATEGIES,
    PRIMARY_RISK_METRICS,
    SECONDARY_RETURN_METRICS,
    ComparisonBundle,
    CoreComparison,
    build_core_comparisons,
)
from .metrics import MetricSet, build_weekly_returns, compute_metrics

__all__ = [
    "CORE_STRATEGIES",
    "ComparisonBundle",
    "CoreComparison",
    "MetricSet",
    "PRIMARY_RISK_METRICS",
    "SECONDARY_RETURN_METRICS",
    "build_core_comparisons",
    "build_weekly_returns",
    "compute_metrics",
]
