"""Empirical CVaR of a daily portfolio return series (design §11.2).

Two numbers in Stage 4 must share one tail definition: the CVaR that the
Rockafellar-Uryasev hard constraint bounds, and the CVaR of the reference
strategy that calibrates the state budgets. This module is that single
definition, so budget calibration and constraint checking cannot drift apart.

Tail convention
---------------
For scenario portfolio returns ``r_1..r_S`` and confidence ``alpha``::

    var  = -quantile(r, 1 - alpha)
    cvar = -mean(r[r <= -var])

The sample quantile is linearly interpolated; the tail is every scenario whose
return is at or below it. When several returns are tied exactly at the
quantile, more than ``(1 - alpha) * S`` scenarios enter the tail and the
estimate is their unweighted mean, which can sit slightly *below* the
continuous linearisation -- a conservative direction for a risk budget.

A tail whose mean return is positive contains no loss at all, so the reported
figure is floored at zero: a budget is never negative and a profitable
reference strategy calibrates to "no risk allowed" rather than to a reward.
"""

from __future__ import annotations

import numpy as np

__all__ = ["empirical_cvar"]


def empirical_cvar(returns: np.ndarray, alpha: float) -> float:
    """Return the empirical CVaR (mean tail loss) of portfolio returns.

    Args:
        returns: 1-D array of per-scenario portfolio returns (a loss is
            negative). All entries must be finite.
        alpha: Confidence level in ``(0, 1)``; ``0.95`` puts the tail at the
            worst 5% of scenarios.

    Returns:
        Non-negative single-period loss: the mean loss of the scenarios at or
        below the ``1 - alpha`` quantile, floored at ``0.0``.

    Raises:
        ValueError: If ``returns`` is not 1-D, is empty, or holds a non-finite
            value, or if ``alpha`` is outside ``(0, 1)``.
    """
    values = np.asarray(returns, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("returns must contain at least one scenario")
    if not np.isfinite(values).all():
        raise ValueError("returns must be finite; fill missing scenarios first")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a number, got {type(alpha).__name__}")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")

    quantile = float(np.quantile(values, 1.0 - alpha))
    tail = values[values <= quantile]
    return max(0.0, -float(tail.mean()))
