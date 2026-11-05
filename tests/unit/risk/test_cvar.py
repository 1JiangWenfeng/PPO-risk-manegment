"""Empirical CVaR tail convention (design §11.2).

The file pins the exact tail definition shared by the budget calibration and
the optimizer constraint::

    var  = -quantile(returns, 1 - alpha)
    cvar = -mean(returns[returns <= -var])

Every expected value is hand-computable, and each hand-computed case is
cross-checked against an independent minimisation of the Rockafellar-Uryasev
objective ``eta + 1/((1-alpha)S) * sum max(L_s - eta, 0)`` over the scenario
breakpoints, so the sample definition cannot silently drift away from the
linearisation the optimizer uses. One test pins the tie behaviour: scenario
returns tied at the quantile all enter the tail, which is documented in the
module docstring of :mod:`cvar_portfolio.risk.cvar`.
"""

from __future__ import annotations

import numpy as np
import pytest

from cvar_portfolio.risk import empirical_cvar


def _ru_cvar(returns: np.ndarray, alpha: float) -> float:
    """Independent Rockafellar-Uryasev minimisation over scenario breakpoints."""
    losses = -np.asarray(returns, dtype=float)
    scale = 1.0 / ((1.0 - alpha) * losses.size)
    return float(
        min(
            eta + scale * float(np.maximum(losses - eta, 0.0).sum())
            for eta in np.unique(losses)
        )
    )


def test_95_percent_cvar_of_the_worst_scenario_matches_the_linearisation() -> None:
    # One scenario loses 10%, nineteen gain 1%: the 95% tail is the single loss.
    returns = np.array([-0.10] + [0.01] * 19)

    value = empirical_cvar(returns, 0.95)

    assert value == pytest.approx(0.10)
    assert value == pytest.approx(_ru_cvar(returns, 0.95))


def test_90_and_95_percent_cvar_match_hand_calculations() -> None:
    # Sorted: -0.10, -0.06, then 18 x +0.02.
    # 95%: quantile(0.05) = -0.062 -> tail {-0.10}          -> 0.10
    # 90%: quantile(0.10) = +0.012 -> tail {-0.10, -0.06}   -> 0.08
    returns = np.array([-0.10, -0.06] + [0.02] * 18)

    assert empirical_cvar(returns, 0.95) == pytest.approx(0.10)
    assert empirical_cvar(returns, 0.90) == pytest.approx(0.08)
    for alpha in (0.90, 0.95):
        assert empirical_cvar(returns, alpha) == pytest.approx(_ru_cvar(returns, alpha))


def test_tied_returns_at_the_quantile_all_enter_the_tail() -> None:
    # Sorted: -0.10, -0.05, -0.05, then 17 x +0.01.
    # quantile(0.10) == -0.05, so the tail is all three non-positive scenarios.
    returns = np.array([-0.10, -0.05, -0.05] + [0.01] * 17)

    value = empirical_cvar(returns, 0.90)

    assert value == pytest.approx(0.20 / 3.0)
    assert empirical_cvar(returns, 0.95) == pytest.approx(0.10)
    # Ties make the unweighted tail mean slightly lower than the linearisation.
    assert value < _ru_cvar(returns, 0.90)


def test_a_profitable_tail_reports_zero_loss() -> None:
    assert empirical_cvar(np.full(20, 0.005), 0.95) == 0.0

    mixed = np.array([-0.02] + [0.01] * 19)
    assert empirical_cvar(mixed, 0.95) == pytest.approx(0.02)


def test_invalid_alpha_or_input_is_rejected() -> None:
    returns = np.array([0.01, -0.01])

    with pytest.raises(ValueError):
        empirical_cvar(returns, 0.0)
    with pytest.raises(ValueError):
        empirical_cvar(returns, 1.0)
    with pytest.raises(ValueError):
        empirical_cvar(returns, 1.5)
    with pytest.raises(ValueError):
        empirical_cvar(np.array([]), 0.95)
    with pytest.raises(ValueError):
        empirical_cvar(np.array([[0.01, -0.01]]), 0.95)
    with pytest.raises(ValueError):
        empirical_cvar(np.array([0.01, np.nan]), 0.95)
