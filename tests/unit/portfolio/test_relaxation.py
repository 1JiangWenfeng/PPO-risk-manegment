"""Ordered relaxation ladder (design §12.4).

The ladder must widen constraints in exactly one order and must never invent a
portfolio: stock caps of incumbents relax first, the turnover cap second, and a
still-infeasible request returns the pre-trade book with status ``no_trade``.

Fixtures use the stress state (cash floor 0.30, stock cap 0.03) so a forced
sale of the pre-trade book conflicts with the 50% turnover cap. Expected caps
and floors are read from the frozen configuration, never hardcoded.
"""

from __future__ import annotations

import numpy as np
import pytest
from fixtures import (
    STRESS,
    all_cash_pre,
    cash_floor,
    flat_returns,
    main_config,
    make_request,
    stock_cap,
)

from cvar_portfolio.config import ExperimentConfig
from cvar_portfolio.portfolio import optimize_hard, solve_with_relaxation


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return main_config()


def test_incumbent_cap_is_relaxed_before_the_turnover_cap(
    config: ExperimentConfig,
) -> None:
    # Pre-trade book: 90% in an incumbent that is outside the new Top-50
    # (hold-or-reduce only), 10% cash. The stress cap 0.03 would force an 87%
    # sale, i.e. 87% turnover, above the 50% cap. Relaxing the incumbent cap to
    # its pre-weight restores feasibility without touching turnover.
    pre = np.array([0.90, 0.0, 0.0, 0.10])
    request = make_request(
        config,
        flat_returns(3, 12),
        scores=np.array([0.1, 0.9, 0.8]),
        pre_weights=pre,
        probabilities=STRESS,
        can_increase=np.array([False, True, True]),
        gamma=1.0,
        turnover_cap=0.5,
        scale=0.5,
    )

    result = solve_with_relaxation(request, "hard")

    assert result.status == "optimal"
    assert [event.kind for event in result.events] == [
        "relax_stock_cap_for_incumbents"
    ]
    event = result.events[0]
    assert event.order == 1
    assert event.original == pytest.approx(stock_cap(config, STRESS))
    assert event.relaxed == pytest.approx(pre[0])
    assert result.turnover <= request.turnover_cap + 1e-6
    assert result.target_weights[0] <= pre[0] + 1e-6
    assert result.cash_weight >= cash_floor(config, STRESS) - 1e-6


def test_turnover_cap_is_raised_only_after_the_incumbent_relaxation_fails(
    config: ExperimentConfig,
) -> None:
    # 80% sits in an asset that must be exited (scenario validity), 10% in an
    # incumbent, 10% cash. Exiting the invalid asset alone costs 80% turnover,
    # so relaxing the incumbent cap cannot help; the ladder must then raise the
    # turnover cap to the minimum the unconstrained solve needs.
    pre = np.array([0.80, 0.10, 0.0, 0.10])
    request = make_request(
        config,
        flat_returns(3, 12),
        scores=np.array([1.0, 0.0, 1.0]),
        pre_weights=pre,
        probabilities=STRESS,
        can_increase=np.array([True, False, True]),
        forced_exit=np.array([True, False, False]),
        gamma=0.5,
        turnover_cap=0.5,
        scale=0.5,
    )

    result = solve_with_relaxation(request, "hard")

    kinds = [event.kind for event in result.events]
    assert result.status == "optimal"
    assert kinds == [
        "relax_stock_cap_for_incumbents",
        "raise_turnover_cap_to_required_minimum",
    ]
    assert [event.order for event in result.events] == [1, 2]
    assert result.events[0].original == pytest.approx(stock_cap(config, STRESS))
    assert result.events[0].relaxed == pytest.approx(pre[1])
    assert result.events[1].original == pytest.approx(request.turnover_cap)
    assert result.events[1].relaxed > request.turnover_cap
    assert result.turnover <= result.events[1].relaxed + 1e-6
    assert result.target_weights[0] == 0.0


def test_request_that_stays_infeasible_returns_the_pre_trade_book(
    config: ExperimentConfig,
) -> None:
    # Cash cannot cover the state floor plus the cost reserve of exiting the
    # whole book, so every ladder step is infeasible.
    n_assets = 2
    pre = np.array([0.5, 0.5, 0.0])
    request = make_request(
        config,
        flat_returns(n_assets, 12),
        scores=np.array([1.0, 1.0]),
        pre_weights=pre,
        probabilities=STRESS,
        forced_exit=np.ones(n_assets, dtype=bool),
        gamma=0.5,
        cost_rate=5.0,
        scale=0.5,
    )

    result = solve_with_relaxation(request, "hard")

    assert result.status == "no_trade"
    assert np.array_equal(result.target_weights, pre[:n_assets])
    assert result.cash_weight == pytest.approx(pre[n_assets])
    assert result.turnover == pytest.approx(0.0)
    assert "feasible" in result.message.lower()
    assert result.backend == "slsqp"


def test_hard_ladder_is_a_thin_wrapper_over_the_hard_solver(
    config: ExperimentConfig,
) -> None:
    n_assets = 3
    request = make_request(
        config,
        flat_returns(n_assets, 12),
        scores=np.array([1.0, 0.6, 0.2]),
        pre_weights=all_cash_pre(n_assets),
        gamma=0.5,
        scale=0.5,
    )

    direct = optimize_hard(request)
    ladder = solve_with_relaxation(request, "hard")

    assert direct.status == "optimal"
    assert ladder.events == ()
    assert np.array_equal(ladder.target_weights, direct.target_weights)


def test_soft_ladder_uses_the_request_rho(config: ExperimentConfig) -> None:
    n_assets = 2
    request = make_request(
        config,
        flat_returns(n_assets, 20, loss=0.10, gain=0.002),
        scores=np.array([1.0, 1.0]),
        pre_weights=all_cash_pre(n_assets),
        gamma=0.0,
        scale=0.0005,
        rho=2.0,
    )

    result = solve_with_relaxation(request, "soft")

    assert result.status == "optimal"
    assert result.slack > 0.0


def test_unknown_method_is_rejected(config: ExperimentConfig) -> None:
    request = make_request(
        config,
        flat_returns(2, 8),
        scores=np.array([1.0, 1.0]),
        pre_weights=all_cash_pre(2),
        gamma=0.5,
        scale=0.5,
    )

    with pytest.raises(ValueError):
        solve_with_relaxation(request, "convex")
