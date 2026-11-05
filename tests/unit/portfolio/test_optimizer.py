"""Hard and soft CVaR optimizer contract (design §12.1-§12.4).

Every fixture is small enough to reason about by hand. The tests pin the
constraint set one requirement at a time (weights/cash, caps, incumbent and
forced-exit rules, CVaR, turnover, cost reserve), the two objective terms, the
Rockafellar-Uryasev linearisation, the soft slack charge, determinism and an
independent ``trust-constr`` cross-check on random small problems.

State cash floors and stock caps always come from ``configs/main.yaml`` through
``fixtures.cash_floor`` / ``fixtures.stock_cap``; no design constant is copied
into this file.
"""

from __future__ import annotations

import numpy as np
import pytest
from fixtures import (
    LOW,
    MULTIPLIERS,
    STRESS,
    all_cash_pre,
    budget_of,
    cash_floor,
    flat_returns,
    main_config,
    make_request,
    stock_cap,
)
from scipy.optimize import Bounds, LinearConstraint, minimize

from cvar_portfolio.config import ExperimentConfig
from cvar_portfolio.portfolio import (
    OptimizationRequest,
    optimize_hard,
    optimize_soft,
)
from cvar_portfolio.portfolio import optimizer as optimizer_module


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return main_config()


def _assert_long_only_book(
    result, config: ExperimentConfig, probabilities=LOW, pre=None
) -> None:
    weights = result.target_weights
    cash = result.cash_weight
    tolerance = 1e-6
    assert (weights >= 0.0).all()
    assert cash >= 0.0
    assert weights.sum() + cash == pytest.approx(1.0, abs=1e-8)
    assert weights.max() <= stock_cap(config, probabilities) + tolerance
    assert cash >= cash_floor(config, probabilities) - tolerance
    if pre is not None:
        assert result.turnover == pytest.approx(
            0.5 * float(np.abs(np.append(weights, cash) - pre).sum()), abs=1e-9
        )


def test_optimal_solution_holds_weight_cash_and_cap_constraints(
    config: ExperimentConfig,
) -> None:
    returns = np.tile(np.array([0.01, -0.005, 0.002, 0.001]), (20, 1))
    pre = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    request = make_request(
        config,
        returns,
        scores=np.array([0.9, 0.5, 0.2, 0.0]),
        pre_weights=pre,
        gamma=0.5,
    )

    result = optimize_hard(request)

    assert result.status == "optimal"
    assert result.backend == "slsqp"
    _assert_long_only_book(result, config, pre=pre)
    assert result.objective_value == pytest.approx(
        result.score_term + result.penalty_term, abs=1e-12
    )
    assert result.residuals.weight_sum <= config.optimizer.weights_sum_tolerance
    assert result.residuals.cash_floor <= 1e-6
    assert result.residuals.stock_cap <= 1e-6
    assert result.residuals.min_weight <= 1e-6
    assert result.clamp_adjustment <= 1e-9


def test_full_investment_from_all_cash_reports_turnover_one(
    config: ExperimentConfig,
) -> None:
    # 20 assets x 5% state cap = exactly 100%: the pre-trade book is all cash,
    # so turnover is 0.5 * (1.0 stocks + 1.0 cash) == 1.0. The cost rate is 0
    # because a positive reserve necessarily holds some cash back.
    n_assets = 20
    returns = flat_returns(n_assets, 20, gain=0.001)
    request = make_request(
        config,
        returns,
        scores=np.full(n_assets, 0.5),
        pre_weights=all_cash_pre(n_assets),
        gamma=0.0,
        cost_rate=0.0,
        turnover_cap=1.0,
        scale=0.5,
    )

    result = optimize_hard(request)

    assert result.status == "optimal"
    assert result.turnover == pytest.approx(1.0, abs=1e-8)
    assert result.cash_weight == pytest.approx(0.0, abs=1e-8)
    assert result.target_weights == pytest.approx(
        np.full(n_assets, stock_cap(config, LOW)), abs=1e-8
    )


def test_unchanged_book_reports_zero_turnover(config: ExperimentConfig) -> None:
    pre = all_cash_pre(2)
    request = make_request(
        config,
        flat_returns(2, 8),
        scores=np.array([1.0, 1.0]),
        pre_weights=pre,
        forced_exit=np.ones(2, dtype=bool),
        gamma=0.5,
    )

    result = optimize_hard(request)

    assert result.status == "optimal"
    assert result.turnover == pytest.approx(0.0, abs=1e-12)
    assert result.target_weights == pytest.approx(pre[:2], abs=1e-12)
    assert result.cash_weight == pytest.approx(pre[2], abs=1e-12)


def test_incumbent_is_hold_or_reduce_only_while_candidate_can_increase(
    config: ExperimentConfig,
) -> None:
    pre = np.array([0.02, 0.0, 0.98])
    request = make_request(
        config,
        flat_returns(2, 12),
        scores=np.array([0.0, 1.0]),
        pre_weights=pre,
        can_increase=np.array([False, True]),
        gamma=0.5,
    )

    result = optimize_hard(request)

    cap = stock_cap(config, LOW)
    assert result.status == "optimal"
    assert result.target_weights[0] <= pre[0] + 1e-9
    assert result.target_weights[1] == pytest.approx(cap, abs=1e-6)
    assert result.target_weights[1] > result.target_weights[0]
    assert result.residuals.no_increase <= 1e-6


def test_incumbent_clip_binds_when_it_is_the_best_asset(
    config: ExperimentConfig,
) -> None:
    # The incumbent is the most attractive asset: top score and a return series
    # with no tail loss, so the unconstrained optimum pushes it to the state cap
    # while its pre-trade weight sits below that cap. Only the hold-or-reduce
    # clip can stop the increase.
    n_assets = 2
    pre = np.array([0.02, 0.0, 0.98])
    returns = flat_returns(n_assets, 12, loss=0.0, gain=0.001)
    scores = np.array([1.0, 0.0])
    held = make_request(
        config,
        returns,
        scores=scores,
        pre_weights=pre,
        can_increase=np.array([False, True]),
        gamma=0.5,
    )
    released = make_request(
        config,
        returns,
        scores=scores,
        pre_weights=pre,
        can_increase=np.array([True, True]),
        gamma=0.5,
    )

    cap = stock_cap(config, LOW)
    incumbent = optimize_hard(held)
    unconstrained = optimize_hard(released)

    assert pre[0] < cap - 1e-6
    assert incumbent.status == "optimal"
    assert incumbent.target_weights[0] == pytest.approx(pre[0], abs=1e-8)
    assert incumbent.target_weights[0] < cap - 1e-6
    assert incumbent.residuals.no_increase <= 1e-6
    assert unconstrained.status == "optimal"
    assert unconstrained.target_weights[0] == pytest.approx(cap, abs=1e-6)
    assert unconstrained.target_weights[0] > incumbent.target_weights[0] + 1e-6


def test_hard_cvar_constraint_binds_and_stays_inside_the_budget(
    config: ExperimentConfig,
) -> None:
    # Scenario 0 loses 10% on every asset, the other 19 gain 0.2%. Best
    # unconstrained book invests 10% and has 1% CVaR; the budget is 5bp.
    n_assets = 2
    returns = flat_returns(n_assets, 20, loss=0.10, gain=0.002)
    scale = 0.0005
    budget = budget_of(config, scale, LOW)
    pre = all_cash_pre(n_assets)
    request = make_request(
        config,
        returns,
        scores=np.array([1.0, 1.0]),
        pre_weights=pre,
        gamma=0.0,
        scale=scale,
    )

    result = optimize_hard(request)

    assert result.status == "optimal"
    assert result.budget == pytest.approx(budget)
    assert result.modeled_cvar <= budget + config.optimizer.cvar_tolerance
    assert result.modeled_cvar == pytest.approx(budget, abs=1e-6)
    assert result.target_weights.sum() < 2 * stock_cap(config, LOW)
    assert result.residuals.cvar <= config.optimizer.cvar_tolerance


def test_ru_linearisation_equals_empirical_cvar_with_an_integer_tail(
    config: ExperimentConfig,
) -> None:
    # 20 scenarios at 95% -> one scenario in the tail, no ties at the quantile:
    # losses are 0.10, 0.02, then 18 x -0.03 (times invested weight).
    returns = np.empty((20, 2))
    returns[0, :] = -0.10
    returns[1, :] = -0.02
    returns[2:, :] = 0.03
    request = make_request(
        config,
        returns,
        scores=np.array([1.0, 0.5]),
        pre_weights=all_cash_pre(2),
        gamma=0.5,
        scale=5.0,
    )

    result = optimize_hard(request)

    invested = float(result.target_weights.sum())
    assert result.status == "optimal"
    assert invested == pytest.approx(2 * stock_cap(config, LOW), abs=1e-7)
    assert result.modeled_cvar == pytest.approx(result.empirical_cvar, abs=1e-9)
    assert result.modeled_cvar == pytest.approx(0.10 * invested, abs=1e-7)


def test_soft_method_exceeds_the_budget_and_charges_rho_per_unit_slack(
    config: ExperimentConfig,
) -> None:
    returns = flat_returns(2, 20, loss=0.10, gain=0.002)
    scale = 0.0005
    budget = budget_of(config, scale, LOW)
    rho = 2.0
    request = make_request(
        config,
        returns,
        scores=np.array([1.0, 1.0]),
        pre_weights=all_cash_pre(2),
        gamma=0.0,
        scale=scale,
        rho=rho,
    )

    result = optimize_soft(request, rho)

    squared = float(result.target_weights @ result.target_weights)
    assert result.status == "optimal"
    assert result.slack > 0.0
    assert result.modeled_cvar > budget
    assert result.slack == pytest.approx(result.modeled_cvar - budget, abs=1e-7)
    assert result.penalty_term == pytest.approx(
        request.gamma * squared + rho * result.slack, abs=1e-9
    )
    # The soft arm invests more than the hard arm on the same fixtures.
    hard = optimize_hard(request)
    assert result.target_weights.sum() > hard.target_weights.sum()


def test_cash_covers_the_state_floor_plus_the_estimated_cost(
    config: ExperimentConfig,
) -> None:
    n_assets = 4
    pre = np.array([0.20, 0.0, 0.0, 0.0, 0.80])
    cost_rate = 0.01
    request = make_request(
        config,
        flat_returns(n_assets, 20, gain=0.001),
        scores=np.array([1.0, 0.9, 0.8, 0.7]),
        pre_weights=pre,
        probabilities=STRESS,
        gamma=0.5,
        cost_rate=cost_rate,
        scale=0.5,
    )

    result = optimize_hard(request)

    floor = cash_floor(config, STRESS)
    traded = float(np.abs(result.target_weights - pre[:n_assets]).sum())
    assert result.status == "optimal"
    assert result.cash_weight >= floor + cost_rate * traded - 1e-9
    assert result.residuals.cash_floor <= 1e-6


def test_cash_floor_binds_at_the_probability_weighted_value(
    config: ExperimentConfig,
) -> None:
    # 23 assets at the 0.037 cap can hold 0.851 while the floor leaves only
    # 0.82, and every score is identical, so the unconstrained optimum is fully
    # invested and the floor is the only thing that stops it. The floor of the
    # asymmetric state mix is 0.2*0.0 + 0.3*0.10 + 0.5*0.30 = 0.18.
    probabilities = (0.2, 0.3, 0.5)
    n_assets = 23
    floor = cash_floor(config, probabilities)
    cap = stock_cap(config, probabilities)
    request = make_request(
        config,
        flat_returns(n_assets, 20, loss=0.0, gain=0.001),
        scores=np.full(n_assets, 1.0),
        pre_weights=all_cash_pre(n_assets),
        probabilities=probabilities,
        gamma=0.5,
        cost_rate=0.0,
        turnover_cap=1.0,
        scale=0.5,
    )

    result = optimize_hard(request)

    assert n_assets * cap > 1.0 - floor
    assert result.status == "optimal"
    assert result.cash_weight == pytest.approx(floor, abs=1e-6)
    assert float(result.target_weights.sum()) == pytest.approx(1.0 - floor, abs=1e-6)
    assert result.residuals.cash_floor <= 1e-6
    for single_state_floor in config.states.cash_floors:
        assert abs(result.cash_weight - float(single_state_floor)) > 1e-3


def test_cost_reserve_binds_and_charges_only_the_stock_slice(
    config: ExperimentConfig,
) -> None:
    # 20 assets at the 0.05 cap absorb the whole book, so the only way to pay a
    # 5% reserve on the purchases is to hold cash back. With the pre-trade book
    # in cash the stock cost is 1 - c, so the active reserve fixes
    # c = cost_rate * (1 - c).
    n_assets = 20
    cost_rate = 0.05
    request = make_request(
        config,
        flat_returns(n_assets, 20, loss=0.0, gain=0.001),
        scores=np.full(n_assets, 1.0),
        pre_weights=all_cash_pre(n_assets),
        gamma=0.5,
        cost_rate=cost_rate,
        turnover_cap=1.0,
        scale=0.5,
    )

    result = optimize_hard(request)

    weights, cash = result.target_weights, result.cash_weight
    trades = np.abs(np.append(weights, cash) - request.pre_weights)
    stock_cost = float(trades[:n_assets].sum())
    assert result.status == "optimal"
    assert cash == pytest.approx(cost_rate * stock_cost, abs=1e-6)
    assert cash > 0.0
    assert result.residuals.cash_floor <= 1e-6
    # Reserving against every trade slot (cash included) would demand far more
    # cash, and dropping the reserve would leave none: only the stock slice of
    # ``t`` reproduces the returned cash.
    assert cash < cost_rate * float(trades.sum()) - 1e-3


def test_forced_exit_asset_ends_at_weight_zero(config: ExperimentConfig) -> None:
    pre = np.array([0.10, 0.05, 0.85])
    request = make_request(
        config,
        flat_returns(2, 12),
        scores=np.array([1.0, 1.0]),
        pre_weights=pre,
        forced_exit=np.array([True, False]),
        gamma=0.5,
    )

    result = optimize_hard(request)

    assert result.status == "optimal"
    assert result.target_weights[0] == 0.0
    assert result.target_weights[1] > 0.0
    assert result.residuals.forced_exit == 0.0


def test_feasibility_gate_failure_is_reported_not_ignored(
    config: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A gate that cannot run proves nothing; the date must be reported as a
    # failure instead of silently falling through to the nonlinear solve.
    request = make_request(
        config,
        flat_returns(2, 8),
        scores=np.array([1.0, 0.5]),
        pre_weights=all_cash_pre(2),
        gamma=0.5,
    )

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("highs backend unavailable")

    monkeypatch.setattr(optimizer_module, "linprog", explode)

    result = optimize_hard(request)

    assert result.status == "failed"
    assert "highs backend unavailable" in result.message


def test_identical_inputs_produce_identical_weights(
    config: ExperimentConfig,
) -> None:
    rng = np.random.default_rng(20261106)
    returns = rng.normal(0.0, 0.02, (24, 5))
    pre = np.concatenate([rng.dirichlet(np.ones(5)) * 0.5, [0.5]])
    request = make_request(
        config,
        returns,
        scores=rng.uniform(0.0, 1.0, 5),
        pre_weights=pre,
        probabilities=(0.2, 0.5, 0.3),
        gamma=1.0,
        scale=0.004,
        turnover_cap=0.6,
    )

    first = optimize_hard(request)
    second = optimize_hard(request)

    assert first.status == "optimal"
    assert np.array_equal(first.target_weights, second.target_weights)
    assert first.cash_weight == second.cash_weight
    assert first.residuals == second.residuals


def _reference_solution(
    request: OptimizationRequest,
    start: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Solve the same convex problem independently with ``trust-constr``."""
    returns = request.scenarios.returns
    scenarios, n_assets = returns.shape
    alpha = request.config.cvar.alpha
    scale = 1.0 / ((1.0 - alpha) * scenarios)
    cash_floor_eff = cash_floor(request.config, tuple(request.probabilities))
    cap = stock_cap(request.config, tuple(request.probabilities))
    budget = budget_of(
        request.config, request.budget_scale.scale, tuple(request.probabilities)
    )
    pre = request.pre_weights
    gamma = request.gamma
    scores = request.scores

    size = 2 * n_assets + scenarios + 3
    cash_index = n_assets
    u_start = n_assets + 1
    eta_index = u_start + scenarios
    t_start = eta_index + 1

    def objective(x: np.ndarray) -> float:
        weights = x[:n_assets]
        return gamma * float(weights @ weights) - float(scores @ weights)

    def gradient(x: np.ndarray) -> np.ndarray:
        jacobian = np.zeros(size)
        jacobian[:n_assets] = 2.0 * gamma * x[:n_assets] - scores
        return jacobian

    upper = np.full(size, np.inf)
    upper[:n_assets] = cap
    upper[:n_assets][request.forced_exit] = 0.0
    incumbent = ~request.can_increase & ~request.forced_exit
    upper[:n_assets][incumbent] = np.minimum(
        upper[:n_assets][incumbent], pre[:n_assets][incumbent]
    )
    lower = np.zeros(size)
    lower[eta_index] = -np.inf

    rows: list[np.ndarray] = []
    bounds_list: list[float] = []

    row = np.zeros(size)
    row[cash_index] = -1.0
    row[t_start : t_start + n_assets] = request.cost_rate
    rows.append(row)
    bounds_list.append(-cash_floor_eff)

    row = np.zeros(size)
    row[u_start : u_start + scenarios] = scale
    row[eta_index] = 1.0
    rows.append(row)
    bounds_list.append(budget)

    for scenario in range(scenarios):
        row = np.zeros(size)
        row[:n_assets] = -returns[scenario, :]
        row[u_start + scenario] = -1.0
        row[eta_index] = -1.0
        rows.append(row)
        bounds_list.append(0.0)

    for index in range(n_assets + 1):
        slot = index if index < n_assets else cash_index
        trade = t_start + index
        row = np.zeros(size)
        row[slot] = 1.0
        row[trade] = -1.0
        rows.append(row)
        bounds_list.append(float(pre[index]))

        row = np.zeros(size)
        row[slot] = -1.0
        row[trade] = -1.0
        rows.append(row)
        bounds_list.append(-float(pre[index]))

    row = np.zeros(size)
    row[t_start:] = 0.5
    rows.append(row)
    bounds_list.append(request.turnover_cap)

    equality = np.zeros(size)
    equality[: n_assets + 1] = 1.0

    linear = LinearConstraint(
        np.vstack(rows), np.full(len(rows), -np.inf), np.asarray(bounds_list)
    )
    solver_result = minimize(
        objective,
        start,
        jac=gradient,
        method="trust-constr",
        bounds=Bounds(lower, upper),
        constraints=[linear, LinearConstraint(equality, 1.0, 1.0)],
        options={"maxiter": 3000, "gtol": 1e-10, "xtol": 1e-12},
    )
    return float(solver_result.fun), solver_result.x


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_objective_matches_an_independent_trust_constr_solve(
    config: ExperimentConfig, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    n_assets = int(rng.integers(4, 7))
    scenarios = int(rng.choice([8, 10, 12]))
    probabilities = tuple(rng.dirichlet(np.ones(3)))
    budget = 0.005
    scale = budget / float(np.asarray(probabilities) @ np.asarray(MULTIPLIERS))
    pre = np.concatenate([rng.dirichlet(np.ones(n_assets)) * 0.5, [0.5]])
    request = make_request(
        config,
        rng.normal(0.0, 0.03, (scenarios, n_assets)),
        scores=rng.uniform(0.0, 1.0, n_assets),
        pre_weights=pre,
        probabilities=probabilities,
        scale=scale,
        can_increase=rng.uniform(size=n_assets) > 0.4,
        forced_exit=rng.uniform(size=n_assets) > 0.85,
        gamma=float(rng.choice([0.5, 1.0, 2.0])),
        turnover_cap=0.6,
    )

    result = optimize_hard(request)

    weights = result.target_weights
    losses = -(request.scenarios.returns @ weights)
    eta = float(np.quantile(losses, request.config.cvar.alpha))
    start = np.concatenate(
        [
            weights,
            [result.cash_weight],
            np.maximum(losses - eta, 0.0),
            [eta],
            np.abs(np.append(weights, result.cash_weight) - pre),
        ]
    )
    reference, _ = _reference_solution(request, start)

    assert result.status == "optimal"
    assert reference == pytest.approx(result.objective_value, abs=1e-5)
