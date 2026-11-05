"""Hard and soft CVaR portfolio optimisers (design §12).

The design problem is convex::

    minimise   gamma * ||w||_2^2 - scores @ w   (+ rho * xi for the soft arm)
    subject to w >= 0, c >= 0, sum(w) + c == 1
               c >= cash_floor_eff + cost_rate * sum(t_stock)
               w_i <= cap_eff
               w_i <= pre_i                      (incumbents only)
               w_i == 0                          (forced exits)
               eta + 1/((1-alpha)S) * sum(u) <= B (+ xi >= that excess)
               u_s >= -r_s @ w - eta             (Rockafellar-Uryasev)
               t_i >= |w_i - pre_i|, t_cash >= |c - pre_cash|
               0.5 * sum(t) <= turnover_cap

with the decision vector ``[w, c, u, eta, t]`` and one extra ``xi`` scalar for
the soft arm. ``w`` and ``t`` cover the stocks first and cash last.

Solver choice
-------------
``configs/main.yaml`` declares ``[slsqp, trust-constr]``. The design (§19)
allows an equivalent library when CLARABEL/OSQP cannot be installed, which is
the case on this machine; SLSQP solves the identical problem with linear
constraints and a convex quadratic objective. ``trust-constr`` is the single
fallback. Before each solve a zero-objective HiGHS linear program proves
feasibility: every constraint is linear, so the gate is exact and keeps SLSQP
from iterating on a problem that has no solution. Every solver status is treated
as advisory: the returned portfolio is re-measured against each constraint
independently, and ``optimal`` is never reported from a success flag alone.

Determinism
-----------
The initial point is deterministic (documented in :func:`_initial_point`), no
random number is drawn, and the reported ``modeled_cvar`` is the closed-form
Rockafellar-Uryasev minimum at the final weights rather than the solver's own
auxiliary variables, so identical inputs reproduce identical weights.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

from ..config import ExperimentConfig
from ..risk import (
    BudgetScale,
    ScenarioMatrix,
    empirical_cvar,
    state_weighted_budget,
)

__all__ = [
    "ConstraintResiduals",
    "OptimizationRequest",
    "OptimizationResult",
    "RelaxationEvent",
    "optimize_hard",
    "optimize_soft",
]

#: Tolerance of every inequality residual not named by the configuration.
DEFAULT_INEQUALITY_TOLERANCE: Final = 1e-6

#: A converged point violating a constraint by more than this is treated as
#: evidence that the problem is infeasible, not as solver noise.
GROSS_VIOLATION_TOLERANCE: Final = 1e-4

#: Largest per-weight correction applied to the solver output before the
#: executed book is formed; anything bigger is reported, never silently cleaned.
CLAMP_TOLERANCE: Final = 1e-9

_SOLVER_BACKENDS: Final[dict[str, str]] = {
    "slsqp": "SLSQP",
    "trust-constr": "trust-constr",
}

_SUCCESS_CODES: Final[dict[str, tuple[int, ...]]] = {
    "SLSQP": (0,),
    "trust-constr": (1, 2),
}


@dataclass(frozen=True, slots=True)
class OptimizationRequest:
    """One signal-date optimisation problem.

    Attributes:
        signal_date: Decision date; only scenarios ending on or before it may
            appear in ``scenarios`` (enforced by
            :class:`cvar_portfolio.risk.ScenarioMatrix`).
        assets: Asset codes in scenario column order.
        scores: Cross-sectional score percentiles in ``[0, 1]``.
        pre_weights: Pre-trade weights, stocks then cash, summing to one.
        can_increase: Per-asset flag; ``False`` for incumbents outside the
            current Top-50, which may only be held or reduced.
        forced_exit: Per-asset flag; ``True`` when scenario validity is below
            ``config.candidates.scenario_validity_min_ratio``.
        scenarios: Scenario matrix whose assets equal :attr:`assets`.
        probabilities: HMM state probabilities aligned with
            ``config.states.names``.
        budget_scale: Calibrated budget scale with the state multipliers.
        multipliers: Per-state multipliers used for this date's budget.
        gamma: Ridge penalty on squared stock weights.
        cost_rate: Per-side cost rate reserved from cash.
        turnover_cap: Maximum ``0.5 * sum(abs(weight change))`` including cash.
        config: Frozen experiment configuration.
        rho: Soft-CVaR penalty per unit of budget excess.
    """

    signal_date: dt.date
    assets: tuple[str, ...]
    scores: np.ndarray
    pre_weights: np.ndarray
    can_increase: np.ndarray
    forced_exit: np.ndarray
    scenarios: ScenarioMatrix
    probabilities: np.ndarray
    budget_scale: BudgetScale
    multipliers: tuple[float, float, float]
    gamma: float
    cost_rate: float
    turnover_cap: float
    config: ExperimentConfig
    rho: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.signal_date, dt.date):
            raise TypeError(
                f"signal_date must be a date, got {type(self.signal_date).__name__}"
            )
        assets = tuple(self.assets)
        if not assets:
            raise ValueError("at least one asset is required")
        if any(not isinstance(code, str) or not code for code in assets):
            raise ValueError(f"assets must be non-empty strings, got {assets}")
        if len(set(assets)) != len(assets):
            raise ValueError(f"duplicate assets in the request order: {assets}")
        if not isinstance(self.config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if tuple(self.scenarios.assets) != assets:
            raise ValueError(
                "scenario asset order must equal the request asset order; got "
                f"{list(self.scenarios.assets)} vs {list(assets)}"
            )

        count = len(assets)
        scores = np.asarray(self.scores, dtype=float)
        if scores.shape != (count,):
            raise ValueError(f"scores must have shape ({count},), got {scores.shape}")
        if not np.isfinite(scores).all():
            raise ValueError("scores must be finite")
        if (scores < -1e-9).any() or (scores > 1.0 + 1e-9).any():
            raise ValueError("scores must be percentiles in [0, 1]")

        pre = np.asarray(self.pre_weights, dtype=float)
        if pre.shape != (count + 1,):
            raise ValueError(
                f"pre_weights must have shape ({count + 1},), got {pre.shape}"
            )
        if not np.isfinite(pre).all():
            raise ValueError("pre_weights must be finite")
        if (pre < -1e-12).any():
            raise ValueError("pre_weights must be non-negative")
        tolerance = self.config.optimizer.weights_sum_tolerance
        if abs(float(pre.sum()) - 1.0) > tolerance:
            raise ValueError(
                f"pre_weights must sum to 1 within {tolerance}, got {pre.sum()}"
            )

        flags: dict[str, np.ndarray] = {}
        for name in ("can_increase", "forced_exit"):
            flag = np.asarray(getattr(self, name), dtype=bool)
            if flag.shape != (count,):
                raise ValueError(f"{name} must have shape ({count},), got {flag.shape}")
            flags[name] = flag

        probabilities = np.asarray(self.probabilities, dtype=float)
        states = len(self.config.states.names)
        if probabilities.shape != (states,):
            raise ValueError(
                f"probabilities must have shape ({states},), got {probabilities.shape}"
            )
        if tuple(self.budget_scale.states) != tuple(self.config.states.names):
            raise ValueError(
                "budget_scale states must match config.states.names, got "
                f"{list(self.budget_scale.states)}"
            )
        multipliers = tuple(float(value) for value in self.multipliers)
        if len(multipliers) != states:
            raise ValueError(
                f"multipliers must have {states} entries, got {len(multipliers)}"
            )
        # Validates non-negativity, the sum-to-one contract and finiteness.
        state_weighted_budget(probabilities, self.budget_scale.scale, multipliers)

        gamma = float(self.gamma)
        if not np.isfinite(gamma) or gamma < 0.0:
            raise ValueError(f"gamma must be a finite non-negative number, got {gamma}")
        cost_rate = float(self.cost_rate)
        if not np.isfinite(cost_rate) or cost_rate < 0.0:
            raise ValueError(
                f"cost_rate must be a finite non-negative number, got {cost_rate}"
            )
        turnover_cap = float(self.turnover_cap)
        if not 0.0 < turnover_cap <= 1.0:
            raise ValueError(f"turnover_cap must be in (0, 1], got {turnover_cap}")
        rho = float(self.rho)
        if not np.isfinite(rho) or rho < 0.0:
            raise ValueError(f"rho must be a finite non-negative number, got {rho}")

        object.__setattr__(self, "assets", assets)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "pre_weights", pre)
        object.__setattr__(self, "can_increase", flags["can_increase"])
        object.__setattr__(self, "forced_exit", flags["forced_exit"])
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "multipliers", multipliers)  # type: ignore[arg-type]
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "cost_rate", cost_rate)
        object.__setattr__(self, "turnover_cap", turnover_cap)
        object.__setattr__(self, "rho", rho)


@dataclass(frozen=True, slots=True)
class ConstraintResiduals:
    """Independently measured violation of each constraint (0.0 when satisfied).

    ``weight_sum`` is an absolute equality residual; every other field is the
    size of the violation in the natural unit of the constraint (weight units
    for the weight inequalities, loss units for ``cvar``, turnover units for
    ``turnover``).
    """

    weight_sum: float
    min_weight: float
    cash_floor: float
    stock_cap: float
    no_increase: float
    forced_exit: float
    cvar: float
    turnover: float


@dataclass(frozen=True, slots=True)
class RelaxationEvent:
    """One constraint widened by the feasibility ladder.

    Attributes:
        order: 1-based position in the ladder.
        kind: ``relax_stock_cap_for_incumbents`` or
            ``raise_turnover_cap_to_required_minimum``.
        detail: Human-readable explanation naming the affected assets.
        original: Constraint value before the relaxation.
        relaxed: Constraint value after the relaxation.
    """

    order: int
    kind: str
    detail: str
    original: float
    relaxed: float


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Audited outcome of one optimisation attempt.

    ``objective_value`` equals ``score_term + penalty_term``, with
    ``score_term = -scores @ w`` and
    ``penalty_term = gamma * ||w||^2 + rho * slack``. ``modeled_cvar`` is the
    Rockafellar-Uryasev value at the final weights (the minimum over ``eta``),
    while ``empirical_cvar`` applies the shared tail definition to the same
    scenario returns; both are recorded because ties at the quantile can make
    them differ slightly.

    ``clamp_adjustment`` is the largest per-weight correction applied to the
    solver output to form the executed book (negative dust clipped to zero and
    forced exits snapped to zero). Only numerical dust (``<= CLAMP_TOLERANCE``)
    is ever corrected; a larger value means the audited point needed a real
    correction and the attempt is reported ``optimal_inaccurate``.
    """

    status: str
    backend: str
    target_weights: np.ndarray
    cash_weight: float
    objective_value: float
    score_term: float
    penalty_term: float
    modeled_cvar: float
    empirical_cvar: float
    budget: float
    turnover: float
    residuals: ConstraintResiduals
    events: tuple[RelaxationEvent, ...]
    slack: float
    clamp_adjustment: float
    iterations: int
    message: str


@dataclass(frozen=True, slots=True)
class _Context:
    """Constants of one problem instance, shared by solve and verification."""

    n_assets: int
    scenarios: int
    alpha: float
    tail_scale: float
    cash_floor_eff: float
    caps: np.ndarray
    budget: float
    turnover_cap: float
    enforce_turnover: bool
    soft: bool
    rho: float


@dataclass(frozen=True, slots=True)
class _Solution:
    """Extracted decision plus every measured number of one solver attempt."""

    weights: np.ndarray
    cash: float
    turnover: float
    score_term: float
    penalty_term: float
    objective_value: float
    modeled_cvar: float
    empirical_cvar: float
    residuals: ConstraintResiduals
    slack: float
    slack_gap: float
    clamp_adjustment: float
    violation: float
    converged: bool
    status_code: int
    iterations: int
    message: str
    backend: str


@dataclass(frozen=True, slots=True)
class _Raw:
    """Raw solver output before any verification."""

    x: np.ndarray | None
    converged: bool
    status_code: int
    iterations: int
    message: str
    backend: str


@dataclass(frozen=True, slots=True)
class _Problem:
    """Linear structure, bounds, start and objective of one attempt."""

    x0: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    A_ub: np.ndarray
    b_ub: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    fun: Callable[[np.ndarray], float]
    jac: Callable[[np.ndarray], np.ndarray]


def _probability_weighted(
    values: Sequence[float], probabilities: np.ndarray
) -> float:
    return float(probabilities @ np.asarray(values, dtype=float))


def _ru_minimum(losses: np.ndarray, alpha: float) -> float:
    """Return ``min_eta eta + 1/((1-alpha)S) * sum max(L - eta, 0)``.

    The minimiser is the ``ceil((1-alpha)S)``-th largest loss (an order
    statistic, not the linearly interpolated quantile: with a fractional tail
    the interpolated quantile sits below the kink and overstates the minimum).
    This is exactly the Rockafellar-Uryasev value the hard constraint bounds,
    and it coincides with
    :func:`cvar_portfolio.risk.empirical_cvar` whenever ``(1-alpha)S`` is an
    integer and no losses are tied at the quantile.
    """
    ordered = np.sort(losses)
    tail_count = int(np.ceil((1.0 - alpha) * losses.size - 1e-9))
    tail_count = min(max(tail_count, 1), losses.size)
    eta = float(ordered[-tail_count])
    scale = 1.0 / ((1.0 - alpha) * losses.size)
    return eta + scale * float(np.maximum(losses - eta, 0.0).sum())


def _weight_upper(request: OptimizationRequest, cap_values: np.ndarray) -> np.ndarray:
    """Per-asset upper bound: state cap, incumbent hold cap and forced exit."""
    pre = request.pre_weights[: cap_values.size]
    incumbent = ~request.can_increase & ~request.forced_exit
    upper = np.where(request.forced_exit, 0.0, np.asarray(cap_values, dtype=float))
    upper = np.where(incumbent, np.minimum(upper, pre), upper)
    return np.maximum(upper, 0.0)


def _initial_point(
    request: OptimizationRequest,
    ctx: _Context,
    x0_size: int,
) -> np.ndarray:
    """Deterministic feasible-leaning start.

    Primary start: distribute ``1 - cash_floor_eff`` equally across the assets,
    clip to the per-asset upper bounds, put the remainder in cash, set
    ``eta = 0`` and ``u = max(0, L(w) - eta)``, then scale ``t`` down when the
    turnover cap would be exceeded. Candidates are tried in a fixed order and
    the first one that clears the cash floor (including the cost reserve) and
    the CVaR budget is returned:

    1. the equal-weight start above;
    2. the all-cash book ``w = 0``, ``c = 1``, which clears both whenever the
       reserve for unwinding the stock book fits inside cash;
    3. the pre-trade stock weights clipped to the bounds.

    If none clears both, the third is still returned: the audit then reports
    the violation instead of the solve starting from an invented book.
    """
    n_assets = ctx.n_assets
    pre = request.pre_weights
    upper = _weight_upper(request, ctx.caps)
    share = max(1.0 - ctx.cash_floor_eff, 0.0) / float(n_assets)
    primary = np.minimum(np.full(n_assets, share), upper)
    all_cash = np.zeros(n_assets)
    secondary = np.minimum(pre[:n_assets].copy(), upper)

    returns = request.scenarios.returns

    def build(weights: np.ndarray) -> tuple[np.ndarray, bool]:
        cash = 1.0 - float(weights.sum())
        trades = np.abs(np.append(weights, cash) - pre)
        stock_cost = float(trades[:n_assets].sum())
        cash_ok = cash >= (
            ctx.cash_floor_eff + request.cost_rate * stock_cost - 1e-12
        )
        losses = -(returns @ weights)
        cvar_ok = _ru_minimum(losses, ctx.alpha) <= ctx.budget + 1e-12
        scaled = trades.copy()
        half = 0.5 * float(scaled.sum())
        if half > ctx.turnover_cap:
            scaled *= ctx.turnover_cap / half
        u = np.maximum(losses, 0.0)
        xi = max(0.0, _ru_minimum(losses, ctx.alpha) - ctx.budget) if ctx.soft else 0.0
        vector = np.concatenate(
            [weights, [cash], u, [0.0], scaled, ([xi] if ctx.soft else [])]
        )
        if vector.size != x0_size:
            raise AssertionError("initial point has the wrong dimension")
        return vector, cash_ok and cvar_ok

    for weights in (primary, all_cash):
        vector, ok = build(weights)
        if ok:
            return vector
    return build(secondary)[0]


def _context(
    request: OptimizationRequest,
    *,
    soft: bool,
    rho: float,
    cap_values: np.ndarray | None = None,
    turnover_cap: float | None = None,
    enforce_turnover: bool = True,
) -> _Context:
    """Assemble the constants of one attempt, ladder overrides included."""
    scenarios, n_assets = request.scenarios.returns.shape
    alpha = request.config.cvar.alpha
    state_cap = _probability_weighted(
        request.config.states.stock_caps, request.probabilities
    )
    cash_floor_eff = _probability_weighted(
        request.config.states.cash_floors, request.probabilities
    )
    budget = state_weighted_budget(
        request.probabilities, request.budget_scale.scale, request.multipliers
    )
    caps = (
        np.full(n_assets, state_cap)
        if cap_values is None
        else np.asarray(cap_values, dtype=float)
    )
    limit = request.turnover_cap if turnover_cap is None else float(turnover_cap)
    return _Context(
        n_assets=n_assets,
        scenarios=scenarios,
        alpha=alpha,
        tail_scale=1.0 / ((1.0 - alpha) * scenarios),
        cash_floor_eff=cash_floor_eff,
        caps=caps,
        budget=budget,
        turnover_cap=limit,
        enforce_turnover=enforce_turnover,
        soft=soft,
        rho=rho,
    )


def _solver_order(config: ExperimentConfig) -> tuple[str, str]:
    names = tuple(config.optimizer.solver_order)
    if not names:
        raise ValueError("config.optimizer.solver_order must not be empty")
    primary = names[0]
    fallback = names[1] if len(names) > 1 else names[0]
    for name in (primary, fallback):
        if name not in _SOLVER_BACKENDS:
            raise ValueError(
                f"unsupported solver {name!r}; expected one of "
                f"{sorted(_SOLVER_BACKENDS)}"
            )
    return primary, fallback


def _build_problem(request: OptimizationRequest, ctx: _Context) -> _Problem:
    """Assemble every matrix, bound and objective of the convex problem."""
    returns = request.scenarios.returns
    n_assets = ctx.n_assets
    scenarios = ctx.scenarios
    size = 2 * n_assets + scenarios + 3 + (1 if ctx.soft else 0)
    cash_index = n_assets
    u_start = n_assets + 1
    eta_index = u_start + scenarios
    t_start = eta_index + 1
    xi_index = t_start + n_assets + 1

    rows: list[np.ndarray] = []
    bounds_list: list[float] = []

    def add_row(entries: dict[int, float], bound: float) -> None:
        row = np.zeros(size)
        for index, value in entries.items():
            row[index] = value
        rows.append(row)
        bounds_list.append(bound)

    cash_row = {cash_index: -1.0}
    for asset in range(n_assets):
        cash_row[t_start + asset] = request.cost_rate
    add_row(cash_row, -ctx.cash_floor_eff)

    cvar_row = {eta_index: 1.0}
    for scenario in range(scenarios):
        cvar_row[u_start + scenario] = ctx.tail_scale
    if ctx.soft:
        cvar_row[xi_index] = -1.0
    add_row(cvar_row, ctx.budget)

    for scenario in range(scenarios):
        linkage = {u_start + scenario: -1.0, eta_index: -1.0}
        for asset in range(n_assets):
            linkage[asset] = -float(returns[scenario, asset])
        add_row(linkage, 0.0)

    pre = request.pre_weights
    for slot in range(n_assets + 1):
        variable = slot if slot < n_assets else cash_index
        trade = t_start + slot
        add_row({variable: 1.0, trade: -1.0}, float(pre[slot]))
        add_row({variable: -1.0, trade: -1.0}, -float(pre[slot]))

    if ctx.enforce_turnover:
        turnover_row = {t_start + slot: 0.5 for slot in range(n_assets + 1)}
        add_row(turnover_row, ctx.turnover_cap)

    A_ub = np.vstack(rows)
    b_ub = np.asarray(bounds_list, dtype=float)

    A_eq = np.zeros((1, size))
    A_eq[0, : n_assets + 1] = 1.0
    b_eq = np.array([1.0])

    lower = np.zeros(size)
    upper = np.full(size, np.inf)
    lower[eta_index] = -np.inf
    upper[:n_assets] = _weight_upper(request, ctx.caps)

    scores = request.scores
    gamma = request.gamma
    rho = ctx.rho
    soft = ctx.soft

    def fun(x: np.ndarray) -> float:
        weights = x[:n_assets]
        value = gamma * float(weights @ weights) - float(scores @ weights)
        if soft:
            value += rho * x[xi_index]
        return value

    def jac(x: np.ndarray) -> np.ndarray:
        gradient = np.zeros(size)
        gradient[:n_assets] = 2.0 * gamma * x[:n_assets] - scores
        if soft:
            gradient[xi_index] = rho
        return gradient

    return _Problem(
        x0=_initial_point(request, ctx, size),
        lower=lower,
        upper=upper,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        fun=fun,
        jac=jac,
    )


def _linear_feasible(problem: _Problem) -> tuple[str, str]:
    """Run an exact linear feasibility check before the nonlinear solve.

    Every constraint is linear, including the Rockafellar-Uryasev rows, so a
    zero-objective HiGHS run proves infeasibility at LP cost. This keeps SLSQP
    from spending its whole iteration budget on a problem with no solution.

    Returns:
        ``("feasible", "")``, ``("infeasible", reason)`` or ``("failed",
        reason)``. The gate never claims feasibility it did not prove: an
        exception or an inconclusive LP status is reported as a failure, and
        the caller records it instead of falling through to the nonlinear solve.
    """
    try:
        result = linprog(
            np.zeros(problem.x0.size),
            A_ub=problem.A_ub,
            b_ub=problem.b_ub,
            A_eq=problem.A_eq,
            b_eq=problem.b_eq,
            bounds=list(zip(problem.lower, problem.upper, strict=True)),
            method="highs",
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return "failed", f"linear feasibility check raised {type(exc).__name__}: {exc}"
    status = int(getattr(result, "status", -1))
    if status == 2:
        return "infeasible", f"linear feasibility check: {result.message}"
    if status != 0:
        return "failed", (
            f"linear feasibility check inconclusive (status {status}): "
            f"{result.message}"
        )
    return "feasible", ""


def _raw_solve(problem: _Problem, method: str) -> _Raw:
    backend = _SOLVER_BACKENDS[method]
    a_ub, b_ub = problem.A_ub, problem.b_ub
    a_eq, b_eq = problem.A_eq, problem.b_eq
    try:
        if method == "slsqp":
            constraints = [
                {
                    "type": "ineq",
                    "fun": lambda x: b_ub - a_ub @ x,
                    "jac": lambda x: -a_ub,
                },
                {
                    "type": "eq",
                    "fun": lambda x: a_eq @ x - b_eq,
                    "jac": lambda x: a_eq,
                },
            ]
            solver_result = minimize(
                problem.fun,
                problem.x0.copy(),
                jac=problem.jac,
                method="SLSQP",
                bounds=list(zip(problem.lower, problem.upper, strict=True)),
                constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-10},
            )
        else:
            # scipy 1.15 emits a spurious UserWarning from ``np.nextafter``
            # inside trust-constr whenever a bound is infinite.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", category=UserWarning, module=r"scipy\.optimize"
                )
                solver_result = minimize(
                    problem.fun,
                    problem.x0.copy(),
                    jac=problem.jac,
                    method="trust-constr",
                    bounds=Bounds(problem.lower, problem.upper),
                    constraints=[
                        LinearConstraint(a_ub, -np.inf, b_ub),
                        LinearConstraint(a_eq, b_eq, b_eq),
                    ],
                    options={"maxiter": 3000, "gtol": 1e-9, "xtol": 1e-11},
                )
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return _Raw(
            x=None,
            converged=False,
            status_code=-1,
            iterations=0,
            message=f"{backend} raised {type(exc).__name__}: {exc}",
            backend=method,
        )
    codes = _SUCCESS_CODES[backend]
    converged = bool(getattr(solver_result, "status", -1) in codes) and bool(
        getattr(solver_result, "success", False)
    )
    return _Raw(
        x=np.asarray(solver_result.x, dtype=float),
        converged=converged,
        status_code=int(getattr(solver_result, "status", -1)),
        iterations=int(getattr(solver_result, "nit", 0)),
        message=str(getattr(solver_result, "message", "")),
        backend=method,
    )


def _gated_violations(
    request: OptimizationRequest,
    ctx: _Context,
    residuals: ConstraintResiduals,
    gap: float,
) -> list[float]:
    tolerance = DEFAULT_INEQUALITY_TOLERANCE
    optimizer = request.config.optimizer
    values = [
        residuals.weight_sum - optimizer.weights_sum_tolerance,
        residuals.min_weight - tolerance,
        residuals.cash_floor - tolerance,
        residuals.stock_cap - tolerance,
        residuals.no_increase - tolerance,
        residuals.forced_exit - tolerance,
        residuals.turnover - tolerance,
    ]
    if ctx.soft:
        values.append(gap - tolerance)
    else:
        values.append(residuals.cvar - optimizer.cvar_tolerance)
    return values


def _evaluate(
    request: OptimizationRequest,
    ctx: _Context,
    x: np.ndarray,
    *,
    backend: str,
    converged: bool,
    status_code: int,
    iterations: int,
    message: str,
    clean: bool = True,
) -> _Solution:
    """Recompute every constraint from the decision vector, never from flags.

    The weight residuals (``weight_sum``, ``min_weight``, ``forced_exit``,
    ``stock_cap``, ``no_increase``) are measured on the raw solver output, so
    cleaning the point can never satisfy them. Cleaning is limited to numerical
    dust: negative weights and forced exits are snapped only within
    ``CLAMP_TOLERANCE`` per weight, the size of the correction is reported as
    ``clamp_adjustment``, and the executed cash is re-derived from the executed
    stocks so the book stays self-financing. The remaining residuals
    (``cash_floor``, ``cvar``, ``turnover``) are measured on that executed book,
    which is what a backtest would trade. ``clean=False`` audits a book that is
    already a portfolio (the untouched pre-trade book), where snapping a forced
    exit would hide the position actually held.
    """
    n_assets = ctx.n_assets
    pre = request.pre_weights
    returns = request.scenarios.returns
    raw_weights = np.array(x[:n_assets], dtype=float)
    raw_cash = float(x[n_assets])
    if clean:
        weights = np.maximum(raw_weights, 0.0)
        # Forced exits are mathematically fixed at zero; snap solver dust so the
        # executed book cannot hold a token position in an invalid asset.
        weights[request.forced_exit] = 0.0
        clamp_adjustment = float(np.abs(weights - raw_weights).max())
    else:
        weights = raw_weights.copy()
        clamp_adjustment = 0.0
    cash = 1.0 - float(weights.sum())
    losses = -(returns @ weights)
    modeled = _ru_minimum(losses, ctx.alpha)
    empirical = empirical_cvar(returns @ weights, ctx.alpha)

    trades = np.abs(np.append(weights, cash) - pre)
    realized_turnover = 0.5 * float(trades.sum())
    stock_cost = float(trades[:n_assets].sum())
    required_cash = ctx.cash_floor_eff + request.cost_rate * stock_cost

    incumbent = ~request.can_increase & ~request.forced_exit
    no_increase = (
        float((raw_weights[incumbent] - pre[:n_assets][incumbent]).max())
        if incumbent.any()
        else 0.0
    )
    forced = float(np.abs(raw_weights[request.forced_exit]).max()) if (
        request.forced_exit.any()
    ) else 0.0

    residuals = ConstraintResiduals(
        weight_sum=abs(float(raw_weights.sum()) + raw_cash - 1.0),
        min_weight=max(0.0, -float(raw_weights.min()), -raw_cash, -cash),
        cash_floor=max(0.0, required_cash - cash),
        stock_cap=max(0.0, float((raw_weights - ctx.caps).max())),
        no_increase=max(0.0, no_increase),
        forced_exit=max(0.0, forced),
        cvar=max(0.0, modeled - ctx.budget),
        turnover=max(0.0, realized_turnover - ctx.turnover_cap)
        if ctx.enforce_turnover
        else 0.0,
    )

    raw_slack = float(max(0.0, x[-1])) if ctx.soft else 0.0
    slack = max(0.0, modeled - ctx.budget) if ctx.soft else 0.0
    slack_gap = max(0.0, slack - raw_slack) if ctx.soft else 0.0
    violations = _gated_violations(request, ctx, residuals, slack_gap)

    score_term = -float(request.scores @ weights)
    penalty_term = request.gamma * float(weights @ weights) + ctx.rho * slack
    return _Solution(
        weights=weights,
        cash=cash,
        turnover=realized_turnover,
        score_term=score_term,
        penalty_term=penalty_term,
        objective_value=score_term + penalty_term,
        modeled_cvar=modeled,
        empirical_cvar=empirical,
        residuals=residuals,
        slack=slack,
        slack_gap=slack_gap,
        clamp_adjustment=clamp_adjustment,
        violation=sum(max(0.0, value) for value in violations),
        converged=converged,
        status_code=status_code,
        iterations=iterations,
        message=message,
        backend=backend,
    )


def _to_result(
    request: OptimizationRequest,
    ctx: _Context,
    solution: _Solution,
    status: str,
    events: tuple[RelaxationEvent, ...] = (),
) -> OptimizationResult:
    return OptimizationResult(
        status=status,
        backend=solution.backend,
        target_weights=solution.weights,
        cash_weight=solution.cash,
        objective_value=solution.objective_value,
        score_term=solution.score_term,
        penalty_term=solution.penalty_term,
        modeled_cvar=solution.modeled_cvar,
        empirical_cvar=solution.empirical_cvar,
        budget=ctx.budget,
        turnover=solution.turnover,
        residuals=solution.residuals,
        events=events,
        slack=solution.slack,
        clamp_adjustment=solution.clamp_adjustment,
        iterations=solution.iterations,
        message=solution.message,
    )


def _run(
    request: OptimizationRequest,
    ctx: _Context,
    problem: _Problem,
    method: str,
) -> tuple[_Solution | None, _Raw]:
    """Solve once and audit the returned point; ``None`` means a solver error."""
    raw = _raw_solve(problem, method)
    if raw.x is None:
        return None, raw
    solution = _evaluate(
        request,
        ctx,
        raw.x,
        backend=raw.backend,
        converged=raw.converged,
        status_code=raw.status_code,
        iterations=raw.iterations,
        message=raw.message,
    )
    return solution, raw


def _acceptable(solution: _Solution) -> bool:
    """True when the audited point needs neither relaxing nor cleaning."""
    if solution.violation > 0.0:
        return False
    return solution.clamp_adjustment <= CLAMP_TOLERANCE


def _attempt(
    request: OptimizationRequest,
    *,
    soft: bool,
    rho: float,
    cap_values: np.ndarray | None,
    turnover_cap: float | None,
    enforce_turnover: bool,
) -> OptimizationResult:
    ctx = _context(
        request,
        soft=soft,
        rho=rho,
        cap_values=cap_values,
        turnover_cap=turnover_cap,
        enforce_turnover=enforce_turnover,
    )
    problem = _build_problem(request, ctx)
    primary_method, fallback_method = _solver_order(request.config)
    gate, gate_message = _linear_feasible(problem)
    if gate != "feasible":
        point = _evaluate(
            request,
            ctx,
            problem.x0,
            backend=primary_method,
            converged=False,
            status_code=-1,
            iterations=0,
            message=gate_message,
        )
        status = "infeasible" if gate == "infeasible" else "failed"
        return _to_result(request, ctx, point, status)

    solution, raw = _run(request, ctx, problem, primary_method)
    if solution is None:
        start = _evaluate(
            request,
            ctx,
            problem.x0,
            backend=raw.backend,
            converged=False,
            status_code=raw.status_code,
            iterations=raw.iterations,
            message=raw.message,
        )
        return _to_result(request, ctx, start, "failed")
    # The residuals decide feasibility; the solver success flag is advisory.
    if _acceptable(solution):
        return _to_result(request, ctx, solution, "optimal")

    # Outside the configured tolerances: one fallback solve from the same start.
    best = solution
    if fallback_method != primary_method:
        fallback, _ = _run(request, ctx, problem, fallback_method)
        if fallback is not None and fallback.violation < best.violation:
            best = fallback
    if _acceptable(best):
        return _to_result(request, ctx, best, "optimal")
    if (
        best.violation >= GROSS_VIOLATION_TOLERANCE
        or best.clamp_adjustment >= GROSS_VIOLATION_TOLERANCE
    ):
        return _to_result(request, ctx, best, "infeasible")
    return _to_result(request, ctx, best, "optimal_inaccurate")


def optimize_hard(request: OptimizationRequest) -> OptimizationResult:
    """Solve the hard-constrained CVaR problem for one signal date.

    Args:
        request: Validated optimisation request.

    Returns:
        An :class:`OptimizationResult` whose constraints were re-measured
        independently of the solver status. ``status`` is ``optimal`` only when
        every residual is within the configured tolerance, ``infeasible`` when
        the linear feasibility check or the audited point shows no feasible
        book, and ``optimal_inaccurate`` when the best point misses a tolerance
        but stays inside the gross-violation bound.
    """
    return _attempt(
        request,
        soft=False,
        rho=0.0,
        cap_values=None,
        turnover_cap=None,
        enforce_turnover=True,
    )


def optimize_soft(request: OptimizationRequest, rho: float) -> OptimizationResult:
    """Solve the soft-penalty CVaR problem for one signal date (design §12.3).

    Args:
        request: Validated optimisation request.
        rho: Penalty per unit of CVaR budget excess; must be non-negative.

    Returns:
        An :class:`OptimizationResult` whose ``slack`` is
        ``max(0, CVaR - B)`` and whose ``penalty_term`` contains
        ``rho * slack``. The CVaR excess is audited in ``residuals.cvar`` but
        is not a feasibility condition for this arm.
    """
    rho = float(rho)
    if not np.isfinite(rho) or rho < 0.0:
        raise ValueError(f"rho must be a finite non-negative number, got {rho}")
    return _attempt(
        request,
        soft=True,
        rho=rho,
        cap_values=None,
        turnover_cap=None,
        enforce_turnover=True,
    )


def solve_attempt(
    request: OptimizationRequest,
    *,
    soft: bool,
    rho: float = 0.0,
    cap_values: np.ndarray | None = None,
    turnover_cap: float | None = None,
    enforce_turnover: bool = True,
) -> OptimizationResult:
    """Solve one problem with optional constraint overrides (ladder step).

    This is the internal entry point used by
    :func:`cvar_portfolio.portfolio.relaxation.solve_with_relaxation`; it is not
    part of the public API. ``cap_values`` and ``turnover_cap`` replace the
    configured state cap and turnover cap for this attempt only.
    """
    if not np.isfinite(rho) or rho < 0.0:
        raise ValueError(f"rho must be a finite non-negative number, got {rho}")
    return _attempt(
        request,
        soft=soft,
        rho=rho,
        cap_values=cap_values,
        turnover_cap=turnover_cap,
        enforce_turnover=enforce_turnover,
    )


def pre_trade_result(
    request: OptimizationRequest,
    *,
    soft: bool,
    rho: float = 0.0,
    events: tuple[RelaxationEvent, ...] = (),
    reason: str = "",
    iterations: int = 0,
) -> OptimizationResult:
    """Report the untouched pre-trade book with status ``no_trade``.

    Used only when the relaxation ladder exhausts every step. The book is the
    actual pre-trade portfolio, never a substitute selected with later data.
    The book is audited by the same :func:`_evaluate` as a solved one, so the
    residuals still measure how far it is from the requested constraints and the
    soft arm charges ``rho`` for the CVaR excess it actually carries.
    """
    ctx = _context(request, soft=soft, rho=rho)
    pre = request.pre_weights
    weights = pre[: ctx.n_assets].copy()
    cash = float(pre[ctx.n_assets])
    losses = -(request.scenarios.returns @ weights)
    slack = max(0.0, _ru_minimum(losses, ctx.alpha) - ctx.budget) if soft else 0.0
    # An untouched book carries no auxiliary slack variable: the realized excess
    # is exactly what the penalty charges, so the auxiliary gap is zero.
    vector = np.concatenate(
        [
            weights,
            [cash],
            np.maximum(losses, 0.0),
            [0.0],
            np.zeros(ctx.n_assets + 1),
            ([slack] if soft else []),
        ]
    )
    solution = _evaluate(
        request,
        ctx,
        vector,
        backend=_solver_order(request.config)[0],
        converged=False,
        status_code=-1,
        iterations=iterations,
        message=reason,
        clean=False,
    )
    return _to_result(request, ctx, solution, "no_trade", events)
