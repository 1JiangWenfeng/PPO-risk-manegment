"""Ordered constraint relaxation ladder (design §12.4).

When the full constraint set is infeasible the design fixes the widening order,
because every step weakens a different guarantee:

1. the state cash floor, long-only, hold-or-reduce and forced-exit rules stay;
2. the stock cap of **incumbents only** relaxes to their pre-trade weight, so
   an existing position can be kept instead of liquidated;
3. the turnover cap rises to the minimum the risk reduction actually needs,
   and the exceedance is recorded;
4. if neither helps, the actual pre-trade book is kept and the date is flagged
   ``no_trade`` -- no replacement portfolio is invented and no future
   information is used.

Every attempt is verified by the optimizer's independent residual check, so a
solver success flag never ends the ladder on its own.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .optimizer import (
    OptimizationRequest,
    OptimizationResult,
    RelaxationEvent,
    pre_trade_result,
    solve_attempt,
)

__all__ = ["solve_with_relaxation"]

#: Methods the ladder understands; they share every other input.
_METHODS = ("hard", "soft")

_CAP_EVENT = "relax_stock_cap_for_incumbents"
_TURNOVER_EVENT = "raise_turnover_cap_to_required_minimum"

#: Floating slack used to decide whether a value actually changed.
_NUMERIC_SLACK = 1e-12


def _base_caps(request: OptimizationRequest) -> np.ndarray:
    """Probability-weighted state stock cap for every asset."""
    stock_caps = np.asarray(request.config.states.stock_caps, dtype=float)
    state_cap = float(request.probabilities @ stock_caps)
    return np.full(len(request.assets), state_cap)


def _solve(
    request: OptimizationRequest,
    method: str,
    *,
    caps: np.ndarray,
    turnover_cap: float | None = None,
    enforce_turnover: bool = True,
) -> OptimizationResult:
    soft = method == "soft"
    return solve_attempt(
        request,
        soft=soft,
        rho=request.rho if soft else 0.0,
        cap_values=caps,
        turnover_cap=turnover_cap,
        enforce_turnover=enforce_turnover,
    )


def solve_with_relaxation(
    request: OptimizationRequest, method: str
) -> OptimizationResult:
    """Solve with the ordered relaxation ladder of design §12.4.

    Args:
        request: Validated optimisation request.
        method: ``"hard"`` or ``"soft"``. The soft arm takes its penalty from
            ``request.rho``.

    Returns:
        An :class:`OptimizationResult`. Its ``events`` list every relaxation in
        ladder order; an exhausted ladder returns ``status="no_trade"`` with
        ``target_weights`` equal to the pre-trade stock weights.

    Raises:
        ValueError: If ``method`` is not ``"hard"`` or ``"soft"``.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")

    caps = _base_caps(request)
    first = _solve(request, method, caps=caps)
    events: list[RelaxationEvent] = []
    iterations = first.iterations
    if first.status != "infeasible":
        return first

    n_assets = len(request.assets)
    pre = request.pre_weights[:n_assets]
    incumbent = ~request.can_increase & ~request.forced_exit
    relaxed = caps.copy()
    relaxed[incumbent] = np.maximum(caps[incumbent], pre[incumbent])
    changed = np.flatnonzero(relaxed > caps + _NUMERIC_SLACK)
    if changed.size:
        names = ", ".join(request.assets[index] for index in changed[:5])
        if changed.size > 5:
            names += ", ..."
        events.append(
            RelaxationEvent(
                order=len(events) + 1,
                kind=_CAP_EVENT,
                detail=(
                    f"{changed.size} incumbent(s) outside the Top-50 keep their "
                    f"pre-trade weight instead of the {caps[0]:.6g} cap: {names}"
                ),
                original=float(caps[0]),
                relaxed=float(relaxed[changed].max()),
            )
        )
        caps = relaxed
        second = _solve(request, method, caps=caps)
        iterations += second.iterations
        if second.status != "infeasible":
            return replace(second, events=tuple(events))

    probe = _solve(request, method, caps=caps, enforce_turnover=False)
    iterations += probe.iterations
    if probe.status in ("optimal", "optimal_inaccurate"):
        required = float(probe.turnover)
        raised = max(request.turnover_cap, required)
        if raised > request.turnover_cap + _NUMERIC_SLACK:
            events.append(
                RelaxationEvent(
                    order=len(events) + 1,
                    kind=_TURNOVER_EVENT,
                    detail=(
                        "the risk reduction needs turnover "
                        f"{required:.6g}, above the {request.turnover_cap:.6g} cap; "
                        f"the cap is raised to {raised:.6g} for this date"
                    ),
                    original=request.turnover_cap,
                    relaxed=raised,
                )
            )
            third = _solve(request, method, caps=caps, turnover_cap=raised)
            iterations += third.iterations
            if third.status != "infeasible":
                return replace(third, events=tuple(events))

    detail = first.message or "the constraint set stayed infeasible"
    reason = (
        "no feasible portfolio after the relaxation ladder "
        f"(stock cap and turnover steps failed): {detail}"
    )
    return pre_trade_result(
        request,
        soft=method == "soft",
        rho=request.rho,
        events=tuple(events),
        reason=reason,
        iterations=iterations,
    )
