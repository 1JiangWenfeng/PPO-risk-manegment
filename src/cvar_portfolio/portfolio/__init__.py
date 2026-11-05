"""Portfolio construction for the Stage 4 CVaR-controlled backtest.

* :mod:`cvar_portfolio.portfolio.optimizer` -- the hard and soft CVaR
  optimisers, the Rockafellar-Uryasev linearisation and the post-solve
  residual audit;
* :mod:`cvar_portfolio.portfolio.relaxation` -- the ordered feasibility ladder
  that widens constraints one at a time and never invents a portfolio.

The decision vector, objective and constraints follow design §12 exactly. The
declared solver order in ``configs/main.yaml`` is ``slsqp`` then
``trust-constr``: the design permits an equivalent library when the environment
cannot provide CLARABEL/OSQP, and the mathematics and time boundaries are
unchanged.
"""

from __future__ import annotations

from .optimizer import (
    ConstraintResiduals,
    OptimizationRequest,
    OptimizationResult,
    RelaxationEvent,
    optimize_hard,
    optimize_soft,
)
from .relaxation import solve_with_relaxation

__all__ = [
    "ConstraintResiduals",
    "OptimizationRequest",
    "OptimizationResult",
    "RelaxationEvent",
    "optimize_hard",
    "optimize_soft",
    "solve_with_relaxation",
]
