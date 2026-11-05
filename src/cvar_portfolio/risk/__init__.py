"""Risk inputs for the Stage 4 CVaR-controlled portfolio (design §11).

Modules:

* :mod:`cvar_portfolio.risk.scenarios` -- the point-in-time historical return
  matrix that ends on the signal date (``pct_chg / 100``, never the label);
* :mod:`cvar_portfolio.risk.cvar` -- the single empirical CVaR tail
  definition shared by budget calibration and the constraint;
* :mod:`cvar_portfolio.risk.budgets` -- state multipliers, the training-only
  reference scale and the probability-weighted absolute budget.

Nothing here solves an optimisation problem and nothing here reads data after
the signal date; the optimizer added in the next task consumes these arrays.
"""

from __future__ import annotations

from .budgets import (
    BudgetGrid,
    BudgetScale,
    calibrate_budget_scale,
    state_weighted_budget,
)
from .cvar import empirical_cvar
from .scenarios import ScenarioMatrix, build_scenarios

__all__ = [
    "BudgetGrid",
    "BudgetScale",
    "ScenarioMatrix",
    "build_scenarios",
    "calibrate_budget_scale",
    "empirical_cvar",
    "state_weighted_budget",
]
