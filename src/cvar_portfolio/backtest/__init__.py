"""Execution and ledger layer of the Stage 4 CVaR backtest (design §13).

Modules:

* :mod:`cvar_portfolio.backtest.ledger` -- the frozen cash/holdings book and
  :meth:`PortfolioLedger.apply`, which returns a new book dated at the
  execution day;
* :mod:`cvar_portfolio.backtest.execution` -- target weights, the execution
  snapshot, the sell-first VWAP executor with pro-rata buy scaling, and the
  trade/holdings tables.

Nothing here re-optimises a target, substitutes one asset for another or carries
an unfilled order forward: the next rebalance starts from the actual ledger.
"""

from __future__ import annotations

from .execution import (
    ExecutionResult,
    ExecutionSnapshot,
    TargetWeights,
    TradeFill,
    execute_targets,
    position_table,
    trade_table,
)
from .ledger import CASH, PortfolioLedger, Position

__all__ = [
    "CASH",
    "ExecutionResult",
    "ExecutionSnapshot",
    "PortfolioLedger",
    "Position",
    "TargetWeights",
    "TradeFill",
    "execute_targets",
    "position_table",
    "trade_table",
]
