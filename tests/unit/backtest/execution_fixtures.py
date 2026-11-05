"""Hand-computable fixtures for the Stage 4 execution and ledger tests.

Every book is a pencil-and-paper triple (cash, shares per asset, one price per
asset), so each expected amount in a test can be recomputed by hand. The signal
and execution dates are fixed, which keeps the table builders deterministic.

The snapshot defaults mirror the market-data contract: a positive VWAP implies a
positive volume and amount, and a close equal to the VWAP. Pass explicit
``volume``/``amt``/``close`` overrides to model a suspended or illiquid asset.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping

import numpy as np

from cvar_portfolio.backtest import (
    ExecutionSnapshot,
    PortfolioLedger,
    Position,
    TargetWeights,
)

#: Signal date of every fixture.
SIGNAL = dt.date(2024, 3, 4)

#: Execution day of every fixture (the next trading day).
EXEC = dt.date(2024, 3, 5)

#: Traded volume of a fixture asset with a positive VWAP.
DEFAULT_VOLUME = 1_000_000.0

#: Traded amount (CNY) of a fixture asset with a positive VWAP.
DEFAULT_AMT = 20_000_000.0


def ledger(
    cash: float,
    holdings: Mapping[str, tuple[float, float]],
    *,
    trade_date: dt.date = SIGNAL,
) -> PortfolioLedger:
    """Build a pre-trade ledger; ``holdings`` maps code -> (shares, last close)."""
    positions = tuple(
        Position(ts_code=code, shares=shares, last_price=price)
        for code, (shares, price) in holdings.items()
    )
    return PortfolioLedger(trade_date=trade_date, cash=cash, positions=positions)


def targets(
    weights: Mapping[str, float],
    cash_weight: float,
    *,
    signal_date: dt.date = SIGNAL,
    exec_date: dt.date = EXEC,
) -> TargetWeights:
    """Build target weights aligned with the mapping order."""
    assets = tuple(weights)
    return TargetWeights(
        signal_date=signal_date,
        exec_date=exec_date,
        assets=assets,
        weights=np.array([weights[code] for code in assets], dtype=float),
        cash_weight=cash_weight,
    )


def snapshot(
    vwap: Mapping[str, float],
    *,
    volume: Mapping[str, float] | None = None,
    amt: Mapping[str, float] | None = None,
    close: Mapping[str, float] | None = None,
    trade_date: dt.date = EXEC,
) -> ExecutionSnapshot:
    """Build an execution snapshot; missing fields follow the VWAP."""
    volume = dict(volume or {})
    amt = dict(amt or {})
    close = dict(close or {})
    codes = sorted(set(vwap) | set(volume) | set(amt) | set(close))
    volumes = {
        code: volume.get(code, DEFAULT_VOLUME if vwap.get(code, 0.0) > 0 else 0.0)
        for code in codes
    }
    amounts = {
        code: amt.get(code, DEFAULT_AMT if vwap.get(code, 0.0) > 0 else 0.0)
        for code in codes
    }
    closes = {
        code: close.get(code, max(float(vwap.get(code, 0.0)), 0.0))
        for code in codes
    }
    return ExecutionSnapshot(
        trade_date=trade_date,
        vwap=dict(vwap),
        volume=volumes,
        amt=amounts,
        close=closes,
    )
