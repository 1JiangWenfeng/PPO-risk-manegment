"""Immutable cash and holdings ledger (design §13.2).

A :class:`PortfolioLedger` is the only record of what the backtest owns: a share
count and the last known close per asset, plus cash. Positions are continuous
share counts -- 100-share lots are deliberately not modelled (design §13.2) --
and are kept sorted by asset code so every derived table is deterministic.

The object is frozen. :meth:`PortfolioLedger.apply` returns a new book dated at
the execution day, so an earlier snapshot can be printed, compared or replayed
without a later execution changing it. The ledger holds no order state:
unfilled orders are audit records of one execution (see
:mod:`cvar_portfolio.backtest.execution`) and are never carried forward. The next
rebalance starts from these actual holdings.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # pragma: no cover - import cycle kept out of runtime
    from collections.abc import Mapping

    from .execution import ExecutionResult

__all__ = ["CASH", "PortfolioLedger", "Position", "clamp_cash"]

#: Reserved key of :meth:`PortfolioLedger.weights` for the cash balance.
CASH: Final = "CASH"

#: Tolerance of the cash non-negativity and ledger-consistency checks.
CASH_TOLERANCE: Final = 1e-9


def clamp_cash(cash: float) -> tuple[float, float]:
    """Clamp floating-point dust on ``cash`` and report how much was removed.

    Returns ``(cash, adjustment)``: a negative balance inside
    ``CASH_TOLERANCE`` becomes ``0.0`` and ``adjustment`` carries the removed
    amount, so the clamp is visible instead of silent. A larger shortfall is not
    forgiven here; callers raise on it before clamping.
    """
    value = float(cash)
    if value < 0.0:
        return 0.0, -value
    return value, 0.0


@dataclass(frozen=True, slots=True)
class Position:
    """One held asset.

    Attributes:
        ts_code: Asset code.
        shares: Held share count (continuous, never a lot count).
        last_price: Last known close. It is used to value the holding only when
            the execution-day VWAP is unusable.
        stale_days: Execution days since the last fresh close.
    """

    ts_code: str
    shares: float
    last_price: float
    stale_days: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.ts_code, str) or not self.ts_code:
            raise ValueError(
                f"ts_code must be a non-empty string, got {self.ts_code!r}"
            )
        shares = float(self.shares)
        if not math.isfinite(shares) or shares < 0.0:
            raise ValueError(
                f"{self.ts_code}: shares must be finite and >= 0, got {shares}"
            )
        price = float(self.last_price)
        if not math.isfinite(price) or price < 0.0:
            raise ValueError(
                f"{self.ts_code}: last_price must be finite and >= 0, got {price}"
            )
        stale = int(self.stale_days)
        if stale < 0:
            raise ValueError(
                f"{self.ts_code}: stale_days must be >= 0, got {stale}"
            )
        object.__setattr__(self, "shares", shares)
        object.__setattr__(self, "last_price", price)
        object.__setattr__(self, "stale_days", stale)


@dataclass(frozen=True, slots=True)
class PortfolioLedger:
    """Frozen cash and holdings book of one date.

    ``positions`` is normalised to a tuple sorted by ``ts_code``; a book that
    names the same asset twice is rejected instead of silently merged.
    """

    trade_date: dt.date
    cash: float
    positions: tuple[Position, ...]

    def __post_init__(self) -> None:
        if isinstance(self.trade_date, dt.datetime) or not isinstance(
            self.trade_date, dt.date
        ):
            raise TypeError(
                "trade_date must be a date, got "
                f"{type(self.trade_date).__name__}"
            )
        cash = float(self.cash)
        if not math.isfinite(cash):
            raise ValueError(f"cash must be finite, got {cash}")
        if cash < -CASH_TOLERANCE:
            raise ValueError(f"cash must be non-negative, got {cash}")
        positions = tuple(self.positions)
        for position in positions:
            if not isinstance(position, Position):
                raise TypeError(
                    "positions must be Position records, got "
                    f"{type(position).__name__}"
                )
        codes = [position.ts_code for position in positions]
        duplicates = sorted({code for code in codes if codes.count(code) > 1})
        if duplicates:
            raise ValueError(f"duplicate positions: {duplicates}")
        object.__setattr__(self, "cash", clamp_cash(cash)[0])
        object.__setattr__(
            self,
            "positions",
            tuple(sorted(positions, key=lambda position: position.ts_code)),
        )

    def position(self, ts_code: str) -> Position | None:
        """Return the holding of ``ts_code``, or ``None`` when it is not held."""
        for position in self.positions:
            if position.ts_code == ts_code:
                return position
        return None

    def shares(self, ts_code: str) -> float:
        """Return the held share count of ``ts_code`` (``0.0`` when absent)."""
        position = self.position(ts_code)
        return 0.0 if position is None else position.shares

    @staticmethod
    def _price(position: Position, prices: Mapping[str, float]) -> float:
        """Price of ``position`` from ``prices``, else its last known close."""
        price = prices.get(position.ts_code)
        if price is None:
            return position.last_price
        value = float(price)
        if not math.isfinite(value) or value <= 0.0:
            return position.last_price
        return value

    def nav(self, prices: Mapping[str, float]) -> float:
        """Return ``cash + sum(shares * price)`` at ``prices``.

        A missing, non-finite or non-positive price falls back to the
        position's last known close, so a suspended asset never values at zero
        here; the zero-write rule belongs to the daily valuation stage.
        """
        total = self.cash
        for position in self.positions:
            total += position.shares * self._price(position, prices)
        if not math.isfinite(total):
            raise ValueError(f"portfolio NAV is not finite: {total}")
        return total

    def weights(self, prices: Mapping[str, float]) -> dict[str, float]:
        """Return holding weights plus ``"CASH"``, summing to one."""
        total = self.nav(prices)
        if total <= 0.0:
            raise ValueError(
                f"portfolio NAV must be positive to report weights, got {total}"
            )
        weights = {
            position.ts_code: (
                position.shares * self._price(position, prices) / total
            )
            for position in self.positions
        }
        weights[CASH] = self.cash / total
        return weights

    def apply(self, result: ExecutionResult) -> PortfolioLedger:
        """Return the post-trade book of ``result`` as a new ledger.

        The original book is untouched. A result whose own ledger is dated
        differently from its ``exec_date``, whose cash disagrees with it, or
        that is dated before this book is rejected rather than reconciled.
        """
        if result.exec_date != result.ledger.trade_date:
            raise ValueError(
                "execution result ledger must be dated at exec_date; got "
                f"{result.ledger.trade_date} vs {result.exec_date}"
            )
        if abs(result.ledger.cash - result.cash_after) > CASH_TOLERANCE:
            raise ValueError(
                "execution result cash_after disagrees with its ledger: "
                f"{result.cash_after} vs {result.ledger.cash}"
            )
        if result.exec_date < self.trade_date:
            raise ValueError(
                "cannot apply an execution dated before the ledger; got "
                f"{result.exec_date} vs {self.trade_date}"
            )
        return PortfolioLedger(
            trade_date=result.exec_date,
            cash=result.cash_after,
            positions=result.ledger.positions,
        )
