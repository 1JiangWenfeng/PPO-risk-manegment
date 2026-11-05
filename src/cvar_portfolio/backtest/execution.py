"""VWAP execution of target weights (design §13.1).

The executor turns one signal date's target weights into simulated next-day
trades against a per-asset VWAP snapshot and returns the post-trade ledger. It
never re-optimises and never substitutes one asset for another: an order that
cannot be executed at the snapshot VWAP stays unfilled and is reported.

Order of operations
-------------------
1. Mark the pre-trade book at the execution-day VWAP (the last known close when
   the VWAP is unusable, which is reported in ``ExecutionResult.stale_marks``)
   and size every desired holding as ``weight * nav_exec / vwap``.
2. Execute every sell first, at its VWAP, so the released cash is available.
3. Execute the buys; when the total requirement
   ``sum(notional * (1 + cost_rate))`` exceeds the cash after the sells, every
   valid buy is scaled by the same factor. Cash never goes negative: only
   floating-point dust below ``CASH_TOLERANCE`` is clamped to zero, and a larger
   shortfall raises instead of being forgiven.

Audit, not intent: unfilled orders are recorded in ``fills`` (and summarised by
``unfilled``) and are never carried to a later date. Next rebalance starts from
the actual ledger returned here.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from ..contracts import (
    COL_ACTUAL_WEIGHT,
    COL_AMT,
    COL_CLOSE,
    COL_COST,
    COL_EXEC_DATE,
    COL_FILL_STATUS,
    COL_FILLED_NOTIONAL,
    COL_FILLED_WEIGHT,
    COL_IS_STALE,
    COL_SHARES,
    COL_SIDE,
    COL_SIGNAL_DATE,
    COL_TARGET_WEIGHT,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_UNFILLED_NOTIONAL,
    COL_VOLUME,
    COL_VWAP,
    ACTUAL_WEIGHT_COLUMNS,
    LEDGER_TRADE_COLUMNS,
)
from .ledger import (
    CASH,
    CASH_TOLERANCE,
    PortfolioLedger,
    Position,
    clamp_cash,
)

__all__ = [
    "ExecutionResult",
    "ExecutionSnapshot",
    "TargetWeights",
    "TradeFill",
    "execute_targets",
    "position_table",
    "trade_table",
]

#: Tolerance of the target-weights sum-to-one contract.
WEIGHT_SUM_TOLERANCE: Final = 1e-8

#: Orders whose absolute notional is below this (CNY) are not placed at all.
ORDER_NOTIONAL_TOLERANCE: Final = 1e-9

#: Share-count tolerance used to classify an untradable holding as unmoved.
SHARE_TOLERANCE: Final = 1e-12

_BUY: Final = "buy"
_SELL: Final = "sell"
_FILLED: Final = "filled"
_SCALED: Final = "scaled"
_UNTRADABLE: Final = "untradable"
_UNPRICEABLE: Final = "unpriceable"
_BLOCKED_EXIT: Final = "partial_exit_blocked"
_FILL_STATUSES: Final = (
    _FILLED,
    _SCALED,
    _UNTRADABLE,
    _UNPRICEABLE,
    _BLOCKED_EXIT,
)


@dataclass(frozen=True, slots=True, eq=False)
class TargetWeights:
    """Target weights for one signal date and their execution day.

    Attributes:
        signal_date: Decision date; never after ``exec_date``.
        exec_date: Execution day; must equal the snapshot's trade date.
        assets: Asset codes, unique, aligned with ``weights``.
        weights: Target portfolio weights of ``assets``.
        cash_weight: Target cash weight; ``sum(weights) + cash_weight == 1``.

    The record is compared and hashed by value. The array is normalised to a
    float tuple key, so two independently built equal targets compare equal and
    hash equal instead of tripping on the ndarray's ambiguous truth value.
    """

    signal_date: dt.date
    exec_date: dt.date
    assets: tuple[str, ...]
    weights: np.ndarray
    cash_weight: float

    def __post_init__(self) -> None:
        for name in ("signal_date", "exec_date"):
            value = getattr(self, name)
            if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
                raise TypeError(
                    f"{name} must be a date, got {type(value).__name__}"
                )
        if self.signal_date > self.exec_date:
            raise ValueError(
                "signal_date must not be after exec_date; got "
                f"{self.signal_date} vs {self.exec_date}"
            )
        assets = tuple(self.assets)
        if any(not isinstance(code, str) or not code for code in assets):
            raise ValueError(f"assets must be non-empty strings, got {assets}")
        if len(set(assets)) != len(assets):
            raise ValueError(f"duplicate target assets: {assets}")
        weights = np.asarray(self.weights, dtype=float)
        if weights.shape != (len(assets),):
            raise ValueError(
                f"weights must have shape ({len(assets)},), got {weights.shape}"
            )
        if not np.isfinite(weights).all():
            raise ValueError("target weights must be finite")
        if (weights < -1e-12).any():
            raise ValueError("target weights must be non-negative")
        cash = float(self.cash_weight)
        if not np.isfinite(cash) or cash < -1e-12:
            raise ValueError(
                f"cash_weight must be finite and non-negative, got {self.cash_weight}"
            )
        residual = abs(float(weights.sum()) + cash - 1.0)
        if residual > WEIGHT_SUM_TOLERANCE:
            raise ValueError(
                "target weights plus cash must sum to 1 within "
                f"{WEIGHT_SUM_TOLERANCE}, got {residual}"
            )
        object.__setattr__(self, "assets", assets)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "cash_weight", cash)

    def _key(self) -> tuple[object, ...]:
        """Hashable value key: dates, assets tuple, weight tuple, cash."""
        return (
            self.signal_date,
            self.exec_date,
            tuple(self.assets),
            tuple(float(weight) for weight in self.weights),
            float(self.cash_weight),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TargetWeights):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())


@dataclass(frozen=True, slots=True)
class ExecutionSnapshot:
    """Execution-day market data, one value per asset code.

    ``volume`` and ``amt`` are the day's traded volume and amount; together with
    a positive ``vwap`` they define tradability (design §13.1).
    """

    trade_date: dt.date
    vwap: Mapping[str, float]
    volume: Mapping[str, float]
    amt: Mapping[str, float]
    close: Mapping[str, float]

    def __post_init__(self) -> None:
        if isinstance(self.trade_date, dt.datetime) or not isinstance(
            self.trade_date, dt.date
        ):
            raise TypeError(
                "trade_date must be a date, got "
                f"{type(self.trade_date).__name__}"
            )
        for name in ("vwap", "volume", "amt", "close"):
            copied: dict[str, float] = {}
            for code, value in getattr(self, name).items():
                if not isinstance(code, str) or not code:
                    raise ValueError(
                        f"{name} keys must be non-empty strings, got {code!r}"
                    )
                number = float(value)
                if not np.isfinite(number):
                    raise ValueError(f"{name}[{code}] must be finite, got {value}")
                copied[code] = number
            object.__setattr__(self, name, copied)


@dataclass(frozen=True, slots=True)
class TradeFill:
    """One order of one execution, filled or not.

    ``desired_shares`` is the share level the target asks for (not the traded
    quantity) and ``filled_shares`` is the quantity actually traded, so
    ``unfilled_notional`` measures the unmet target at ``vwap``. For an
    untradable order ``vwap`` holds the reference price used to size the audit
    record: the execution-day close, the last known close, or ``0.0`` when no
    price exists at all. An ``unpriceable`` buy is the case with no price at all:
    the holding is retained and ``desired_shares`` equals the current shares
    because nothing can be sized.

    ``target_weight``, ``volume`` and ``amt`` are carried so
    :func:`trade_table` can emit the audited trade contract from the result
    alone.
    """

    ts_code: str
    side: str
    desired_shares: float
    filled_shares: float
    vwap: float
    filled_notional: float
    unfilled_notional: float
    cost: float
    fill_status: str
    target_weight: float = 0.0
    volume: float = 0.0
    amt: float = 0.0

    def __post_init__(self) -> None:
        if self.side not in (_BUY, _SELL):
            raise ValueError(f"side must be buy or sell, got {self.side!r}")
        if self.fill_status not in _FILL_STATUSES:
            raise ValueError(
                f"unknown fill status {self.fill_status!r}; expected one of "
                f"{_FILL_STATUSES}"
            )
        for name in (
            "desired_shares",
            "filled_shares",
            "vwap",
            "filled_notional",
            "unfilled_notional",
            "cost",
        ):
            if not np.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.filled_shares < 0.0 or self.filled_notional < 0.0:
            raise ValueError("filled shares and notional must be non-negative")
        if self.unfilled_notional < 0.0 or self.cost < 0.0:
            raise ValueError("unfilled notional and cost must be non-negative")


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Audited outcome of one execution.

    ``target_actual_deviation`` is ``0.5 * L1`` between the target weights and
    the achieved weights, both measured against ``nav_exec`` so the number
    reports execution shortfall rather than the cost-driven change of NAV.
    ``stale_marks`` names the held assets marked at their last known close
    because the snapshot had no usable VWAP for them.

    ``fill_rate`` is the achieved notional of the target assets over their
    requested notional ``target_weight * nav_exec``, so a blocked target lowers
    it and raises ``unfilled_notional`` instead of disappearing from the ratio.
    ``cash_clamp_adjustment`` records the floating-point dust removed from a
    negative post-trade cash balance (``0.0`` when nothing was clamped).
    """

    exec_date: dt.date
    nav_exec: float
    cash_before: float
    cash_after: float
    fills: tuple[TradeFill, ...]
    total_cost: float
    buy_notional: float
    sell_notional: float
    unfilled_notional: float
    fill_rate: float
    target_actual_deviation: float
    ledger: PortfolioLedger
    stale_marks: tuple[str, ...] = ()
    cash_clamp_adjustment: float = 0.0

    @property
    def unfilled(self) -> tuple[TradeFill, ...]:
        """Orders that did not fill completely, for audit only."""
        return tuple(fill for fill in self.fills if fill.fill_status != _FILLED)


@dataclass(frozen=True, slots=True)
class _Order:
    """Internal order record of one code, before any cash is charged."""

    ts_code: str
    side: str
    desired_shares: float
    current_shares: float
    price: float
    target_weight: float
    volume: float
    amt: float
    fill_status: str
    blocked: bool


def _positive(values: Mapping[str, float], code: str) -> float | None:
    """Return ``values[code]`` when it is finite and positive, else ``None``."""
    value = values.get(code)
    if value is None:
        return None
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        return None
    return number


def _tradable_vwap(market: ExecutionSnapshot, code: str) -> float | None:
    """Return the VWAP when the asset is tradable today (design §13.1)."""
    vwap = _positive(market.vwap, code)
    if vwap is None:
        return None
    if _positive(market.volume, code) is None:
        return None
    if _positive(market.amt, code) is None:
        return None
    return vwap


def _mark_price(position: Position, market: ExecutionSnapshot) -> float:
    """Execution-day mark of a holding: its VWAP, else its last known close."""
    vwap = _positive(market.vwap, position.ts_code)
    return position.last_price if vwap is None else vwap


def _reference_price(
    code: str, position: Position | None, market: ExecutionSnapshot
) -> float | None:
    """Audit price of an untradable order: close, else last known close."""
    close = _positive(market.close, code)
    if close is not None:
        return close
    if position is not None and position.last_price > 0.0:
        return position.last_price
    return None


def _snapshot_values(
    market: ExecutionSnapshot, code: str
) -> tuple[float, float]:
    return (
        float(market.volume.get(code, 0.0)),
        float(market.amt.get(code, 0.0)),
    )


def _live_order(
    code: str,
    weight: float,
    held: float,
    vwap: float,
    nav_exec: float,
    market: ExecutionSnapshot,
) -> _Order | None:
    """Size and classify a tradable order; ``None`` when nothing is wanted."""
    desired = weight * nav_exec / vwap
    if abs(desired - held) * vwap <= ORDER_NOTIONAL_TOLERANCE:
        return None
    volume, amt = _snapshot_values(market, code)
    return _Order(
        ts_code=code,
        side=_SELL if desired < held else _BUY,
        desired_shares=desired,
        current_shares=held,
        price=vwap,
        target_weight=weight,
        volume=volume,
        amt=amt,
        fill_status=_FILLED,
        blocked=False,
    )


def _blocked_order(
    code: str,
    weight: float,
    held: float,
    position: Position | None,
    market: ExecutionSnapshot,
    nav_exec: float,
) -> _Order | None:
    """Record an order that cannot trade; ``None`` when nothing is wanted."""
    if held <= 0.0 and weight <= 0.0:
        return None
    reference = _reference_price(code, position, market)
    if held <= 0.0:
        desired = weight * nav_exec / reference if reference else 0.0
        side = _BUY
        status = _UNTRADABLE
    else:
        if reference is None and weight <= 0.0:
            # Full exit that cannot be priced: the sell is blocked.
            desired = 0.0
            side = _SELL
            status = _BLOCKED_EXIT
        elif reference is None:
            # The target raises the holding but no price exists, so the size
            # cannot be computed: this is an unpriceable buy, not an exit. The
            # holding is retained and ``desired_shares`` stays at the current
            # level because no tradable target price exists to size it.
            desired = held
            side = _BUY
            status = _UNPRICEABLE
        else:
            desired = weight * nav_exec / reference
            if abs(desired - held) <= SHARE_TOLERANCE * max(held, 1.0):
                return None
            side = _SELL if desired < held else _BUY
            status = _BLOCKED_EXIT if side == _SELL else _UNTRADABLE
    volume, amt = _snapshot_values(market, code)
    return _Order(
        ts_code=code,
        side=side,
        desired_shares=desired,
        current_shares=held,
        price=0.0 if reference is None else reference,
        target_weight=weight,
        volume=volume,
        amt=amt,
        fill_status=status,
        blocked=True,
    )


def _fill(
    order: _Order,
    filled_shares: float,
    notional: float,
    cost: float,
    status: str,
    achieved_shares: float,
) -> TradeFill:
    """Build the audit record of ``order`` at ``achieved_shares``."""
    return TradeFill(
        ts_code=order.ts_code,
        side=order.side,
        desired_shares=order.desired_shares,
        filled_shares=filled_shares,
        vwap=order.price,
        filled_notional=notional,
        unfilled_notional=abs(order.desired_shares - achieved_shares)
        * order.price,
        cost=cost,
        fill_status=status,
        target_weight=order.target_weight,
        volume=order.volume,
        amt=order.amt,
    )


def _blocked_fill(order: _Order) -> TradeFill:
    return _fill(order, 0.0, 0.0, 0.0, order.fill_status, order.current_shares)


def _carried_price(
    position: Position | None, market: ExecutionSnapshot, code: str
) -> tuple[float, int]:
    """Post-trade price and staleness of ``code`` after the execution day."""
    close = _positive(market.close, code)
    if close is not None:
        return close, 0
    vwap = _positive(market.vwap, code)
    if vwap is not None:
        return vwap, 0
    if position is None:
        return 0.0, 0
    return position.last_price, position.stale_days + 1


def execute_targets(
    ledger: PortfolioLedger,
    targets: TargetWeights,
    market: ExecutionSnapshot,
    cost_rate: float,
) -> ExecutionResult:
    """Execute ``targets`` against ``market`` on the next trading day.

    Args:
        ledger: Pre-trade book, dated before the execution day, with positions
            valued at their last known close.
        targets: Target weights and their signal/execution dates.
        market: Execution-day VWAP, volume, amount and close per asset.
        cost_rate: Per-side cost rate charged on actual traded notional.

    Returns:
        An :class:`ExecutionResult` holding every trade, the aggregate notionals
        and costs, the fill rate, the target/actual deviation and the post-trade
        ledger dated at ``targets.exec_date``.

    Raises:
        ValueError: If the target is stale against the snapshot, the pre-trade
            ledger is dated on or after the execution day, or ``cost_rate`` is
            negative.
    """
    if targets.exec_date != market.trade_date:
        raise ValueError(
            "target exec_date must equal the snapshot trade_date; got "
            f"{targets.exec_date} vs {market.trade_date}"
        )
    if ledger.trade_date >= targets.exec_date:
        raise ValueError(
            "the pre-trade ledger must be dated before the execution day; got "
            f"{ledger.trade_date} vs {targets.exec_date}"
        )
    rate = float(cost_rate)
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError(
            f"cost_rate must be finite and non-negative, got {cost_rate}"
        )

    positions = {position.ts_code: position for position in ledger.positions}
    marks = {
        code: _mark_price(position, market)
        for code, position in positions.items()
    }
    stale = tuple(
        sorted(
            code
            for code in positions
            if _positive(market.vwap, code) is None
        )
    )
    nav_exec = ledger.cash + sum(
        position.shares * marks[code] for code, position in positions.items()
    )
    if not np.isfinite(nav_exec) or nav_exec <= 0.0:
        raise ValueError(
            "pre-trade NAV at execution prices must be positive, got "
            f"{nav_exec}"
        )

    target_of = {
        code: float(weight)
        for code, weight in zip(targets.assets, targets.weights, strict=True)
    }
    sells: list[_Order] = []
    buys: list[_Order] = []
    for code in sorted(set(target_of) | set(positions)):
        weight = target_of.get(code, 0.0)
        position = positions.get(code)
        held = 0.0 if position is None else position.shares
        vwap = _tradable_vwap(market, code)
        order = (
            _blocked_order(code, weight, held, position, market, nav_exec)
            if vwap is None
            else _live_order(code, weight, held, vwap, nav_exec, market)
        )
        if order is None:
            continue
        (sells if order.side == _SELL else buys).append(order)

    cash = ledger.cash
    fills: list[TradeFill] = []
    total_cost = 0.0
    sell_notional = 0.0
    final_shares = {
        code: position.shares for code, position in positions.items()
    }

    for order in sells:
        if order.blocked:
            fills.append(_blocked_fill(order))
            continue
        sold = order.current_shares - order.desired_shares
        notional = sold * order.price
        cost = notional * rate
        cash += notional - cost
        sell_notional += notional
        total_cost += cost
        final_shares[order.ts_code] = order.desired_shares
        fills.append(
            _fill(
                order, sold, notional, cost, _FILLED, order.desired_shares
            )
        )

    wanted = [
        (order, (order.desired_shares - order.current_shares) * order.price)
        for order in buys
        if not order.blocked
    ]
    requirement = sum(notional * (1.0 + rate) for _, notional in wanted)
    available = cash
    if requirement <= 0.0 or requirement <= available + CASH_TOLERANCE:
        factor = 1.0
    else:
        factor = available / requirement

    buy_notional = 0.0
    for order in buys:
        if order.blocked:
            fills.append(_blocked_fill(order))
            continue
        filled = (order.desired_shares - order.current_shares) * factor
        notional = filled * order.price
        cost = notional * rate
        cash -= notional + cost
        buy_notional += notional
        total_cost += cost
        achieved = order.current_shares + filled
        final_shares[order.ts_code] = achieved
        status = _FILLED if factor >= 1.0 else _SCALED
        fills.append(_fill(order, filled, notional, cost, status, achieved))

    if cash < -CASH_TOLERANCE:
        raise AssertionError(f"execution produced negative cash: {cash}")
    cash, cash_clamp_adjustment = clamp_cash(cash)

    post_positions: list[Position] = []
    for code in sorted(final_shares):
        shares = final_shares[code]
        if shares <= 0.0:
            continue
        last_price, stale_days = _carried_price(
            positions.get(code), market, code
        )
        post_positions.append(
            Position(
                ts_code=code,
                shares=shares,
                last_price=last_price,
                stale_days=stale_days,
            )
        )
    post = PortfolioLedger(
        trade_date=targets.exec_date,
        cash=cash,
        positions=tuple(post_positions),
    )

    actual_weights: dict[str, float] = {}
    for position in post.positions:
        price = _positive(market.vwap, position.ts_code)
        if price is None:
            price = position.last_price
        actual_weights[position.ts_code] = (
            position.shares * price / nav_exec
        )
    actual_weights[CASH] = cash / nav_exec
    target_level = dict(target_of)
    target_level[CASH] = targets.cash_weight
    deviation = 0.5 * sum(
        abs(target_level.get(code, 0.0) - actual_weights.get(code, 0.0))
        for code in sorted(set(target_level) | set(actual_weights))
    )

    # Every target asset asks for ``weight * nav_exec`` whether or not it can be
    # priced, so a blocked order lowers the fill rate instead of being dropped
    # from the denominator. The achieved notional is the post-trade holding of
    # that asset at its execution price: a trim that only sells the excess still
    # reaches its target and counts as filled. Cash is not part of the ratio.
    requested_notional = float(sum(target_of.values())) * nav_exec
    achieved_notional = 0.0
    for code in target_of:
        price = _positive(market.vwap, code)
        if price is None:
            reference = _reference_price(code, positions.get(code), market)
            price = 0.0 if reference is None else reference
        achieved_notional += final_shares.get(code, 0.0) * price
    fill_rate = (
        achieved_notional / requested_notional
        if requested_notional > 0.0
        else 1.0
    )
    unfilled_total = max(requested_notional - achieved_notional, 0.0)

    return ExecutionResult(
        exec_date=targets.exec_date,
        nav_exec=nav_exec,
        cash_before=ledger.cash,
        cash_after=cash,
        fills=tuple(fills),
        total_cost=total_cost,
        buy_notional=buy_notional,
        sell_notional=sell_notional,
        unfilled_notional=unfilled_total,
        fill_rate=fill_rate,
        target_actual_deviation=deviation,
        ledger=post,
        stale_marks=stale,
        cash_clamp_adjustment=cash_clamp_adjustment,
    )


def trade_table(result: ExecutionResult, signal_date: dt.date) -> pl.DataFrame:
    """Return the trade-level ledger table of one execution (design §13.2).

    ``filled_weight`` is the signed traded notional over ``nav_exec``, so it
    sums to the traded weight change per asset (negative for a sell). Untradable
    and scaled-shortfall orders stay in the table with their ``fill_status``.
    """
    rows: dict[str, list[object]] = {
        COL_SIGNAL_DATE: [signal_date] * len(result.fills),
        COL_EXEC_DATE: [result.exec_date] * len(result.fills),
        COL_TS_CODE: [],
        COL_SIDE: [],
        COL_TARGET_WEIGHT: [],
        COL_VWAP: [],
        COL_VOLUME: [],
        COL_AMT: [],
        COL_FILLED_NOTIONAL: [],
        COL_FILLED_WEIGHT: [],
        COL_UNFILLED_NOTIONAL: [],
        COL_COST: [],
        COL_FILL_STATUS: [],
    }
    for fill in result.fills:
        sign = 1.0 if fill.side == _BUY else -1.0
        filled_weight = (
            0.0
            if fill.filled_notional == 0.0
            else sign * fill.filled_notional / result.nav_exec
        )
        rows[COL_TS_CODE].append(fill.ts_code)
        rows[COL_SIDE].append(fill.side)
        rows[COL_TARGET_WEIGHT].append(fill.target_weight)
        rows[COL_VWAP].append(fill.vwap)
        rows[COL_VOLUME].append(fill.volume)
        rows[COL_AMT].append(fill.amt)
        rows[COL_FILLED_NOTIONAL].append(fill.filled_notional)
        rows[COL_FILLED_WEIGHT].append(filled_weight)
        rows[COL_UNFILLED_NOTIONAL].append(fill.unfilled_notional)
        rows[COL_COST].append(fill.cost)
        rows[COL_FILL_STATUS].append(fill.fill_status)
    schema = {
        COL_SIGNAL_DATE: pl.Date,
        COL_EXEC_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        COL_SIDE: pl.String,
        COL_TARGET_WEIGHT: pl.Float64,
        COL_VWAP: pl.Float64,
        COL_VOLUME: pl.Float64,
        COL_AMT: pl.Float64,
        COL_FILLED_NOTIONAL: pl.Float64,
        COL_FILLED_WEIGHT: pl.Float64,
        COL_UNFILLED_NOTIONAL: pl.Float64,
        COL_COST: pl.Float64,
        COL_FILL_STATUS: pl.String,
    }
    if tuple(schema) != LEDGER_TRADE_COLUMNS:
        raise AssertionError("trade table schema drifted from the contract")
    return pl.DataFrame(rows, schema=schema)


def position_table(
    ledger: PortfolioLedger, close: Mapping[str, float]
) -> pl.DataFrame:
    """Return the post-trade holdings and their daily weights (design §13.2).

    ``is_stale`` is true when the close is missing or unusable and the last
    known close was carried; that carried price is also the ``close`` column and
    the valuation price.
    """
    prices: dict[str, float] = {}
    stale: dict[str, bool] = {}
    for position in ledger.positions:
        price = _positive(close, position.ts_code)
        stale[position.ts_code] = price is None
        prices[position.ts_code] = (
            position.last_price if price is None else price
        )
    total = ledger.cash + sum(
        position.shares * prices[position.ts_code]
        for position in ledger.positions
    )
    if total <= 0.0:
        raise ValueError(
            "portfolio NAV must be positive to report weights, got "
            f"{total}"
        )
    rows: dict[str, list[object]] = {
        COL_TRADE_DATE: [],
        COL_TS_CODE: [],
        COL_ACTUAL_WEIGHT: [],
        COL_SHARES: [],
        COL_CLOSE: [],
        COL_IS_STALE: [],
    }
    for position in ledger.positions:
        rows[COL_TRADE_DATE].append(ledger.trade_date)
        rows[COL_TS_CODE].append(position.ts_code)
        rows[COL_ACTUAL_WEIGHT].append(
            position.shares * prices[position.ts_code] / total
        )
        rows[COL_SHARES].append(position.shares)
        rows[COL_CLOSE].append(prices[position.ts_code])
        rows[COL_IS_STALE].append(stale[position.ts_code])
    schema = {
        COL_TRADE_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        COL_ACTUAL_WEIGHT: pl.Float64,
        COL_SHARES: pl.Float64,
        COL_CLOSE: pl.Float64,
        COL_IS_STALE: pl.Boolean,
    }
    if tuple(schema) != ACTUAL_WEIGHT_COLUMNS:
        raise AssertionError("position table schema drifted from the contract")
    return pl.DataFrame(rows, schema=schema)
