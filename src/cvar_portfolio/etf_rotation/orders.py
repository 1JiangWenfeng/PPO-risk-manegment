"""Causal fixed-unit research orders with signal-close fee budgeting.

Caller contract: signal_quotes may include cached *valuation* prices for missing
held assets so NAV remains complete. tradable must contain only assets with
same-day observed, valid signal prices: cached values never authorize orders.
At execution observed_quotes must contain observations only, never cached marks.
Calendar revisions may cancel execution; this module never reschedules orders.
Research settlement metadata is not certification of actual trading rules.
"""
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, localcontext
from hashlib import sha256

from cvar_portfolio.etf.contracts import InvalidData
from cvar_portfolio.etf.execution import Order, execute_orders, _cost, _floor_lot
from cvar_portfolio.etf.ledger import (
    Book, ZERO, MARKET_TIMEZONE, _amount, _date, _identity, mark_nav,
)


@dataclass(frozen=True)
class WeightedOrder(Order):
    target_weight: Decimal

    def __post_init__(self):
        super().__post_init__()
        _amount(self.target_weight, 'target_weight')
        if self.target_weight > 1:
            raise InvalidData('invalid target weight')


def _priority(order):
    return (order.side == 'buy', -order.target_weight if order.side == 'buy' else ZERO,
            order.ts_code, order.order_id)


def plan_weighted_orders(book: Book, weights: dict[str, Decimal],
                         signal_quotes: dict[str, Decimal], tradable: set[str],
                         cost: Decimal, signal_date: date, execute_date: date,
                         unit_step: Decimal, *, account_id: str = 'default'
                         ) -> tuple[tuple[WeightedOrder, ...], list[dict]]:
    """Freeze quantities once; sellable inventory and fees constrain purchases.

    Pass a distinct stable account_id for each strategy/cost/period account.
    Missing held valuation prices raise rather than silently understate NAV.
    """
    _date(signal_date, 'signal_date')
    _date(execute_date, 'execute_date')
    _cost(cost)
    _amount(unit_step, 'unit_step', positive=True)
    _identity(account_id, 'account_id')
    if book.date > signal_date or signal_date >= execute_date:
        raise InvalidData('invalid planning dates')
    for code, weight in weights.items():
        _identity(code, 'weight code')
        _amount(weight, 'weight')
        if weight > 1:
            raise InvalidData('invalid target weight')
    if sum(weights.values(), ZERO) > 1:
        raise InvalidData('target weights exceed one')
    nav = mark_nav(book, signal_quotes)
    diagnostics, sells, buys = [], {}, {}
    with localcontext() as context:
        context.prec = 80
        for code in sorted(set(weights) | set(book.shares)):
            if code not in tradable:
                diagnostics.append(dict(ts_code=code, reason='not_tradable_at_signal'))
                continue
            try:
                price = _amount(signal_quotes.get(code), 'signal price', positive=True)
            except InvalidData:
                diagnostics.append(dict(ts_code=code, reason='invalid_signal_price'))
                continue
            target = _floor_lot(nav * weights.get(code, ZERO) / price, unit_step)
            delta = target - book.shares.get(code, ZERO)
            if delta < ZERO:
                quantity = _floor_lot(min(-delta, book.sellable.get(code, ZERO)), unit_step)
                if quantity < -delta:
                    diagnostics.append(dict(ts_code=code, reason='locked_position', quantity=-delta-quantity))
                if quantity:
                    sells[code] = quantity
            elif delta > ZERO:
                quantity = _floor_lot(delta, unit_step)
                if quantity:
                    buys[code] = quantity
        available = book.cash + sum((q * signal_quotes[c] * (1-cost) for c,q in sells.items()), ZERO)
        need = sum((q * signal_quotes[c] * (1+cost) for c,q in buys.items()), ZERO)
        ratio = min(Decimal(1), available / need) if need else ZERO
        if need and ratio < 1:
            diagnostics.append(dict(reason='fee_budget_scaling', ratio=ratio,
                                    available=available, desired_cost=need))
        buys = {c:_floor_lot(q*ratio, unit_step) for c,q in buys.items()}
        orders = []
        for side, quantities in (('sell', sells), ('buy', buys)):
            for code, quantity in quantities.items():
                if not quantity:
                    continue
                # Length-delimited components avoid separator collisions in account IDs.
                parts = (account_id, signal_date.isoformat(), code, side)
                identity = sha256(''.join(f'{len(p)}:{p}' for p in parts).encode()).hexdigest()
                orders.append(WeightedOrder(identity, signal_date, execute_date, code,
                                            side, quantity, weights.get(code, ZERO)))
    return tuple(sorted(orders, key=_priority)), diagnostics


def fill_weighted_orders(book: Book, orders: tuple[WeightedOrder, ...],
                         observed_quotes: dict[str, Decimal], tradable: set[str],
                         cost: Decimal, day: date, settlement_date: date,
                         unit_step: Decimal) -> tuple[Book, list[dict]]:
    """Sell by code then buy by descending weight; reject whole fixed orders.

    settlement_date comes from the complete point-in-time calendar even on the
    last evaluation date. No price from that future date is required.
    """
    _date(day, 'day')
    _date(settlement_date, 'settlement_date')
    _amount(unit_step, 'unit_step', positive=True)
    _cost(cost)
    if settlement_date <= day:
        raise InvalidData('settlement_date must follow day')
    if not isinstance(orders, tuple) or any(not isinstance(o, WeightedOrder) for o in orders):
        raise InvalidData('orders must be a tuple of WeightedOrder')
    if len({o.order_id for o in orders}) != len(orders):
        raise InvalidData('duplicate order identity in execution batch')
    current, rows = execute_orders(book, (), {}, {}, cost, day)
    for order in sorted(orders, key=_priority):
        allowed = order.ts_code in tradable
        rule = dict(can_buy=allowed, can_sell=allowed, buy_lot=unit_step,
                    odd_lot_rule='allow', settlement_date=settlement_date,
                    known_at=datetime.combine(day, time(15), MARKET_TIMEZONE))
        current, result = execute_orders(current, (order,), observed_quotes,
                                         {order.ts_code:rule}, cost, day)
        result[0]['target_weight'] = order.target_weight
        rows.extend(result)
    return current, rows
