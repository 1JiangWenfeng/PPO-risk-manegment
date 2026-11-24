"""Signal-price frozen quantities and sell-before-buy research accounting.

No market access or persistence occurs here. Callers supply signal-known flags
to make_order and execution-day flags to execute_order separately. Tiny negative
solver weights within the approved 2e-6 tolerance mean a zero long-only target;
the caller must persist raw and interpreted targets for independent auditing.
Actual positive quantities are never cleaned up, including sub-step residuals.
"""
import math
from decimal import Decimal, ROUND_DOWN

import numpy as np

from cvar_portfolio.etf.artifacts import fingerprint
from .contracts import AccountState, AllocationResult, FillResult, FrozenOrder, ResearchError


def _require(condition, message):
    if not condition:
        raise ResearchError('EXECUTION', message)


def _parameters(cfg):
    fee, step = cfg.get('cost_per_side'), cfg.get('unit_step')
    _require(isinstance(fee, (int, float)) and math.isfinite(fee) and 0 <= fee < 1,
             'cost_per_side must be finite in [0,1)')
    _require(isinstance(step, (int, float)) and math.isfinite(step) and step > 0,
             'unit_step must be finite and positive')
    return float(fee), float(step)


def _price(prices, code):
    price = prices.get(code)
    _require(isinstance(price, (int, float, np.number)) and np.isfinite(price) and price > 0,
             f'{code}: missing or invalid research valuation price')
    return float(price)


def _flag(flags, code, side):
    value = flags.get(code)
    _require(isinstance(value, (bool, np.bool_)), f'{code}: missing boolean {side} proxy')
    return bool(value)


def _truncate(quantity, step):
    _require(math.isfinite(quantity) and quantity >= 0, 'invalid quantity')
    # Decimal protocol steps make truncation idempotent for frozen grid units;
    # repeated binary floor(0.03 / 1e-8) could otherwise lose another tick.
    quantum = Decimal(str(step))
    ticks = (Decimal(str(quantity)) / quantum).to_integral_value(rounding=ROUND_DOWN)
    result = float(ticks * quantum)
    if result > quantity:
        result = float(max(Decimal(0), ticks - 1) * quantum)
    return result


def mark_weights(state: AccountState, prices: dict[str, float]) -> tuple[float, dict[str, float]]:
    """Value every positive old holding; weights exclude the cash balance."""
    values = {code: units * _price(prices, code)
              for code, units in sorted(state.units.items()) if units > 0}
    nav = math.fsum([state.cash, *values.values()])
    _require(math.isfinite(nav) and nav > 0 and all(math.isfinite(v) for v in values.values()),
             'nonpositive or nonfinite marked NAV')
    return nav, {code: value / nav for code, value in values.items()}


def _capped_buys(requested, prices, cash, fee, step):
    required = math.fsum(quantity * prices[code] * (1 + fee)
                         for code, quantity in requested.items())
    _require(math.isfinite(required), 'nonfinite requested purchase cost')
    scale = min(1., max(0., cash) / required) if required > 0 else 1.
    actual = {code: _truncate(quantity * scale, step) for code, quantity in requested.items()}
    # Deterministic quantity reductions, rather than an unreported cash cleanup,
    # protect the stricter AccountState bound even at floating-point endpoints.
    costs = {code: quantity * prices[code] * (1 + fee) for code, quantity in actual.items()}
    total = math.fsum(costs.values())
    if total > max(0., cash):
        for code in reversed(sorted(actual)):
            if actual[code] == 0:
                continue
            needed = math.ceil((total - max(0., cash)) / (step * prices[code] * (1 + fee)))
            actual[code] = _truncate(max(0., actual[code] - max(1, needed) * step), step)
            costs[code] = actual[code] * prices[code] * (1 + fee)
            total = math.fsum(costs.values())
            if total <= max(0., cash):
                break
    _require(total <= max(0., cash), 'purchase scaling failed cash constraint')
    return actual, scale


def make_order(state: AccountState, result: AllocationResult, prices: dict[str, float],
               can_buy: dict[str, bool], can_sell: dict[str, bool], execution_date: int,
               origin: str, risk_ref: str, cfg: dict) -> FrozenOrder:
    """Freeze signal-price quantities after one mechanical funding precheck.

    The raw AllocationResult is untouched. T07 persists both raw weights and
    max(0, raw_weight), their differences at signal prices, and this frozen delta.
    Cash targets have the same numerical-zero interpretation. No risk problem is
    solved again and no execution-date information is accepted by this function.
    """
    fee, step = _parameters(cfg)
    nav, _ = mark_weights(state, prices)
    _require(np.all(result.weights >= -2e-6) and result.cash >= -2e-6,
             'negative target beyond approved numerical tolerance')
    _require(result.cash <= 1 + 2e-6, 'cash target exceeds funding')
    weights = dict(zip(result.codes, result.weights))
    codes = sorted(set(weights) | {code for code, units in state.units.items() if units > 0})
    quotes = {code: _price(prices, code) for code in codes}
    delta = {}
    for code in codes:
        target = nav * max(0., weights.get(code, 0.)) / quotes[code]
        difference = target - state.units.get(code, 0.)
        if difference < 0:
            quantity = _truncate(-difference, step) if _flag(can_sell, code, 'can_sell') else 0.
            delta[code] = -quantity
        elif difference > 0:
            quantity = _truncate(difference, step) if _flag(can_buy, code, 'can_buy') else 0.
            delta[code] = quantity
    sale_cash = math.fsum(-quantity * quotes[code] * (1 - fee)
                          for code, quantity in delta.items() if quantity < 0)
    buys = {code: quantity for code, quantity in delta.items() if quantity > 0}
    capped, _ = _capped_buys(buys, quotes, math.fsum([state.cash, sale_cash]), fee, step)
    delta.update(capped)
    return FrozenOrder(state.date, execution_date,
                       {code: quantity for code, quantity in delta.items() if quantity != 0},
                       origin, risk_ref, min(1., max(0., float(result.cash))))


def execute_order(state: AccountState, order: FrozenOrder | None, prices: dict[str, float],
                  can_buy: dict[str, bool], can_sell: dict[str, bool], day: int,
                  cfg: dict, *, execution_prices: dict[str, float] | None = None) -> FillResult:
    """Mark a new observed day and expire that day's order after one fill.

    Input state.previous_nav is the preceding close's post-fee NAV. The returned
    state.previous_nav becomes today's post-fee NAV; ledger.previous_nav retains
    the input value. Initialize on the preceding observed date to record the
    first evaluation cash day. A final day with no order retains all holdings.
    """
    fee, step = _parameters(cfg)
    _require(day > state.date, 'account valuation date must strictly advance')
    if order is not None:
        _require(order.signal_date == state.date and order.execution_date == day,
                 'order must execute once on its designated next observed day')
    pretrade_nav, _ = mark_weights(state, prices)
    units = dict(state.units)
    requests = {} if order is None else dict(sorted(order.delta.items()))
    trade_prices = prices if execution_prices is None else execution_prices
    quotes = {code: _price(trade_prices, code) for code in requests}
    actual, reasons, observed = {}, {}, {}
    for code, requested in requests.items():
        # Both flags are persisted as execution-day direction evidence.
        observed[code] = (_flag(can_buy, code, 'can_buy'), _flag(can_sell, code, 'can_sell'))
        reasons[code] = []
        actual[code] = 0.
        if requested < 0:
            if not observed[code][1]:
                reasons[code].append('sell_proxy_blocked')
                continue
            owned = units.get(code, 0.)
            if -requested > owned:
                reasons[code].append('insufficient_units')
            quantity = _truncate(min(-requested, owned), step)
            if quantity < min(-requested, owned):
                reasons[code].append('unit_step')
            actual[code] = -quantity
        elif requested > 0 and not observed[code][0]:
            reasons[code].append('buy_proxy_blocked')
    sale_cash = math.fsum(-quantity * quotes[code] * (1 - fee)
                          for code, quantity in actual.items() if quantity < 0)
    available = math.fsum([state.cash, sale_cash])
    buys = {code: quantity for code, quantity in requests.items()
            if quantity > 0 and observed[code][0]}
    capped, buy_scale = _capped_buys(buys, quotes, available, fee, step)
    for code, quantity in capped.items():
        actual[code] = quantity
        if buy_scale < 1:
            reasons[code].append('cash_shortfall')
        if quantity < buys[code] * buy_scale:
            reasons[code].append('unit_step')
    fees = math.fsum(abs(quantity) * quotes[code] * fee for code, quantity in actual.items())
    cash = math.fsum([state.cash, *(-quantity * quotes[code] for code, quantity in actual.items()), -fees])
    _require(cash >= -1e-8, 'posttrade cash violates AccountState bound')
    for code, quantity in actual.items():
        if quantity != 0:
            units[code] = math.fsum([units.get(code, 0.), quantity])
            _require(units[code] >= 0, f'{code}: negative posttrade quantity')
    # Keep every existing positive quantity, including sub-step residuals.
    marked = AccountState(day, units, cash, state.previous_nav)
    nav, _ = mark_weights(marked, prices)
    tolerance = max(1e-6, abs(nav) * 1e-12)
    repricing = 0. if execution_prices is None else math.fsum(
        quantity * (prices[code] - quotes[code]) for code, quantity in actual.items()
        if quantity != 0)
    _require(abs(nav - (pretrade_nav - fees + repricing)) <= tolerance,
             'posttrade NAV conservation failed')
    final = AccountState(day, units, cash, nav)
    order_id = None if order is None else fingerprint({
        'signal_date': order.signal_date, 'execution_date': order.execution_date,
        'delta': order.delta, 'origin': order.origin, 'risk_ref': order.risk_ref,
        'active_cash_target': order.active_cash_target})
    context = {'schema_version': 1, 'date': day,
               'signal_date': None if order is None else order.signal_date,
               'execution_date': day, 'order_id': order_id,
               'origin': 'no_order' if order is None else order.origin,
               'risk_ref': None if order is None else order.risk_ref}
    records = []
    for code, requested in requests.items():
        quantity = actual[code]
        why = reasons[code] or (['no_change'] if requested == 0 else ['full_fill'])
        records.append({**context, 'code': code, 'requested_delta': requested,
                        'filled_delta': quantity, 'unfilled_delta': requested - quantity,
                        'side': 'buy' if requested > 0 else 'sell' if requested < 0 else 'none',
                        'price': quotes[code], 'notional': abs(quantity) * quotes[code],
                        'gross_cash_flow': -quantity * quotes[code],
                        'fee': abs(quantity) * quotes[code] * fee,
                        'buy_scale': (0. if 'buy_proxy_blocked' in why else buy_scale)
                                     if requested > 0 else 1.,
                        'reason': why[0], 'reasons': why,
                        'units_before': state.units.get(code, 0.), 'units_after': units.get(code, 0.),
                        'can_buy': observed[code][0], 'can_sell': observed[code][1]})
    ledger = {**context, 'previous_nav': state.previous_nav, 'pretrade_nav': pretrade_nav,
              'nav': nav, 'cash': cash, 'fees': fees,
              'daily_return': nav / state.previous_nav - 1., 'buy_scale': buy_scale}
    return FillResult(final, tuple(row for row in records if row['filled_delta'] != 0),
                      tuple(records), ledger)
