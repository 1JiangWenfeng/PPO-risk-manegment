"""Fixed-share signals and reproducible, conservative daily-close fills.

Rules are per-code dictionaries with all six required fields: can_buy,
can_sell (actual bools), buy_lot (positive Decimal), odd_lot_rule
('sell_all', 'allow', 'forbid'/'lot_only'), settlement_date (date), and aware
known_at. Optional [effective_from,effective_to) bounds rule applicability;
signal_as_of/execution_as_of give exact aware information cutoffs. Date-only
fallback is a daily bound, not a substitute for upstream time certification.
Use signal-available rules when planning and execution-available rules when
filling. Neither stage infers missing trading status.
"""
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_FLOOR, localcontext

from .contracts import EvidenceMissing, InvalidData
from .ledger import (
    Book, ZERO, _amount, _available_at, _date, _event_schema, _identity,
    _verified_event, apply_events, mark_nav,
)


class PlanningFailure(InvalidData):
    """No stable feasible integer target was certified within 64 steps."""


@dataclass(frozen=True)
class Order:
    order_id: str
    signal_date: date
    execute_date: date
    ts_code: str
    side: str
    quantity: Decimal

    def __post_init__(self):
        _identity(self.order_id, 'order_id')
        _identity(self.ts_code, 'ts_code')
        _date(self.signal_date, 'signal_date')
        _date(self.execute_date, 'execute_date')
        if self.signal_date >= self.execute_date:
            raise InvalidData('signal_date must precede execute_date')
        if self.side not in ('buy', 'sell'):
            raise InvalidData('side must be buy or sell')
        _amount(self.quantity, 'quantity', positive=True)


@dataclass(frozen=True)
class PlannedOrders:
    orders: tuple[Order, ...]
    diagnostics: tuple[dict, ...]
    targets: dict[str, Decimal]
    estimated_cash: Decimal

    def __post_init__(self):
        object.__setattr__(self, 'diagnostics', deepcopy(self.diagnostics))
        object.__setattr__(self, 'targets', deepcopy(self.targets))


def _cost(value):
    _amount(value, 'cost')
    if value >= 1:
        raise InvalidData('cost must be less than one')


def _rule(rules, code, day, phase='signal'):
    try:
        row = rules[code]
        fields = {'can_buy', 'can_sell', 'buy_lot', 'odd_lot_rule', 'settlement_date', 'known_at'}
        if not isinstance(row, dict) or not fields <= row.keys():
            raise EvidenceMissing(f'incomplete trading rule: {code}')
        if type(row['can_buy']) is not bool or type(row['can_sell']) is not bool:
            raise EvidenceMissing(f'unknown trading status: {code}')
        _amount(row['buy_lot'], 'buy_lot', positive=True)
        if row['odd_lot_rule'] not in ('sell_all', 'allow', 'forbid', 'lot_only'):
            raise EvidenceMissing(f'unknown odd_lot_rule: {code}')
        _date(row['settlement_date'], 'settlement_date')
        _available_at(row['known_at'], day, row.get(f'{phase}_as_of'))
        for name in ('effective_from', 'effective_to'):
            if name in row:
                _date(row[name], name)
        if row.get('effective_from', day) > day or ('effective_to' in row and row['effective_to'] <= day):
            raise EvidenceMissing(f'trading rule outside effective dates: {code}')
        return row
    except (KeyError, TypeError, InvalidData) as exc:
        raise EvidenceMissing(f'invalid or unavailable trading rule: {code}: {exc}') from exc


def _floor_lot(quantity, lot):
    return (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot


def _sale_quantity(wanted, held, sellable, rule):
    if not rule['can_sell']:
        return ZERO
    quantity = min(wanted, sellable)
    if rule['odd_lot_rule'] == 'allow':
        return quantity
    if rule['odd_lot_rule'] == 'sell_all' and quantity == held:
        return quantity
    return _floor_lot(quantity, rule['buy_lot'])


def plan_orders(book: Book, candidates: tuple[str, ...], quotes: dict[str, Decimal],
                rules: dict, cost: Decimal, signal: date, execute: date) -> tuple[Order, ...]:
    """Size once from signal-day inputs. See rich helper for deviation reasons."""
    return plan_orders_with_diagnostics(book, candidates, quotes, rules, cost, signal, execute).orders


def plan_orders_with_diagnostics(book: Book, candidates: tuple[str, ...],
                                 quotes: dict[str, Decimal], rules: dict, cost: Decimal,
                                 signal: date, execute: date) -> PlannedOrders:
    """Maximize the feasible discrete equal-budget target without borrowing.

    The binary bracket can straddle an integer threshold forever. Certify its
    final feasible target when there is no intervening lot boundary, rather
    than falsely requiring equality across feasible/infeasible endpoints.
    Receivables are part of NAV but cannot finance trades. Locked holdings
    occupy budget. A 64-step non-convergence raises planning_failure and never
    returns partial orders. Invalid/empty signals must be skipped by callers.
    """
    _date(signal, 'signal')
    _date(execute, 'execute')
    _cost(cost)
    if book.date > signal or signal >= execute:
        raise InvalidData('invalid planning dates')
    if not isinstance(candidates, tuple) or not candidates:
        raise InvalidData('candidates must be a nonempty tuple of unique codes')
    for code in candidates:
        _identity(code, 'candidate')
    if len(set(candidates)) != len(candidates):
        raise InvalidData('candidates must be a nonempty tuple of unique codes')
    nav = mark_nav(book, quotes)
    codes = sorted(set(candidates) | {c for c, q in book.shares.items() if q > ZERO})
    available_rules = {code: _rule(rules, code, signal) for code in codes}
    prices = {code: _amount(quotes.get(code), f'quote[{code}]', positive=True) for code in codes}
    diagnostics = []
    for code in codes:
        held = book.shares.get(code, ZERO)
        sell = _sale_quantity(held, held, book.sellable.get(code, ZERO), available_rules[code])
        if sell < held:
            diagnostics.append(dict(ts_code=code, reason='locked_position', quantity=held - sell))
        if code in candidates and not available_rules[code]['can_buy']:
            diagnostics.append(dict(ts_code=code, reason='buy_not_allowed'))
    count = Decimal(len(candidates))

    def target_at(budget):
        target, cash = {}, book.cash
        for code in codes:
            held = book.shares.get(code, ZERO)
            row, price = available_rules[code], prices[code]
            desired = (_floor_lot(budget / count / price, row['buy_lot'])
                       if code in candidates else ZERO)
            if desired >= held:
                quantity = (held + _floor_lot(desired - held, row['buy_lot'])
                            if row['can_buy'] else held)
            else:
                quantity = held - _sale_quantity(held - desired, held, book.sellable.get(code, ZERO), row)
            target[code] = quantity
            delta = quantity - held
            cash -= delta * price + abs(delta) * price * cost
        return target, cash

    with localcontext() as context:
        context.prec = 80
        low, high = ZERO, nav
        targets, cash = target_at(low)
        if cash < ZERO:
            raise PlanningFailure('planning_failure: infeasible minimum target')
        upper, upper_cash = target_at(high)
        if upper_cash >= ZERO:
            targets, cash = upper, upper_cash
            certified_budget = high
        else:
            steps = [count * prices[c] * available_rules[c]['buy_lot'] for c in candidates]
            for _ in range(64):
                middle = (low + high) / 2
                current, current_cash = target_at(middle)
                if current_cash >= ZERO:
                    low, targets, cash = middle, current, current_cash
                else:
                    high, upper = middle, current
                next_boundary = min(((low / step).to_integral_value(rounding=ROUND_FLOOR) + 1) * step
                                    for step in steps)
                # Certify the exact discontinuity, instead of approaching it
                # asymptotically from either side with a floating tolerance.
                if next_boundary < high:
                    boundary_target, boundary_cash = target_at(next_boundary)
                    if boundary_cash < ZERO:
                        high, upper = next_boundary, boundary_target
                    else:
                        low, targets, cash = next_boundary, boundary_target, boundary_cash
                    next_boundary = min(((low / step).to_integral_value(rounding=ROUND_FLOOR) + 1) * step
                                        for step in steps)
                if targets == upper or next_boundary >= high:
                    break
            else:
                raise PlanningFailure('planning_failure: integer target not stable after 64 steps')
            certified_budget = low
        # Independent final cash check from the actual fixed deltas.
        final_cash = book.cash
        orders = []
        for code in codes:
            delta = targets[code] - book.shares.get(code, ZERO)
            final_cash -= delta * prices[code] + abs(delta) * prices[code] * cost
            if delta:
                side = 'buy' if delta > ZERO else 'sell'
                order_id = f'{signal.isoformat()}:{execute.isoformat()}:{code}:{side}'
                orders.append(Order(order_id, signal, execute, code, side, abs(delta)))
        if final_cash < ZERO or final_cash != cash:
            raise PlanningFailure('planning_failure: final target failed cash reconciliation')
        # A full exit may permit an odd lot even though this final partial
        # reduction cannot. Diagnose the actual certified target, not merely
        # the minimum holding obtained by hypothetically exiting everything.
        for code in codes:
            held = book.shares.get(code, ZERO)
            row = available_rules[code]
            desired = (_floor_lot(certified_budget / count / prices[code], row['buy_lot'])
                       if code in candidates else ZERO)
            if desired < held and row['can_sell']:
                available_sale = min(held - desired, book.sellable.get(code, ZERO))
                retained_odd = available_sale - (held - targets[code])
                if retained_odd > ZERO:
                    diagnostics.append(dict(ts_code=code, reason='odd_lot_restriction',
                                       quantity=retained_odd, desired_quantity=desired,
                                       actual_quantity=targets[code]))
    orders.sort(key=lambda order: (order.side == 'buy', order.ts_code, order.order_id))
    return PlannedOrders(tuple(orders), tuple(diagnostics), targets, final_cash)


def _cancelling_action(order, row, day):
    actions = row.get('corporate_actions', ())
    if not isinstance(actions, (list, tuple)):
        raise EvidenceMissing('corporate_actions must be an explicit event sequence')
    seen = {}
    for action in actions:
        _event_schema(action)
        key = action['event_id']
        if key in seen and seen[key] != action:
            raise EvidenceMissing('conflicting corporate action ids')
        seen[key] = action
        if action['ts_code'] != order.ts_code:
            raise EvidenceMissing('corporate action code does not match its rule')
        if order.signal_date < action['effective_date'] <= day:
            _verified_event(action, day, row.get('execution_as_of'))
            if action['type'] == 'split' or action.get('cancel_pending_orders') is True:
                return action
    return None


def execute_orders(book: Book, orders: tuple[Order, ...], quotes: dict[str, Decimal],
                   rules: dict, cost: Decimal, day: date) -> tuple[Book, list[dict]]:
    """Sells first, then code/id-sorted fixed buys; no resizing or retries.

    Fill rows always contain order identity, dates, side, quantity, status,
    reason, price (or None), notional and fee (zero for unfilled orders).
    A split with signal < effective_date <= execution cancels its old orders
    only when explicitly passed in the code's corporate_actions evidence.
    """
    _date(day, 'day')
    _cost(cost)
    if not isinstance(orders, tuple) or any(not isinstance(o, Order) for o in orders):
        raise InvalidData('orders must be a tuple of Order')
    ids = [o.order_id for o in orders]
    if len(ids) != len(set(ids)):
        raise InvalidData('duplicate order identity in execution batch')
    current = apply_events(book, [], day)
    rows = []
    for order in sorted(orders, key=lambda o: (o.side == 'buy', o.ts_code, o.order_id)):
        row = dict(order_id=order.order_id, signal_date=order.signal_date,
                   execute_date=order.execute_date, date=day, ts_code=order.ts_code,
                   side=order.side, quantity=order.quantity, status='rejected',
                   reason=None, price=None, notional=ZERO, fee=ZERO)
        rows.append(row)
        if order.execute_date != day:
            row['reason'] = 'wrong_execution_date'
            continue
        try:
            trading = _rule(rules, order.ts_code, day, phase='execution')
            action = _cancelling_action(order, trading, day)
        except (EvidenceMissing, InvalidData) as exc:
            row.update(reason='rules_unavailable', detail=str(exc))
            continue
        if action is not None:
            row.update(status='cancelled', reason='corporate_action_after_signal', event_id=action['event_id'])
            continue
        if not trading[f'can_{order.side}']:
            row['reason'] = 'trading_disabled'
            continue
        try:
            price = _amount(quotes.get(order.ts_code), 'execution price', positive=True)
        except (InvalidData, AttributeError):
            row['reason'] = 'invalid_price'
            continue
        row['price'] = price
        code, quantity = order.ts_code, order.quantity
        held = current.shares.get(code, ZERO)
        sellable = current.sellable.get(code, ZERO)
        is_lot = quantity % trading['buy_lot'] == ZERO
        odd_sale = (order.side == 'sell' and
                    (trading['odd_lot_rule'] == 'allow' or
                     (trading['odd_lot_rule'] == 'sell_all' and quantity == held)))
        if not is_lot and not odd_sale:
            row['reason'] = 'invalid_lot'
            continue
        notional = quantity * price
        fee = cost * notional
        if order.side == 'buy':
            if trading['settlement_date'] <= day:
                row['reason'] = 'rules_unavailable'
                continue
            if notional + fee > current.cash:
                row['reason'] = 'insufficient_cash'
                continue
            shares = dict(current.shares)
            shares[code] = held + quantity
            pending = current.unsettled + (dict(ts_code=code, quantity=quantity,
                       settlement_date=trading['settlement_date'], order_id=order.order_id),)
            current = Book(day, current.cash - notional - fee, shares, current.sellable,
                           current.receivables, current.applied_events, current.entitlements, pending)
        else:
            if quantity > sellable or quantity > held:
                row['reason'] = 'insufficient_sellable'
                continue
            shares, available = dict(current.shares), dict(current.sellable)
            shares[code], available[code] = held - quantity, sellable - quantity
            if shares[code] == ZERO:
                shares.pop(code)
            if available[code] == ZERO:
                available.pop(code)
            current = Book(day, current.cash + notional - fee, shares, available,
                           current.receivables, current.applied_events, current.entitlements, current.unsettled)
        row.update(status='filled', reason=None, price=price, notional=notional, fee=fee)
    return current, rows
