"""Continuous Decimal research accounts; cached marks never authorize trading.

``days`` is the certified causal open-day sequence, and ``next_date`` is full
calendar metadata (including terminal settlement), independent of price rows.
Market metadata asset_type/group_id must be point-in-time classifications;
missing classification is explicitly unclassified, never assumed equity.
Research total-return units receive no additional corporate-action cash flows.
"""
from dataclasses import asdict
from datetime import date
from decimal import Decimal

import polars as pl

from cvar_portfolio.etf.ledger import Book, ZERO, apply_events, mark_nav, _amount
from .orders import plan_weighted_orders, fill_weighted_orders


def _strings(value):
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {k: _strings(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strings(v) for v in value]
    return value


def _observations(rows):
    prices, tradable = {}, set()
    for code, row in rows.items():
        if not row.get('observed', False):
            continue
        p = row.get('price')
        valid = (row.get('valid') is True and isinstance(p, Decimal)
                 and p.is_finite() and p > ZERO)
        if valid:
            prices[code] = p
            if row.get('tradable') is True and not row.get('terminated_unsettled', False):
                tradable.add(code)
    return prices, tradable


def simulate_rotation(days: list[date], schedule: pl.DataFrame,
                      market: dict[date, dict[str, dict]],
                      targets: dict[date, dict[str, Decimal]], initial_cash: Decimal,
                      cost: Decimal, unit_step: Decimal, next_date: dict[date, date],
                      *, arm: str = 'rotation', account_id: str = 'default') -> dict:
    """Start each invocation in cash; execute only original scheduled dates.

    treasury_hold retries at later weekly signals until its first successful
    entry, then holds the purchased units without rebalancing. Rejected fixed
    orders do not persist; each retry is planned at its own signal close.
    Failures preserve partial records and expose no complete metrics.
    """
    result = dict(ledger=[], positions=[], orders=[], fills=[], diagnostics=[],
                  stale_valuations=[], failure=None)
    current_day = None
    try:
        _amount(initial_cash, 'initial_cash', positive=True)
        _amount(unit_step, 'unit_step', positive=True)
        if not isinstance(cost, Decimal) or not cost.is_finite() or not ZERO <= cost < 1:
            raise ValueError('invalid cost')
        if arm not in ('rotation', 'all_industries', 'treasury_hold'):
            raise ValueError('unknown arm')
        if not days or any(type(d) is not date for d in days) or days != sorted(set(days)):
            raise ValueError('days must be nonempty sorted unique dates')
        if not {'signal_date', 'execute_date'} <= set(schedule.columns):
            raise ValueError('invalid schedule')
        rows = schedule.sort('signal_date').to_dicts()
        if len({r['signal_date'] for r in rows}) != len(rows):
            raise ValueError('duplicate signal date')
        relevant = []
        for r in rows:
            s, e = r['signal_date'], r['execute_date']
            if type(s) is not date or type(e) is not date or s >= e:
                raise ValueError('invalid schedule dates')
            if days[0] <= e <= days[-1]:
                relevant.append(r)
        if len({r['execute_date'] for r in relevant}) != len(relevant):
            raise ValueError('duplicate execution date')
        predecessors = [r for r in relevant if r['signal_date'] < days[0]]
        if len(predecessors) > 1:
            raise ValueError('multiple initial predecessor signals')
        signals = {r['signal_date']: r['execute_date'] for r in relevant}
        book = Book(predecessors[0]['signal_date'] if predecessors else days[0],
                    initial_cash, {}, {}, {}, (), {}, ())
        cache, classifications, pending = {}, {}, {}
        active_target, entered, treasury_code = {}, False, None
        timeline = sorted(set(days) | {r['signal_date'] for r in predecessors}
                          | {r['execute_date'] for r in relevant})
        day_index = {d: i for i, d in enumerate(days)}

        def successor(d):
            nxt = next_date.get(d)
            if type(nxt) is not date or nxt <= d:
                raise ValueError(f'calendar_unavailable: next_date[{d}]')
            return nxt

        for day in timeline:
            current_day = day
            if day not in day_index and day not in signals:
                cancelled = pending.pop(day, ())
                result['diagnostics'].append(dict(date=day, execute_date=day,
                    reason='calendar_execution_cancelled',
                    order_ids=[o.order_id for o in cancelled]))
                continue
            index = day_index.get(day, -1)
            observations = market.get(day, {})
            prices, tradable = _observations(observations)
            for code, row in observations.items():
                if row.get('asset_type') is not None:
                    classifications[code] = (row['asset_type'], row.get('group_id'))
            for code, qty in book.shares.items():
                if qty <= ZERO:
                    continue
                row = observations.get(code, {})
                if row.get('terminated_unsettled', False):
                    raise ValueError(f'terminated_unsettled: {code}')
                if row.get('observed', False) and code not in prices:
                    raise ValueError(f'invalid_observed_held_price: {code}')
            for code, price in prices.items():
                cache[code] = (price, day, index)
            marks = {code: item[0] for code, item in cache.items()}
            book = apply_events(book, [], day)
            # Validate holdings before attempting any trade, including disposal.
            mark_nav(book, marks)
            if day in pending:
                settlement = successor(day)
                book, fills = fill_weighted_orders(book, pending.pop(day), prices,
                    tradable, cost, day, settlement, unit_step)
                result['fills'].extend(fills)
                rejected = [f for f in fills if f['status'] != 'filled']
                result['diagnostics'].extend(dict(date=day, reason='execution_rejected',
                    order_id=f['order_id'], detail=f['reason']) for f in rejected)
                if arm == 'treasury_hold' and any(f['status'] == 'filled' for f in fills):
                    entered = True
            if day in signals:
                execute = signals[day]
                successor(day)
                if execute in day_index:
                    successor(execute)  # Required even on the terminal close.
                if day not in targets:
                    raise ValueError(f'missing_target: {day}')
                if arm == 'treasury_hold':
                    positive = [c for c, w in targets[day].items() if w > ZERO]
                    if len(positive) != 1 or targets[day][positive[0]] != 1:
                        raise ValueError('treasury_hold requires one full fixed target')
                    if treasury_code is not None and positive[0] != treasury_code:
                        raise ValueError('treasury_hold target changed')
                    treasury_code = positive[0]
                if arm == 'treasury_hold' and entered:
                    orders, diagnostics = (), []
                else:
                    active_target = dict(targets[day])
                    orders, diagnostics = plan_weighted_orders(book, active_target, marks,
                        tradable, cost, day, execute, unit_step, account_id=account_id)
                result['orders'].extend(asdict(o) for o in orders)
                result['diagnostics'].extend(dict(date=day, **r) for r in diagnostics)
                pending[execute] = orders
            nav = mark_nav(book, marks)
            if day in day_index:
                exposure = {'equity': ZERO, 'treasury': ZERO, 'unclassified': ZERO}
                groups = {}
                for code, qty in sorted(book.shares.items()):
                    if qty <= ZERO:
                        continue
                    p, as_of, observed_index = cache[code]
                    asset_type, group = classifications.get(code, ('unclassified', None))
                    bucket = asset_type if asset_type in ('equity', 'treasury') else 'unclassified'
                    value = qty * p
                    exposure[bucket] += value
                    if group is not None:
                        groups[group] = groups.get(group, ZERO) + value / nav
                    record = dict(date=day, ts_code=code, units=qty,
                        sellable=book.sellable.get(code, ZERO), price=p, price_as_of=as_of,
                        stale_days=max(0, index-observed_index), value=value,
                        asset_type=asset_type, group_id=group)
                    result['positions'].append(record)
                    if as_of != day:
                        result['stale_valuations'].append(record.copy())
                    if bucket == 'unclassified':
                        result['diagnostics'].append(dict(date=day, ts_code=code,
                            reason='unclassified_held_asset'))
                target_exposure = {'equity': ZERO, 'treasury': ZERO, 'unclassified': ZERO}
                for code, weight in active_target.items():
                    asset_type = classifications.get(code, ('unclassified', None))[0]
                    key = asset_type if asset_type in ('equity', 'treasury') else 'unclassified'
                    target_exposure[key] += weight
                result['ledger'].append(dict(date=day, cash=book.cash, nav=nav,
                    target_weights=dict(active_target), target_equity=target_exposure['equity'],
                    target_treasury=target_exposure['treasury'],
                    target_unclassified=target_exposure['unclassified'],
                    actual_equity=exposure['equity']/nav, actual_treasury=exposure['treasury']/nav,
                    actual_unclassified=exposure['unclassified']/nav, actual_groups=groups,
                    actual_cash=book.cash/nav))
        return _strings(result)
    except (ValueError, ArithmeticError) as exc:
        result['failure'] = dict(date=current_day, reason=str(exc), status='incomplete_account')
        return _strings(result)
