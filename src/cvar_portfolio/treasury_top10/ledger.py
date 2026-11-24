"""Independent long-only treasury accounts in 100-CNY face units."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
import math

import numpy as np

from .data import Market
from .panel import TOP

FEE = 0.0005
INITIAL = 1_000_000.0
TOL = 1e-8


@dataclass
class Account:
    cash: float = INITIAL
    holdings: dict[int, float] = field(default_factory=dict)
    orders: list[dict] = field(default_factory=list)
    flows: list[dict] = field(default_factory=list)
    redeemed: set[str] = field(default_factory=set)


def _contract_cash(market, account, i):
    active = {market.issues[c]: (c, units) for c, units in account.holdings.items()}
    events = sorted(market.events.get(i, ()), key=lambda e: (e.kind == "principal",
                                                             e.nominal_day, e.issue))
    for event in events:
        if event.kind == "principal":
            account.redeemed.add(event.issue)
        if event.issue not in active:
            continue
        c, units = active[event.issue]
        credited = units * event.amount
        account.cash += credited
        account.flows.append(dict(date=market.dates[i], nominal_date=event.nominal_day,
                                  issue_key=event.issue, code=market.codes[c], units=units,
                                  kind=event.kind, per100=event.amount, cash=credited,
                                  date_status=event.date_status,
                                  settlement_verified=event.settlement_verified))
        if event.kind == "principal":
            del account.holdings[c]


def _order_price(market, account, i, c):
    day = np.datetime64(market.dates[i])
    if market.issues[c] in account.redeemed or market.maturity[c] <= day:
        return None, "matured"
    if not np.isnat(market.delisted[c]) and market.delisted[c] <= day:
        return None, "delisted"
    price = market.traded[i, c]
    if not np.isfinite(price):
        return None, "no_trade_quote"
    return float(price), "eligible"


def _execute(market, account, i, signal, targets):
    SELL, BUY = "sell", "buy"
    orders = []
    for c in sorted(set(account.holdings) | set(targets), key=market.codes.__getitem__):
        difference = targets.get(c, 0.0) - account.holdings.get(c, 0.0)
        if abs(difference) > TOL:
            orders.append((BUY if difference > 0 else SELL, c, abs(difference)))
    orders.sort(key=lambda r: r[0] == BUY)
    priced = [(side, c, request, *_order_price(market, account, i, c))
              for side, c, request in orders]
    sale_proceeds = math.fsum(units * px * (1 - FEE)
                              for side, _, units, px, _ in priced
                              if side == SELL and px is not None)
    demand = math.fsum(units * px * (1 + FEE)
                       for side, _, units, px, _ in priced if side == BUY and px is not None)
    scale = min(1.0, (account.cash + sale_proceeds) / demand) if demand else 1.0
    for side, c, request, price, reason in priced:
        filled = fee = gross = 0.0
        if price is not None:
            filled = request if side == SELL else request * scale
            gross = filled * price
            fee = gross * FEE
            old = account.holdings.get(c, 0.0)
            if side == SELL:
                account.cash += gross - fee
                remaining = old - filled
                if remaining > TOL:
                    account.holdings[c] = remaining
                else:
                    del account.holdings[c]
            elif filled > 0:
                account.cash -= gross + fee
                account.holdings[c] = old + filled
            reason = ("filled" if filled >= request else
                      "cash_scaled" if filled > 0 else "cash_unavailable")
        account.orders.append(dict(signal_date=market.dates[signal], date=market.dates[i],
                                   code=market.codes[c], issue_key=market.issues[c],
                                   side=side, requested_units=request, filled_units=filled,
                                   trade_dirty=price, gross=gross, fee=fee, status=reason))
    if account.cash < -TOL:
        raise ArithmeticError("account overdrew cash")
    if len(account.holdings) != len({market.issues[c] for c in account.holdings}):
        raise ArithmeticError("portfolio holds the same issue across markets")
    account.cash = max(account.cash, 0.0)


def _target(market, account, wanted, last_mark, slots):
    held = {market.issues[c]: c for c in account.holdings}
    nav = account.cash + math.fsum(u * last_mark[c] for c, u in account.holdings.items())
    if not np.isfinite(nav) or nav <= 0:
        raise ArithmeticError("invalid account value for sizing")
    if slots < 1 or len(wanted) > slots or len(wanted) != len({market.issues[c] for c in wanted}):
        raise ValueError("invalid ranked issue list")
    result = {}
    no_mark = 0
    for c in wanted:
        c = held.get(market.issues[c], c)
        if np.isfinite(last_mark[c]):
            result[c] = (nav / slots) / last_mark[c]
        else:
            no_mark += 1
    return result, no_mark


def run_account(market: Market, selection: dict, signals: tuple[int, ...],
                start: date, end: date, *, slots_by_signal: dict[int, int] | None = None
                ) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    account = Account()
    last_mark = np.full(len(market.codes), np.nan)
    last_duration = last_mark.copy()
    marked = np.full(len(market.codes), -1, dtype=int)
    signals = set(signals)
    pending = None
    nav_rows = []
    positions = []
    for i, day in enumerate(market.dates):
        if day > end:
            break
        mark = market.marks[i]
        mark_valid = np.isfinite(mark)
        duration_valid = np.isfinite(market.duration[i])
        _contract_cash(market, account, i)
        before = len(account.orders)
        targets_missing_mark = None
        if pending is not None:
            signal, targets, targets_missing_mark = pending
            _execute(market, account, i, signal, targets)
            pending = None
        if i in signals:
            # Sizing uses valuations dated strictly before the decision, not execution prices.
            slots = TOP if slots_by_signal is None else slots_by_signal[i]
            pending = (i, *_target(market, account, selection.get(i, ()), last_mark, slots))
        last_mark[mark_valid] = mark[mark_valid]
        marked[mark_valid] = i
        last_duration[duration_valid] = market.duration[i, duration_valid]
        if day < start:
            continue
        amounts = []
        for c, units in account.holdings.items():
            value = units * last_mark[c]
            if not np.isfinite(value):
                raise ArithmeticError("holding cannot be valued")
            duration = last_duration[c]
            amounts.append((value, duration, i - marked[c]))
            positions.append(dict(date=day, code=market.codes[c], issue_key=market.issues[c],
                                  units=units, mark_dirty=last_mark[c], value=value,
                                  mark_age=int(i - marked[c]),
                                  duration=float(duration) if np.isfinite(duration) else None,
                                  maturity=market.maturity[c].item()))
        total = account.cash + math.fsum(v for v, _, _ in amounts)
        gross = sum(r["gross"] for r in account.orders[before:])
        fees = sum(r["fee"] for r in account.orders[before:])
        nav_rows.append(dict(date=day, cash=account.cash, nav=total, positions=len(amounts),
                             stale_positions=sum(age > 0 for _, _, age in amounts),
                             overdue_positions=sum(market.maturity[c] <= np.datetime64(day)
                                                   for c in account.holdings),
                             duration=math.fsum(v * d for v, d, _ in amounts if np.isfinite(d)) / total,
                             missing_duration_value=math.fsum(v for v, d, _ in amounts
                                                              if not np.isfinite(d)),
                             gross=gross, fees=fees, targets_missing_mark=targets_missing_mark))
    return nav_rows, account.orders, account.flows, positions


def verify_book(nav, orders, flows, positions):
    """Reconcile from booked events and positions, independent of the execution state."""
    signed_cash = defaultdict(list)
    unit_changes = defaultdict(Counter)
    units_by_day = defaultdict(dict)
    totals = defaultdict(list)
    for order in orders:
        day, code = order["date"], order["code"]
        side = 1 if order["side"] == "buy" else -1
        units = order["filled_units"]
        if units < 0 or units - order["requested_units"] > TOL:
            raise ArithmeticError(f"invalid fill quantity on {day}: {code}")
        if units and (not order["trade_dirty"] or
                      abs(units * order["trade_dirty"] - order["gross"]) > TOL):
            raise ArithmeticError(f"fill does not match trade price on {day}: {code}")
        signed_cash[day].append(-side * order["gross"] - order["fee"])
        unit_changes[day][code] += side * units
    credited = set()
    for flow in flows:
        day, code = flow["date"], flow["code"]
        key = (flow["issue_key"], flow["nominal_date"], flow["kind"])
        if key in credited or abs(flow["units"] * flow["per100"] - flow["cash"]) > TOL:
            raise ArithmeticError(f"invalid duplicate or amount in cashflow {key}")
        credited.add(key)
        signed_cash[day].append(flow["cash"])
        if flow["kind"] == "principal":
            unit_changes[day][code] -= flow["units"]
    for position in positions:
        day, code = position["date"], position["code"]
        units_by_day[day][code] = position["units"]
        totals[day].append(position["units"] * position["mark_dirty"])
    cash = INITIAL
    carried = Counter()
    max_cash = max_nav = max_units = 0.0
    for row in nav:
        day = row["date"]
        cash += math.fsum(signed_cash[day])
        max_cash = max(max_cash, abs(row["cash"] - cash))
        max_nav = max(max_nav, abs(row["nav"] - cash - math.fsum(totals[day])))
        for code, change in unit_changes[day].items():
            carried[code] += change
        expected = units_by_day[day]
        for code in carried.keys() | expected.keys():
            max_units = max(max_units, abs(carried[code] - expected.get(code, 0.0)))
    if max(max_cash, max_nav, max_units) > 1e-6:
        raise ArithmeticError(f"account failed reconciliation: {max_cash}, {max_nav}, {max_units}")
    return dict(max_cash_error=max_cash, max_nav_error=max_nav, max_unit_error=max_units)
