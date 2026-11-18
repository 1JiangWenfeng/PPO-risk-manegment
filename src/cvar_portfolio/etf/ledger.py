"""Decimal quantities, cash and causal corporate actions for the ETF proxy.

Events use ``event_id/type/ts_code/effective_date/known_at/status``. Status must
be ``verified`` and known_at must be timezone aware. Dividend record/ex/pay
events share a globally unique ``distribution_id``; ex additionally supplies a
Decimal ``amount_per_share``. Splits supply a positive Decimal ``ratio``.

Call apply_events(book, [], day) before daily execution to mature quantities.
Apply splits/ex/payment before execution; apply dividend_record AFTER that
day's closing fills. A Book contains no pending orders: execution receives
split evidence separately in rules[code]['corporate_actions'] to cancel them.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

from .contracts import EvidenceMissing, IncompleteAccount, InvalidData


ZERO = Decimal('0')
MARKET_TIMEZONE = timezone(timedelta(hours=8), 'Asia/Shanghai')


def _date(value, field):
    if type(value) is not date:
        raise InvalidData(f'{field} must be a date, not a datetime')
    return value


def _amount(value, field, *, positive=False):
    if not isinstance(value, Decimal) or not value.is_finite():
        raise InvalidData(f'{field} must be a finite Decimal')
    if value < ZERO or (positive and value == ZERO):
        raise InvalidData(f'{field} must be {"positive" if positive else "nonnegative"}')
    return value


def _identity(value, field):
    if not isinstance(value, str) or not value.strip():
        raise InvalidData(f'{field} must be a nonempty string')
    return value


def _available_at(value, day, as_of=None):
    """Exact optional information time, otherwise a Chinese daily boundary.

    This is daily evidence availability, not an intraday exchange timestamp.
    Adapters remain responsible for certified availability at signal close.
    """
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise EvidenceMissing('known_at must be a timezone-aware datetime')
    if as_of is not None:
        if not isinstance(as_of, datetime) or as_of.tzinfo is None or as_of.utcoffset() is None:
            raise EvidenceMissing('as_of must be a timezone-aware datetime')
        if as_of.astimezone(MARKET_TIMEZONE).date() != day:
            raise EvidenceMissing('as_of must correspond to the Chinese application date')
        boundary = as_of
    else:
        boundary = datetime.combine(day, time.max, tzinfo=MARKET_TIMEZONE)
    if value > boundary:
        raise EvidenceMissing('known_at is after the information boundary')


@dataclass(frozen=True)
class Book:
    date: date
    cash: Decimal
    shares: dict[str, Decimal]
    sellable: dict[str, Decimal]
    receivables: dict[str, Decimal]
    applied_events: tuple[str, ...]
    entitlements: dict[str, Decimal]
    unsettled: tuple[dict, ...]

    def __post_init__(self):
        _date(self.date, 'book.date')
        _amount(self.cash, 'cash')
        for name in ('shares', 'sellable', 'receivables', 'entitlements'):
            values = getattr(self, name)
            if not isinstance(values, dict):
                raise InvalidData(f'{name} must be a dict')
            for key, value in values.items():
                _identity(key, name)
                _amount(value, f'{name}[{key}]')
            object.__setattr__(self, name, deepcopy(values))
        if not isinstance(self.applied_events, tuple):
            raise InvalidData('applied_events must contain unique event ids')
        for event_id in self.applied_events:
            _identity(event_id, 'event_id')
        if len(set(self.applied_events)) != len(self.applied_events):
            raise InvalidData('applied_events must contain unique event ids')
        if not isinstance(self.unsettled, tuple):
            raise InvalidData('unsettled must be a tuple')
        pending = {}
        for entry in self.unsettled:
            if not isinstance(entry, dict) or not {'ts_code', 'quantity', 'settlement_date'} <= entry.keys():
                raise InvalidData('unsettled requires ts_code/quantity/settlement_date')
            code = _identity(entry['ts_code'], 'ts_code')
            _amount(entry['quantity'], 'unsettled.quantity', positive=True)
            _date(entry['settlement_date'], 'settlement_date')
            pending[code] = pending.get(code, ZERO) + entry['quantity']
        object.__setattr__(self, 'unsettled', deepcopy(self.unsettled))
        for code in set(self.sellable) | set(pending):
            if self.sellable.get(code, ZERO) + pending.get(code, ZERO) > self.shares.get(code, ZERO):
                raise InvalidData('sellable plus unsettled exceeds held quantity')


def _event_schema(event):
    if not isinstance(event, dict):
        raise InvalidData('event must be a dict')
    required = {'event_id', 'type', 'ts_code', 'effective_date', 'known_at', 'status'}
    if not required <= event.keys():
        raise EvidenceMissing('event requires event_id/type/ts_code/effective_date/known_at/status')
    _identity(event['event_id'], 'event_id')
    _identity(event['ts_code'], 'ts_code')
    _date(event['effective_date'], 'effective_date')
    kind = event['type']
    if kind not in ('dividend_record', 'dividend_ex', 'dividend_pay', 'split'):
        raise InvalidData(f'unsupported corporate action type: {kind}')
    if kind == 'split':
        _amount(event.get('ratio'), 'split.ratio', positive=True)
    else:
        _identity(event.get('distribution_id'), 'distribution_id')
        if kind == 'dividend_ex':
            _amount(event.get('amount_per_share'), 'amount_per_share')


def _verified_event(event, day, as_of=None):
    _event_schema(event)
    if event['status'] != 'verified':
        raise EvidenceMissing('corporate action is not verified')
    _available_at(event['known_at'], day, as_of if as_of is not None else event.get('application_as_of'))


def apply_events(book: Book, events: list[dict], day: date) -> Book:
    """Return a new snapshot; unknown or missed due events stop the account.

    Future scheduled events are not applied. Repeated applied event ids are
    idempotent. Conflicting duplicate ids in a batch are invalid. Event order
    within the batch is caller supplied, allowing explicit close phases.
    """
    _date(day, 'day')
    if day < book.date:
        raise InvalidData('cannot move an account backwards')
    if not isinstance(events, list):
        raise InvalidData('events must be a list')
    unique = {}
    for action in events:
        _event_schema(action)
        event_id = action['event_id']
        if event_id in unique and action != unique[event_id]:
            raise InvalidData('conflicting duplicate event id')
        unique[event_id] = action
    # Revalidate even externally mutated nested dictionaries before copying.
    before = replace(book)
    cash = before.cash
    shares, sellable = before.shares, before.sellable
    entitlements, receivables = before.entitlements, before.receivables
    applied = list(before.applied_events)
    pending = []
    for entry in before.unsettled:
        if entry['settlement_date'] <= day:
            code = entry['ts_code']
            sellable[code] = sellable.get(code, ZERO) + entry['quantity']
        else:
            pending.append(entry)
    for event_id, action in unique.items():
        if event_id in applied or action['effective_date'] > day:
            continue
        _verified_event(action, day)
        if action['effective_date'] < day:
            raise IncompleteAccount(f'missed corporate action: {event_id}')
        code, kind = action['ts_code'], action['type']
        if kind == 'split':
            ratio = action['ratio']
            if code in shares:
                shares[code] *= ratio
            if code in sellable:
                sellable[code] *= ratio
            for entry in pending:
                if entry['ts_code'] == code:
                    entry['quantity'] *= ratio
        else:
            key = action['distribution_id']
            if kind == 'dividend_record':
                if key in entitlements:
                    raise IncompleteAccount(f'duplicate entitlement snapshot: {key}')
                entitlements[key] = shares.get(code, ZERO)
            elif kind == 'dividend_ex':
                if key not in entitlements:
                    raise IncompleteAccount(f'missing entitlement snapshot: {key}')
                if key in receivables:
                    raise IncompleteAccount(f'duplicate receivable: {key}')
                receivables[key] = entitlements[key] * action['amount_per_share']
            else:
                if key not in receivables:
                    raise IncompleteAccount(f'missing receivable: {key}')
                cash += receivables.pop(key)
        applied.append(event_id)
    return Book(day, cash, shares, sellable, receivables, tuple(applied), entitlements, tuple(pending))


def mark_nav(book: Book, quotes: dict[str, Decimal]) -> Decimal:
    """Raw-price NAV, including receivables exactly once; no price filling."""
    checked = replace(book)
    value = checked.cash + sum(checked.receivables.values(), ZERO)
    for code, quantity in checked.shares.items():
        if quantity == ZERO:
            continue
        try:
            price = _amount(quotes.get(code), f'quote[{code}]', positive=True)
        except (InvalidData, AttributeError) as exc:
            raise IncompleteAccount(f'missing or invalid valuation price: {code}') from exc
        value += quantity * price
    return value
