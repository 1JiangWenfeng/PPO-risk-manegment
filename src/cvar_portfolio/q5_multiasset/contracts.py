"""Frozen protocol and shared, defensively copied research inputs."""
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json

import numpy as np

from cvar_portfolio.etf.artifacts import fingerprint
from .streaming_storage import readonly_mapping, copy_metadata


_CONFIG = Path(__file__).resolve().parents[3] / 'configs/q5-stock-bond-gold.json'
_CONFIG_FINGERPRINT = '38e64148cdcd40d64426b5aa5274130ad17d8a0f237ba4eff799349e38bfc8a1'
_CLASSES = {'stock', 'treasury', 'gold', 'calibration'}


class ResearchError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_config(cfg: dict) -> dict:
    """Reject protocol drift, including nested fields and source identities.

    The checked-in JSON remains the sole parameter table. Its canonical digest
    pins this approved protocol even if the JSON itself was accidentally edited.
    """
    expected = json.loads(_CONFIG.read_text(encoding='utf-8'))
    if fingerprint(expected) != _CONFIG_FINGERPRINT:
        raise ResearchError('CONFIG', 'frozen config file fingerprint changed')

    def check(actual, reference, key):
        if isinstance(reference, dict):
            if not isinstance(actual, dict):
                raise ResearchError('CONFIG', f'{key}: expected object')
            for name in sorted(actual.keys() | reference.keys()):
                path = f'{key}.{name}' if key else name
                if name not in actual or name not in reference:
                    raise ResearchError('CONFIG', f'{path}: missing or unknown field')
                check(actual[name], reference[name], path)
        elif (type(actual) is not type(reference) and
              not (type(actual) in (int, float) and type(reference) in (int, float))) or actual != reference:
            raise ResearchError('CONFIG', f'{key}: frozen protocol value changed')

    check(cfg, expected, '')
    return deepcopy(cfg)


def _require(condition, message):
    if not condition:
        raise ResearchError('CONTRACT', message)


def _array(instance, name, shape=None, finite=True, dtype=float):
    try:
        raw = np.asarray(getattr(instance, name))
        value = (raw if raw.dtype == np.dtype(dtype) and readonly_mapping(raw)
                 else np.array(raw, dtype=dtype, copy=True))
    except (ValueError, TypeError, OverflowError) as error:
        raise ResearchError('CONTRACT', f'{name}: invalid array values') from error
    if dtype is bool:
        _require(raw.dtype == np.bool_, f'{name}: expected boolean values')
    _require(shape is None or value.shape == shape, f'{name}: incompatible shape')
    _require(not finite or np.isfinite(value).all(), f'{name}: nonfinite values')
    value.setflags(write=False)
    object.__setattr__(instance, name, value)
    return value


def _dates(instance, name='dates'):
    raw = np.asarray(getattr(instance, name))
    _require(raw.ndim == 1 and np.issubdtype(raw.dtype, np.integer), f'{name}: integer YYYYMMDD required')
    values = _array(instance, name, dtype=np.int64)
    _require(np.all(np.diff(values) > 0), f'{name}: dates must increase strictly')
    try:
        for value in values:
            _date(int(value))
    except (ValueError, OverflowError) as error:
        raise ResearchError('CONTRACT', f'{name}: invalid YYYYMMDD') from error
    return values


def _date(value):
    _require(type(value) in (int, np.int64, np.int32) and len(str(value)) == 8,
             'date: integer YYYYMMDD required')
    try:
        return datetime.strptime(str(value), '%Y%m%d')
    except ValueError as error:
        raise ResearchError('CONTRACT', 'date: invalid YYYYMMDD') from error


def _codes(instance, canonical=False):
    codes = tuple(instance.codes)
    _require(all(isinstance(c, str) and c for c in codes) and len(set(codes)) == len(codes),
             'codes: unique nonempty strings required')
    _require(not canonical or codes == tuple(sorted(codes)), 'codes: canonical sorted order required')
    object.__setattr__(instance, 'codes', codes)
    return len(codes)


def _classes(instance, n, trading=False):
    classes = tuple(instance.classes)
    _require(len(classes) == n and set(classes) <= _CLASSES, 'classes: incompatible asset classes')
    _require(not trading or 'calibration' not in classes, 'calibration cannot enter a trading mapping')
    object.__setattr__(instance, 'classes', classes)


def _probabilities(value, bounded=False):
    _require(value.size > 0 and (value >= 0).all() and abs(value.sum() - 1.) <= 1e-10,
             'probabilities: nonnegative normalized weights required')
    if bounded:
        _require((value >= .5 / 252 - 1e-12).all() and (value <= 4. / 252 + 1e-12).all(),
                 'probabilities: uniform floor or scenario cap violated')


@dataclass(frozen=True)
class MarketPanel:
    dates: np.ndarray
    codes: tuple[str, ...]
    classes: tuple[str, ...]
    prices: np.ndarray
    can_buy: np.ndarray
    can_sell: np.ndarray
    metadata: dict

    def __post_init__(self):
        n, t = _codes(self, canonical=True), len(_dates(self))
        _classes(self, n)
        prices = _array(self, 'prices', (t, n), finite=False)
        _require((np.isnan(prices) | (np.isfinite(prices) & (prices > 0))).all(),
                 'prices: positive research prices or explicit missing values required')
        _array(self, 'can_buy', (t, n), dtype=bool)
        _array(self, 'can_sell', (t, n), dtype=bool)
        object.__setattr__(self, 'metadata', copy_metadata(self.metadata))


@dataclass(frozen=True)
class SignalPanel:
    dates: np.ndarray
    codes: tuple[str, ...]
    raw_scores: np.ndarray
    ema_scores: np.ndarray
    risk_eligible: np.ndarray
    ranks: np.ndarray
    q5: np.ndarray

    def __post_init__(self):
        shape = (len(_dates(self)), _codes(self, canonical=True))
        for name in ('raw_scores', 'ema_scores', 'ranks'):
            _array(self, name, shape, finite=False)
        _array(self, 'risk_eligible', shape, dtype=bool)
        q5 = _array(self, 'q5', shape)
        _require((q5 >= 0).all() and (q5.sum(axis=1) <= 1 + 1e-10).all(), 'q5: invalid weights')


@dataclass(frozen=True)
class MembershipPanel:
    """Account-only Q5 membership; complete score evidence remains on disk."""
    dates: np.ndarray
    codes: tuple[str, ...]
    q5: np.ndarray

    def __post_init__(self):
        shape = (len(_dates(self)), _codes(self, canonical=True))
        q5 = _array(self, 'q5', shape)
        _require((q5 >= 0).all() and (q5.sum(axis=1) <= 1 + 1e-10).all(), 'q5: invalid weights')


@dataclass(frozen=True)
class RiskWindow:
    start_dates: np.ndarray
    end_dates: np.ndarray
    codes: tuple[str, ...]
    returns: np.ndarray
    probabilities: np.ndarray

    def __post_init__(self):
        starts, ends = _dates(self, 'start_dates'), _dates(self, 'end_dates')
        _require(starts.shape == ends.shape == (252,) and (starts < ends).all(),
                 'risk window: 252 ordered complete intervals required')
        _require(np.array_equal(starts[1:], ends[:-1]), 'risk window: nonadjacent endpoints')
        _array(self, 'returns', (252, _codes(self)))
        _probabilities(_array(self, 'probabilities', (252,)), bounded=True)


@dataclass(frozen=True)
class AllocationProblem:
    codes: tuple[str, ...]
    classes: tuple[str, ...]
    base: np.ndarray
    mapping: np.ndarray
    fixed: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scenarios: np.ndarray
    probabilities: np.ndarray
    equity_cap: float
    single_cap: float
    budget: float | None
    active_categories: tuple[bool, bool, bool]

    def __post_init__(self):
        # Preserve semantic asset order: columns of scenarios/mapping use it.
        n = _codes(self)
        _classes(self, n, trading=True)
        base = _array(self, 'base', (3,))
        mapping = _array(self, 'mapping', (n, 3))
        fixed = _array(self, 'fixed', (n,))
        lower, upper = (_array(self, name, (n,)) for name in ('lower', 'upper'))
        _require((base >= 0).all() and (mapping >= 0).all() and (fixed >= 0).all(),
                 'allocation: negative base, mapping or fixed weights')
        _require((lower >= 0).all() and (lower <= upper).all() and (upper <= 1).all(),
                 'allocation: inconsistent bounds')
        _require(not np.any((fixed > 0) & np.any(mapping != 0, axis=1)),
                 'allocation: fixed holdings duplicated inside mapping')
        r = _array(self, 'scenarios')
        _require(r.ndim == 2 and r.shape[1] == n, 'scenarios: incompatible shape')
        _probabilities(_array(self, 'probabilities', (r.shape[0],)))
        _require(all(np.isfinite(v) and 0 <= v <= 1 for v in (self.equity_cap, self.single_cap)),
                 'allocation: invalid stock caps')
        _require(self.budget is None or (np.isfinite(self.budget) and self.budget >= 0), 'budget: invalid')
        _require(len(self.active_categories) == 3 and all(type(v) is bool for v in self.active_categories),
                 'active_categories: three booleans required')
        object.__setattr__(self, 'active_categories', tuple(self.active_categories))


@dataclass(frozen=True)
class AllocationResult:
    codes: tuple[str, ...]
    weights: np.ndarray
    category_weights: np.ndarray
    cash: float
    diagnostics: dict

    def __post_init__(self):
        weights = _array(self, 'weights', (_codes(self),))
        categories = _array(self, 'category_weights', (3,))
        _require((weights >= -2e-6).all() and (categories >= -2e-6).all() and
                 np.isfinite(self.cash) and self.cash >= -2e-6 and
                 abs(weights.sum() + self.cash - 1) <= 2e-6,
                 'allocation result: invalid funded weights')
        object.__setattr__(self, 'diagnostics', deepcopy(self.diagnostics))


@dataclass(frozen=True)
class AccountState:
    date: int
    units: dict[str, float]
    cash: float
    previous_nav: float

    def __post_init__(self):
        _date(self.date)
        _require(all(isinstance(k, str) and k and np.isfinite(v) and v >= 0 for k, v in self.units.items()),
                 'units: nonnegative finite quantities required')
        _require(np.isfinite(self.cash) and self.cash >= -1e-8 and
                 np.isfinite(self.previous_nav) and self.previous_nav > 0, 'account: invalid cash or NAV')
        object.__setattr__(self, 'units', deepcopy(self.units))


@dataclass(frozen=True)
class FrozenOrder:
    signal_date: int
    execution_date: int
    delta: dict[str, float]
    origin: str
    risk_ref: str
    active_cash_target: float

    def __post_init__(self):
        _date(self.signal_date)
        _date(self.execution_date)
        _require(self.execution_date > self.signal_date, 'execution_date must follow signal_date')
        _require(all(isinstance(k, str) and k and np.isfinite(v) for k, v in self.delta.items()),
                 'delta: finite signed frozen quantities required')
        _require(np.isfinite(self.active_cash_target) and 0 <= self.active_cash_target <= 1,
                 'active_cash_target: invalid')
        object.__setattr__(self, 'delta', deepcopy(self.delta))


@dataclass(frozen=True)
class FillResult:
    state: AccountState
    fills: tuple[dict, ...]
    orders: tuple[dict, ...]
    ledger: dict

    def __post_init__(self):
        _require(isinstance(self.state, AccountState), 'state: AccountState required')
        for name in ('fills', 'orders'):
            object.__setattr__(self, name, tuple(deepcopy(getattr(self, name))))
        object.__setattr__(self, 'ledger', deepcopy(self.ledger))
