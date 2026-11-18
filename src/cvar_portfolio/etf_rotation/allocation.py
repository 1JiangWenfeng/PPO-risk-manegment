"""Deterministic proxy selection and signal-date allocation, without price access."""
import math
from datetime import date

import polars as pl

from .universe import SCHEMA as ELIGIBLE_SCHEMA
from .signals import SCORE_SCHEMA

TARGET_SCHEMA = {'signal_date': pl.Date, 'execute_date': pl.Date, 'arm': pl.String,
                 'ts_code': pl.String, 'weight': pl.Float64}
DIAGNOSTIC_SCHEMA = {'signal_date': pl.Date, 'execute_date': pl.Date, 'arm': pl.String,
                     'group_id': pl.String, 'ts_code': pl.String, 'reason': pl.String,
                     'raw_weight': pl.Float64, 'weight': pl.Float64}


def _finite(value):
    return value is not None and math.isfinite(value)


def _validate(frame, schema, keys):
    if any(frame.schema.get(k) != v for k, v in schema.items()):
        raise ValueError('invalid allocation input schema')
    if any(frame[k].null_count() for k in keys) or frame.select(keys).is_duplicated().any():
        raise ValueError('invalid or duplicate allocation key')


def choose_proxies(eligible: pl.DataFrame, day: date) -> pl.DataFrame:
    """One industry proxy per group, using its own eligible volatility."""
    _validate(eligible, ELIGIBLE_SCHEMA, ['date', 'ts_code'])
    rows = [r for r in eligible.to_dicts() if r['date'] == day
            and r['asset_type'] == 'industry' and r['group_id']
            and r['proxy_eligible'] is True and _finite(r['vol60']) and r['vol60'] > 0
            and _finite(r['amount20']) and r['amount20'] >= 0]
    rows.sort(key=lambda r: (r['group_id'], -r['amount20'], r['ts_code']))
    chosen = {}
    for row in rows:
        chosen.setdefault(row['group_id'], row)
    return pl.DataFrame(list(chosen.values()), schema=ELIGIBLE_SCHEMA)


def capped_inverse_vol(vols: dict[str, float], equity: float, cap: float = .5) -> dict[str, float]:
    """Water filling preserves the equity budget while capping each group."""
    if not math.isfinite(equity) or not math.isfinite(cap) or cap <= 0 or equity < 0:
        raise ValueError('invalid budget')
    if any(not _finite(v) or v <= 0 for v in vols.values()):
        raise ValueError('invalid volatility')
    if equity > len(vols) * cap:
        raise ValueError('infeasible cap')
    active, result, remaining = dict(sorted(vols.items())), {}, equity
    while active:
        scale = min(active.values())
        inv = {c: scale/v for c, v in active.items()}
        total = math.fsum(inv.values())
        proposed = {c: remaining*x/total for c, x in inv.items()}
        over = [c for c, w in proposed.items() if w > cap]
        if not over:
            result.update(proposed)
            break
        for c in over:
            result[c] = cap
            remaining -= cap
            del active[c]
    return result


def _allocate(scores, proxies, treasury_code, arm):
    if arm not in {'rotation', 'all_industries', 'treasury_hold'}:
        raise ValueError('unknown allocation arm')
    if not isinstance(treasury_code, str) or not treasury_code:
        raise ValueError('missing treasury code')
    _validate(scores, SCORE_SCHEMA, ['date', 'group_id'])
    _validate(proxies, ELIGIBLE_SCHEMA, ['date', 'ts_code'])
    days = set(scores['date'].to_list()) | set(proxies['date'].to_list())
    if len(days) > 1:
        raise ValueError('target_weights requires one signal date')
    if proxies['group_id'].is_duplicated().any():
        raise ValueError('duplicate proxy group')
    proxy = {r['group_id']: r for r in proxies.to_dicts()}
    if treasury_code in proxies['ts_code'].to_list():
        raise ValueError('treasury cannot be an industry proxy')
    diagnostics, candidates = [], []
    for row in scores.sort(['score', 'group_id'], descending=[True, False], nulls_last=True).to_dicts():
        group, p = row['group_id'], proxy.get(row['group_id'])
        reason = 'selected'
        if arm == 'treasury_hold': reason = 'treasury_hold'
        elif row['valid'] is not True or not all(_finite(row[k]) for k in ('score', 'return60', 'vol60')) or row['vol60'] <= 0:
            reason = 'invalid_score:' + (row['reason'] or 'invalid')
        elif p is None or p['proxy_eligible'] is not True or not _finite(p['vol60']) or p['vol60'] <= 0:
            reason = 'no_eligible_proxy'
        elif arm == 'rotation' and row['return60'] <= 0: reason = 'non_positive_momentum'
        elif arm == 'rotation' and len(candidates) >= 3: reason = 'rank_beyond_top3'
        item = dict(group_id=group, ts_code=p['ts_code'] if p else None,
                    reason=reason, raw_weight=0., weight=0.)
        diagnostics.append(item)
        if reason == 'selected': candidates.append((p, item))
    weights = {}
    if candidates:
        if arm == 'all_industries':
            weights = {p['ts_code']: 1/len(candidates) for p, _ in candidates}
            raw = weights
        else:
            equity = len(candidates)/3
            vols = {p['ts_code']: p['vol60'] for p, _ in candidates}
            scale = min(vols.values())
            inverse = {c: scale/v for c, v in vols.items()}
            total = math.fsum(inverse.values())
            raw = {c: equity*v/total for c, v in inverse.items()}
            weights = capped_inverse_vol(vols, equity)
        for p, item in candidates:
            item.update(raw_weight=raw[p['ts_code']], weight=weights[p['ts_code']])
    weights[treasury_code] = max(0., 1 - math.fsum(weights.values()))
    return weights, diagnostics


def target_weights(scores: pl.DataFrame, proxies: pl.DataFrame, treasury_code: str,
                   arm: str) -> dict[str, float]:
    """Single-day targets; use build_targets for retained allocation diagnostics."""
    return _allocate(scores, proxies, treasury_code, arm)[0]


def build_targets(scores: pl.DataFrame, eligible: pl.DataFrame, schedule: pl.DataFrame,
                  treasury_code: str, arm: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Rebuild each target from that signal day's rows, never carry dropped groups."""
    _validate(scores, SCORE_SCHEMA, ['date', 'group_id'])
    _validate(eligible, ELIGIBLE_SCHEMA, ['date', 'ts_code'])
    _validate(schedule, {'signal_date': pl.Date, 'execute_date': pl.Date}, ['signal_date'])
    if schedule['execute_date'].null_count() or schedule.filter(pl.col('execute_date') <= pl.col('signal_date')).height:
        raise ValueError('execution must follow signal date')
    targets, diagnostics = [], []
    for row in schedule.sort('signal_date').to_dicts():
        day = row['signal_date']
        proxies = choose_proxies(eligible, day)
        weights, detail = _allocate(scores.filter(pl.col('date') == day), proxies, treasury_code, arm)
        base = dict(signal_date=day, execute_date=row['execute_date'], arm=arm)
        targets.extend(dict(base, ts_code=c, weight=w) for c, w in sorted(weights.items()))
        diagnostics.extend(dict(base, **item) for item in detail)
    return (pl.DataFrame(targets, schema=TARGET_SCHEMA),
            pl.DataFrame(diagnostics, schema=DIAGNOSTIC_SCHEMA))
