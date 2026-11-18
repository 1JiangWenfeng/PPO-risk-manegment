"""前日固定成员合成行业收益；完整交易日历上的60日动量评分。"""
import math

import numpy as np
import polars as pl

from .data import CALENDAR_SCHEMA
from .evidence import time
from .protocol import validate_table
from .universe import SCHEMA as ELIGIBLE_SCHEMA

RETURN_SCHEMA = {'date': pl.Date, 'group_id': pl.String, 'daily_return': pl.Float64,
                 'valid': pl.Boolean, 'reason': pl.String}
AUDIT_SCHEMA = {'member_date': pl.Date, 'return_date': pl.Date, 'group_id': pl.String,
                'code': pl.String, 'weight': pl.Float64, 'valid': pl.Boolean,
                'reason': pl.String}
SCORE_SCHEMA = {'date': pl.Date, 'group_id': pl.String, 'return60': pl.Float64,
                'vol60': pl.Float64, 'score': pl.Float64, 'valid': pl.Boolean,
                'reason': pl.String}


def equal_return(members: tuple[str, ...], previous: dict, current: dict) -> float | None:
    """任何预定成员缺价均使整组无效，不按幸存成员重新分配权重。"""
    if not members:
        return None
    if len(set(members)) != len(members):
        raise ValueError('duplicate ETF member')
    if any(c not in previous or c not in current for c in members):
        return None
    p = np.asarray([previous[c] for c in members], dtype=float)
    q = np.asarray([current[c] for c in members], dtype=float)
    if not np.isfinite(p).all() or not np.isfinite(q).all() or min(p.min(), q.min()) <= 0:
        return None
    value = float(np.mean(q / p - 1))
    return value if math.isfinite(value) else None


def score_window(returns: list[float | None]) -> dict:
    """只看末60个日历位置，负动量保留评分，正动量筛选交由配置层。"""
    x = np.asarray(returns[-60:], dtype=float)
    empty = dict(return60=None, vol60=None, score=None, valid=False)
    if len(x) != 60:
        return dict(empty, reason='insufficient_history')
    if not np.isfinite(x).all() or np.any(x <= -1):
        return dict(empty, reason='invalid_daily_return')
    with np.errstate(over='ignore', invalid='ignore'):
        total = float(np.expm1(np.log1p(x).sum()))
        vol = float(x.std(ddof=1))
    if not math.isfinite(total) or not math.isfinite(vol):
        return dict(empty, reason='non_finite_window')
    # Identical observations have zero volatility even if floating summation
    # introduces roundoff in numpy's mean/subtraction.
    if vol <= 0 or np.all(x == x[0]):
        return dict(return60=total, vol60=0.0, score=None, valid=False, reason='zero_volatility')
    score = total / vol
    if not math.isfinite(score):
        return dict(empty, reason='non_finite_window')
    return dict(return60=total, vol60=vol, score=score, valid=True, reason='valid')


def _calendar(calendar):
    if any(calendar.schema.get(k) != v for k, v in CALENDAR_SCHEMA.items()):
        raise ValueError('invalid calendar schema')
    if calendar['trade_date'].null_count() or calendar['trade_date'].is_duplicated().any():
        raise ValueError('invalid calendar dates')
    return sorted(calendar['trade_date'].to_list())


def _keys(frame, keys, days):
    if any(frame[k].null_count() for k in keys) or frame.select(keys).is_duplicated().any():
        raise ValueError('invalid or duplicate identity key')
    day_set = set(days)
    if any(d not in day_set for d in frame[keys[0]]):
        raise ValueError('date outside calendar')


def industry_returns(panel: pl.DataFrame, eligible: pl.DataFrame,
                     calendar: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """T02 admitted(trade_date) + T03 eligibility(date)，输出行业链与成员审计。

    收益日d只使用日历d-1的member_eligible行业成员；当日分类变更不
    改写该区间归属。恢复的累计估值不当作单日收益，也不前向填充缺价。
    """
    validate_table(panel, 'admitted')
    if any(eligible.schema.get(k) != v for k, v in ELIGIBLE_SCHEMA.items()):
        raise ValueError('invalid eligibility schema')
    days = _calendar(calendar)
    _keys(panel, ['trade_date', 'ts_code'], days)
    _keys(eligible, ['date', 'ts_code'], days)
    quotes = {(r['trade_date'], r['ts_code']): r for r in panel.to_dicts()}
    members = {}
    groups = {}
    for row in eligible.to_dicts():
        if row['asset_type'] != 'industry' or not row['group_id']:
            continue
        groups[row['group_id']] = min(groups.get(row['group_id'], row['date']), row['date'])
        if row['member_eligible'] is True:
            members.setdefault((row['date'], row['group_id']), []).append(row['ts_code'])
    published = {r['trade_date']: r['known_at'] for r in calendar.to_dicts()}

    def price(d, code, require_return):
        row = quotes.get((d, code))
        cutoff = time(f'{d}T18:00:00+08:00')
        if published[d] is None or time(published[d]) > cutoff:
            return None, 'unpublished_calendar'
        if row is None:
            return None, 'missing_price'
        known = row['quote_known_at']
        if known is None or time(known) > cutoff or time(known).date() != d:
            return None, 'quote_not_available'
        value = row['unit_price']
        if row['observed'] is not True or value is None or not math.isfinite(value) or value <= 0:
            return None, 'invalid_or_missing_price'
        if require_return and row['return_valid'] is not True:
            return None, 'invalid_daily_return'
        return value, 'valid'

    output, audit = [], []
    for i, d in enumerate(days):
        prior = days[i-1] if i else None
        for group in sorted(g for g, first in groups.items() if first <= d):
            codes = tuple(sorted(members.get((prior, group), [])))
            p, q = {}, {}
            for code in codes:
                before, reason_p = price(prior, code, False)
                after, reason_q = price(d, code, True)
                p[code], q[code] = before, after
                valid = reason_p == reason_q == 'valid'
                audit.append(dict(member_date=prior, return_date=d, group_id=group,
                    code=code, weight=1 / len(codes), valid=valid,
                    reason='valid' if valid else ';'.join(r for r in (reason_p, reason_q) if r != 'valid')))
            value = equal_return(codes, p, q)
            reason = ('no_previous_day' if prior is None else 'no_members') if not codes else (
                'valid' if value is not None else 'invalid_member_return')
            output.append(dict(date=d, group_id=group, daily_return=value,
                               valid=value is not None, reason=reason))
    return (pl.DataFrame(output, schema=RETURN_SCHEMA),
            pl.DataFrame(audit, schema=AUDIT_SCHEMA))


def score_industries(returns: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    """为每组逐交易日输出评分，缺失行保留为窗口内None。"""
    days = _calendar(calendar)
    for column, dtype in {'date': pl.Date, 'group_id': pl.String, 'daily_return': pl.Float64}.items():
        if returns.schema.get(column) != dtype:
            raise ValueError('invalid industry returns schema')
    _keys(returns, ['date', 'group_id'], days)
    rows = {(r['date'], r['group_id']): r for r in returns.to_dicts()}
    output = []
    for group in sorted(returns['group_id'].unique().to_list()):
        history = []
        first = returns.filter(pl.col('group_id') == group)['date'].min()
        for d in days:
            if d < first:
                continue
            row = rows.get((d, group))
            history.append(row['daily_return'] if row and row.get('valid', True) is True else None)
            output.append(dict(date=d, group_id=group, **score_window(history)))
    return pl.DataFrame(output, schema=SCORE_SCHEMA)
