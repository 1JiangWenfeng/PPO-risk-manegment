"""离线核验官方国债历史；通过仅代表数值接续，不认证历史可得性或交易准入。"""
from __future__ import annotations

import json
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd


def load_unique_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8-sig'), object_pairs_hook=unique)


def normalize_history(payload):
    """CFZS=财富；02=1–3年。时间戳先转上海日期，禁止同日覆盖。"""
    if payload.get('dqcName', {}).get('02') != '1-3年' or payload.get('dqcList') != ['02']:
        raise ValueError('unexpected maturity')
    points = payload.get('CFZS_02')
    if not isinstance(points, dict) or not points:
        raise ValueError('missing wealth series')
    if any(not str(key).isdigit() for key in points):
        raise ValueError('invalid millisecond timestamp')
    values = list(points.values())
    if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError('invalid index level')
    dates = pd.to_datetime([int(key) for key in points], unit='ms', utc=True).tz_convert('Asia/Shanghai')
    result = pd.DataFrame({'date': dates.strftime('%Y%m%d').astype(int), 'close': values}).sort_values('date')
    if result.date.duplicated().any():
        raise ValueError('duplicate local date')
    return result.reset_index(drop=True)


def _dates(values):
    raw = pd.Series(list(values), dtype='object').astype(str)
    if raw.empty or not raw.str.fullmatch(r'\d{8}').all():
        raise ValueError('empty or invalid dates')
    pd.to_datetime(raw, format='%Y%m%d', errors='raise')
    dates = raw.astype('int64')
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError('dates must be unique and ordered')
    return dates.tolist()


def reconcile_history(history, reference, observed_dates, cutoff):
    """全量重叠容差固定1e-8点；只按指定观察日取点，先对齐价格再算收益。"""
    _dates([cutoff])
    for frame in (history, reference):
        _dates(frame['date'])
        if not np.isfinite(frame['close']).all() or (frame['close'] <= 0).any():
            raise ValueError('invalid index levels')
    calendar = _dates(observed_dates)
    if max(calendar) > cutoff or reference.date.max() > cutoff:
        raise ValueError('reference/calendar exceeds frozen cutoff')
    overlap = reference.merge(history, on='date', suffixes=('_reference', '_official'), how='left', validate='one_to_one')
    if overlap.close_official.isna().any():
        raise ValueError('missing reference dates')
    difference = (overlap.close_reference - overlap.close_official).abs()
    if (difference > 1e-8).any():
        raise ValueError('overlap mismatch; automatic rescaling prohibited')
    accepted = history.loc[history.date <= cutoff].copy()
    future = history.loc[history.date > cutoff].copy()
    aligned = pd.DataFrame({'date': calendar}).merge(accepted, how='left', on='date', validate='one_to_one')
    if aligned.close.isna().any():
        raise ValueError('missing calendar dates; filling prohibited')
    aligned['return'] = aligned.close.pct_change(fill_method=None)
    in_range = accepted.loc[accepted.date.between(reference.date.min(), reference.date.max())]
    report = {
        'status': 'numeric_history_reconciled',
        'cutoff': cutoff,
        'source_rows': len(history),
        'source_start': int(history.date.min()), 'source_end': int(history.date.max()),
        'accepted_rows': len(accepted), 'quarantined_future_rows': len(future),
        'overlap_rows': len(overlap), 'overlap_max_abs_difference': float(difference.max()),
        'overlap_tolerance_index_points': 1e-8,
        'earlier_than_reference_rows': int((accepted.date < reference.date.min()).sum()),
        'official_extra_dates_in_reference_range': in_range.loc[~in_range.date.isin(reference.date), 'date'].tolist(),
        'aligned_rows': len(aligned), 'aligned_missing_rows': 0,
        'aligned_start': int(aligned.date.min()), 'aligned_end': int(aligned.date.max()),
        'first_252_observed_returns_date': int(aligned.date.iloc[252]) if len(aligned) >= 253 else None,
        'calendar_certification': 'observed_stock_dates_only',
        'historical_vintage_certified': False,
        'tradable_security': False,
        'accepted_for_real_execution': False,
    }
    return accepted, aligned, future, report
