"""完整交易日历上的因果 SMA 趋势；每个窗口独立锚定净值为 1。"""
from itertools import combinations

import numpy as np
import polars as pl

from .signals import RETURN_SCHEMA, _calendar, _keys


PERIODS = (5, 10, 20, 60)
NUMERIC_COLUMNS = ('order_raw', 'gap_raw', 'direction_raw',
                   *(f'ma{n}' for n in PERIODS),
                   *(f'prev_ma{n}' for n in PERIODS))
TREND_SCHEMA = {'date': pl.Date, 'group_id': pl.String,
                **{name: pl.Float64 for name in NUMERIC_COLUMNS},
                'valid': pl.Boolean, 'reason': pl.String}


def trend_window(history: list[float | None]) -> dict | None:
    """末60个日历收益生成61个净值点；前一日均线也只用此窗口。"""
    r = np.asarray(history[-60:], dtype=float)
    if len(r) != 60 or not np.isfinite(r).all() or np.any(r <= -1):
        return None
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        prices = np.r_[1., np.cumprod(1 + r)]
        now = {n: float(prices[-n:].mean()) for n in PERIODS}
        previous = {n: float(prices[-n-1:-1].mean()) for n in PERIODS}
        if not all(np.isfinite(v) and v > 0 for v in (*now.values(), *previous.values())):
            return None
        out = {f'ma{n}': now[n] for n in PERIODS}
        out.update({f'prev_ma{n}': previous[n] for n in PERIODS})
        out.update(
            order_raw=float(sum(np.sign(now[a] - now[b]) for a, b in combinations(PERIODS, 2))),
            gap_raw=float(np.mean([now[a] / now[b] - 1 for a, b in zip(PERIODS[:-1], PERIODS[1:])])),
            direction_raw=float(sum(np.sign(now[n] - previous[n]) for n in PERIODS)))
    return out if all(np.isfinite(v) for v in out.values()) else None


def build_trend_features(returns: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    """从行业首次出现起保留所有日历位置；缺失或无效收益不压缩时间。"""
    days = _calendar(calendar)
    if any(returns.schema.get(k) != v for k, v in RETURN_SCHEMA.items()):
        raise ValueError('invalid industry returns schema')
    _keys(returns, ['date', 'group_id'], days)
    groups = {}
    for row in returns.to_dicts():
        groups.setdefault(row['group_id'], {})[row['date']] = row
    output = []
    for group, rows in sorted(groups.items()):
        first = min(rows)
        history = []
        for day in days:
            if day < first:
                continue
            row = rows.get(day)
            history.append(row['daily_return'] if row and row['valid'] is True else None)
            # Retain only the window, including invalid calendar positions.
            history = history[-60:]
            features = trend_window(history)
            if features is not None:
                reason = 'valid'
            elif len(history) < 60:
                reason = 'insufficient_history'
            else:
                window = np.asarray(history, dtype=float)
                reason = ('invalid_window' if not np.isfinite(window).all() or np.any(window <= -1)
                          else 'nonfinite_feature')
            output.append(dict(date=day, group_id=group,
                               **(features if features is not None else dict.fromkeys(NUMERIC_COLUMNS)),
                               valid=features is not None, reason=reason))
    return pl.DataFrame(output, schema=TREND_SCHEMA)
