"""逐日因果准入：真实观测累计计数，窗口保持完整交易日位置。"""
import math

import numpy as np
import polars as pl

from .protocol import validate_protocol, validate_table
from .data import CALENDAR_SCHEMA
from .evidence import time

SCHEMA = {'date': pl.Date, 'ts_code': pl.String, 'group_id': pl.String,
          'asset_type': pl.String, 'history_count': pl.Int64,
          'amount20': pl.Float64, 'vol60': pl.Float64,
          'member_eligible': pl.Boolean, 'proxy_eligible': pl.Boolean,
          'reason': pl.String}


def _positive(value):
    return value is not None and math.isfinite(value) and value > 0


def window_stats(prices: list[float | None], amounts: list[float | None]) -> dict:
    """截至当日的独立参考核心；缺失端点和零金额分别处理。"""
    if len(prices) != len(amounts):
        raise ValueError('prices and amounts must share calendar positions')
    history = sum(_positive(value) for value in prices)
    recent_amounts = amounts[-20:]
    amount = (float(np.mean(recent_amounts)) if len(recent_amounts) == 20 and
              all(v is not None and math.isfinite(v) and v >= 0 for v in recent_amounts)
              else None)
    recent_prices = prices[-61:]
    vol = None
    if len(recent_prices) == 61 and all(_positive(v) for v in recent_prices):
        values = np.asarray(recent_prices, dtype=float)
        value = float(np.std(values[1:] / values[:-1] - 1, ddof=1))
        if math.isfinite(value) and value > 0:
            vol = value
    return {'history_count': history, 'amount20': amount, 'vol60': vol}


def eligibility(panel: pl.DataFrame, calendar: pl.DataFrame, config: dict) -> pl.DataFrame:
    """接收T02 admitted表。仅当日行提供身份，不跨日填充分类或交易资格。

    从证券首次出现日起输出完整日历；缺行/退市后不推断当日身份。
    return_valid表示单日收益资格，不能代替有效收盘价格观测计数。
    """
    validate_protocol(config)
    validate_table(panel, 'admitted')
    if any(calendar.schema.get(k) != v for k, v in CALENDAR_SCHEMA.items()):
        raise ValueError('invalid calendar schema')
    if calendar['trade_date'].null_count() or calendar['trade_date'].is_duplicated().any():
        raise ValueError('invalid calendar dates')
    days = sorted(calendar['trade_date'].to_list())
    day_set = set(days)
    if any(d not in day_set for d in panel['trade_date']):
        raise ValueError('panel date outside calendar')
    cal = {r['trade_date']: r for r in calendar.to_dicts()}
    output = []
    for (code,), frame in panel.partition_by('ts_code', as_dict=True).items():
        rows = {r['trade_date']: r for r in frame.to_dicts()}
        first = min(rows)
        prices, amounts = [], []
        for d in days:
            if d < first:
                continue
            row = rows.get(d)
            cutoff = time(f'{d}T{config["signal_time"]}')
            published = cal[d]['known_at'] is not None and time(cal[d]['known_at']) <= cutoff
            known = (row is not None and row['quote_known_at'] is not None
                     and time(row['quote_known_at']) <= cutoff
                     and time(row['quote_known_at']).date() == d)
            observed = known and row['observed'] is True
            price = row['unit_price'] if observed and _positive(row['unit_price']) else None
            # Unpublished dates cannot supply an available observation at this cutoff.
            prices.append(price if published else None)
            amounts.append(row['amount_cny'] if observed and published else None)
            stats = window_stats(prices, amounts)
            reasons = []
            if not published: reasons.append('unpublished_calendar')
            if row is None: reasons.append('missing_observation_or_identity')
            elif not known: reasons.append('quote_not_available')
            if row is not None and (not row['group_id'] or row['asset_type'] not in ('industry', 'treasury')):
                reasons.append('unknown_identity')
            if price is None: reasons.append('invalid_or_missing_price')
            if row is not None and row['tradable'] is not True: reasons.append('not_tradable')
            if stats['history_count'] < config['history_observations']: reasons.append('insufficient_history')
            if stats['amount20'] is None: reasons.append('incomplete_amount20')
            elif stats['amount20'] < config['min_amount_cny']: reasons.append('low_amount20')
            member = not reasons
            if stats['vol60'] is None: reasons.append('invalid_vol60')
            output.append(dict(date=d, ts_code=code,
                group_id=row['group_id'] if row else None,
                asset_type=row['asset_type'] if row else None,
                **stats, member_eligible=member,
                proxy_eligible=member and stats['vol60'] is not None,
                reason=';'.join(reasons) if reasons else 'eligible'))
    return pl.DataFrame(output, schema=SCHEMA).sort(['date', 'ts_code'])
