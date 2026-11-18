"""Declared deterministic, bounded fixture; never accepts source market files.

Artificial market calendar, 12 distinct indices, two 80-session history blocks,
20 scoring sessions. Scale overrides are ONLY for generated technical smoke runs.
"""
from copy import deepcopy
from datetime import date, datetime, time, timedelta, timezone
import math
import polars as pl
from .evidence import ACCOUNT_REQUIREMENTS

GENERATOR = 'etf.synthetic/v1'
TZ = timezone(timedelta(hours=8))


def fixture(config):
    cfg = deepcopy(config)
    cfg.update(mode='synthetic', input_kind='synthetic')
    cfg['models'].update(max_rounds=5, earlystop_rounds=2, min_data_in_leaf=2)
    cfg['proposed']['split_edges']['values'].update(minimum_fit_days=2,
        minimum_fit_rows=20, minimum_earlystop_days=2, minimum_earlystop_rows=20)
    blocks = [[start+timedelta(days=i) for i in range(n)] for start,n in
              [(date(2020,1,2),80),(date(2020,7,2),80),(date(2021,1,4),20)]]
    days = sorted({date(2016,1,1),date(2017,1,1),date(2019,12,31),
                   date(2020,12,31),date(2021,12,31),date(2022,1,3),
                   date(2022,12,31),date(2023,1,3),date(2023,12,31),
                   date(2024,1,2),date(2026,9,30)} | {date(y,7,1) for y in (2021,2022,2023)} | {d for b in blocks for d in b})
    rows, entries = [], []
    for j in range(12):
        code = f'{510000+j:06}.SH'
        for requirement in ACCOUNT_REQUIREMENTS:
            entries.append(dict(ts_code=code,requirement=requirement,
                effective_from=date(2016,1,1),effective_to=date(2026,10,1),
                known_at=datetime(2015,1,1,tzinfo=TZ),status='verified',
                source_ref=GENERATOR, value={'classification':'ETF|equity|CN_A',
                  'index_id':f'synthetic-index-{j}'}.get(requirement,'synthetic-contract'),
                algorithm='price_times_factor' if requirement=='adjustment' else None))
        for k,day in enumerate([d for b in blocks for d in b]):
            price = 5+j*.4 + k*(j+1)*.0007 + .1*math.sin(k*.21+j*.37)
            rows.append(dict(trade_date=day, ts_code=code, open=price,
                high=price*1.01, low=price*.99, close=price, adj_factor=1.,
                volume_lots=100000., amount_cny=20_000_000.+j*100000.+k*1000.,
                quote_available_at=datetime.combine(day,time(15),TZ),
                signal_as_of=datetime.combine(day,time(18),TZ)))
    return cfg, days, pl.DataFrame(rows), pl.DataFrame(entries), dict(
        kind='generated_fixture',generator=GENERATOR,
        scope='one-development-version-2020; 20 synthetic evaluation sessions',
        universe_overrides={'min_returns':60}, versions=[2020],
        evaluation_dates=[d.isoformat() for d in blocks[-1]],
        timing_contract={'execution':'15:00:00+08:00','signal':'18:00:00+08:00'})
