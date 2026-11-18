"""Deterministic artificial 420-business-day fixture; never financial evidence."""
from datetime import date, timedelta
from decimal import Decimal
import numpy as np
import polars as pl
from .data import CALENDAR_SCHEMA, admit_panel
from .evidence import REQUIREMENTS, time
from .protocol import TABLE_SCHEMAS


def synthetic_prices(n, code_index):
    day=np.arange(n,dtype=float)
    ret=.0003+.002*np.sin(day/7+code_index)
    return 100*np.exp(np.cumsum(np.log1p(ret)))


def synthetic_inputs(config: dict) -> dict:
    days=[]; d=date(2019,1,1)
    while len(days)<430:
        if d.weekday()<5: days.append(d)
        d+=timedelta(days=1)
    known=time('2018-12-01T18:00:00+08:00')
    calendar=pl.DataFrame([dict(trade_date=d,known_at=known,source_sha256='synthetic-calendar',
        revision_id='synthetic-v1',coverage_start=date(2018,12,31),coverage_end=days[-1]+timedelta(days=6)) for d in days],
        schema=dict(CALENDAR_SCHEMA,revision_id=pl.String,coverage_start=pl.Date,coverage_end=pl.Date))
    records=[]; quotes=[]
    for i,code in enumerate([f'SYN{j}' for j in range(8)]+['SYNT']):
        asset='treasury' if i==8 else 'industry'; group='treasury' if i==8 else f'g{i//2}'
        payloads={'identity':dict(asset_type=asset),'industry':dict(group_id=group),
            'listing':dict(listed=True),'termination':dict(terminated=False),
            'amount_unit':dict(unit='CNY'),'total_return':dict(algorithm='close_factor_ratio'),
            'availability':dict(quote_known_at={str(d):f'{d}T17:00:00+08:00' for d in days[:420]}),
            'calendar':dict(synthetic=True),'delisted_coverage':dict(synthetic=True)}
        for kind in REQUIREMENTS+('calendar',):
            records.append(dict(kind=kind,ts_code=code,effective_from='2018-01-01',effective_to='2030-12-31',
                published_at=str(known),collected_at=str(known),source='synthetic only',sha256='synthetic-'+kind,
                status='verified',payload=payloads[kind],synthetic=True))
        for d,p in zip(days[:420],synthetic_prices(420,i)):
            quotes.append(dict(trade_date=d,ts_code=code,close=float(p),adj_factor=1.,amount_cny=20000000.+i*1000,
                volume_lots=10000.,source_path='synthetic',source_sha256='synthetic-'+code))
    quote_frame=pl.DataFrame(quotes,schema=TABLE_SCHEMAS['quotes'])
    daily=calendar.select(list(CALENDAR_SCHEMA)).filter(pl.col('trade_date')<=days[419])
    panel,exclusions=admit_panel(quote_frame,records,daily,config)
    market={}
    for r in panel.to_dicts():
        market.setdefault(r['trade_date'],{})[r['ts_code']]=dict(price=Decimal(str(r['unit_price'])),
            observed=True,valid=True,tradable=True,asset_type='equity' if r['asset_type']=='industry' else r['asset_type'],group_id=r['group_id'])
    return dict(panel=panel,evidence=records,calendar=calendar,market=market,
        next_date=dict(zip(days[:-1],days[1:])),exclusions=exclusions,quotes=quote_frame,
        demonstration_scope=[str(days[315]),str(days[419])],synthetic=True)
