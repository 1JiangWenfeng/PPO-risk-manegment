from datetime import date,timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory
from cvar_portfolio.etf_rotation.vol_only import build_vol_targets

CFG={'vol_window':60,'annual_vol_target':.10}


def fixture():
    days=[date(2021,1,1)+timedelta(days=i) for i in range(70)]
    rows=[]
    for c,r in [('a',.02),('b',.01)]:
        price=1.
        for i,d in enumerate(days):
            price*=1+(r if i%2 else -r)
            rows.append(dict(trade_date=d,ts_code=c,unit_price=price))
    return days,pl.DataFrame(rows)


def test_scales_only_original_candidates_and_preserves_relative_weights():
    days,p=fixture(); history=PriceHistory(p,days); day=days[61]
    base={day:{'a':D('.4'),'b':D('.3'),'bond':D('.3')}}
    target,detail=build_vol_targets(base,history,'bond',CFG); w=target[day]
    assert set(w)=={'a','b','bond'}
    assert float(w['a']/w['b'])==pytest.approx(4/3)
    assert sum(w.values())<=1 and w['bond']>D('.3')
    assert detail[0]['equity_cap']*detail[0]['basket_vol']==pytest.approx(.10)


def test_future_prices_and_future_base_targets_cannot_change_past():
    days,p=fixture(); cut=days[61]; base={cut:{'a':D('.5'),'b':D('.5')}}
    a=build_vol_targets(base,PriceHistory(p,days),'bond',CFG)
    altered=p.with_columns(pl.when(pl.col('trade_date')>cut).then(pl.col('unit_price')*90).otherwise(pl.col('unit_price')).alias('unit_price'))
    b=build_vol_targets({**base,days[65]:{'b':D(1)}},PriceHistory(altered,days),'bond',CFG)
    assert a[0][cut]==b[0][cut] and a[1][0]==b[1][0]


def test_gap_causes_explicit_defense_not_compressed_return():
    days,p=fixture(); p=p.filter(~((pl.col('trade_date')==days[40])&(pl.col('ts_code')=='a')))
    target,detail=build_vol_targets({days[61]:{'a':D(1)}},PriceHistory(p,days),'bond',CFG)
    assert target[days[61]]['bond']==1 and target[days[61]]['a']==0
    assert detail[0]['vol_status']=='incomplete_60_day_window_defensive'


def test_no_equity_stays_in_treasury_and_settings_cannot_drift():
    day=date(2021,1,1)
    result,_=build_vol_targets({day:{'bond':D(1)}},None,'bond',CFG)
    assert result[day]=={'bond':D(1)}
    with pytest.raises(ValueError):
        build_vol_targets({},None,'bond',dict(CFG,annual_vol_target=.2))
