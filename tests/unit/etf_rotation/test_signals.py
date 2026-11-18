from datetime import date, timedelta, datetime
from zoneinfo import ZoneInfo
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.signals import equal_return, score_window, industry_returns, score_industries
from cvar_portfolio.etf_rotation.protocol import TABLE_SCHEMAS
from cvar_portfolio.etf_rotation.data import CALENDAR_SCHEMA
from cvar_portfolio.etf_rotation.universe import SCHEMA


def fixture():
    days = [date(2020,1,1)+timedelta(days=i) for i in range(4)]
    cal = pl.DataFrame([dict(trade_date=d, known_at=datetime(2019,1,1,tzinfo=ZoneInfo('Asia/Shanghai')),source_sha256='x') for d in days],schema=CALENDAR_SCHEMA)
    rows=[]; members=[]
    for i,d in enumerate(days):
        for code in ('a','b','new'):
            rows.append(dict(trade_date=d,ts_code=code,group_id='g',asset_type='industry',unit_price=100*(1+i*.1) if code!='new' else 100*(10**i),amount_cny=2e7,quote_known_at=datetime.combine(d,datetime.min.time(),tzinfo=ZoneInfo('Asia/Shanghai')),return_valid=True,observed=True,tradable=True))
            members.append(dict(date=d,ts_code=code,group_id='h' if code=='a' and i>=1 else 'g',asset_type='industry',history_count=252,amount20=2e7,vol60=.1,member_eligible=code!='new' or i>=1,proxy_eligible=True,reason='eligible'))
    return pl.DataFrame(rows,schema=TABLE_SCHEMAS['admitted']),pl.DataFrame(members,schema=SCHEMA),cal,days


def test_equal_return_no_renormalization():
    assert equal_return(('a','b'),{'a':100,'b':100},{'a':110,'b':90,'new':10000}) == pytest.approx(0)
    assert equal_return(('a','b'),{'a':100,'b':100},{'a':110}) is None
    with pytest.raises(ValueError): equal_return(('a','a'),{}, {})
    assert equal_return((),{}, {}) is None
    assert equal_return(('a',),{'a':0},{'a':1}) is None


def test_window():
    x=[.01,.02]*30
    got=score_window(x)
    assert got['return60']==pytest.approx(np.prod(1+np.array(x))-1)
    assert got['vol60']==pytest.approx(np.std(x,ddof=1))
    assert got['valid']
    assert not score_window(x[:59])['valid']
    assert not score_window([0.0]*60)['valid']
    assert not score_window(x[:59]+[None])['valid']
    assert not score_window(x[:59]+[-1])['valid']
    assert score_window([-.01,-.02]*30)['score']<0


def test_prior_members_and_industry_change():
    panel,eligible,cal,days=fixture()
    returns,audit=industry_returns(panel,eligible,cal)
    day=returns.filter((pl.col('date')==days[1]) & (pl.col('group_id')=='g')).row(0,named=True)
    assert day['daily_return']==pytest.approx(.1)
    members=audit.filter((pl.col('return_date')==days[1]) & (pl.col('group_id')=='g'))
    assert set(members['code'])=={'a','b'}
    assert members['weight'].sum()==pytest.approx(1)
    assert set(audit.filter((pl.col('return_date')==days[2]) & (pl.col('group_id')=='h'))['code'])=={'a'}


def test_missing_member_and_recovered_return_are_invalid():
    panel,eligible,cal,days=fixture()
    panel=panel.filter(~((pl.col('trade_date')==days[1]) & (pl.col('ts_code')=='b')))
    returns,audit=industry_returns(panel,eligible,cal)
    assert returns.filter((pl.col('date')==days[1]) & (pl.col('group_id')=='g'))['daily_return'][0] is None
    assert audit.filter((pl.col('return_date')==days[1]) & (pl.col('code')=='b')).height==1
    panel,eligible,cal,days=fixture()
    panel=panel.with_columns(pl.when((pl.col('trade_date')==days[1]) & (pl.col('ts_code')=='b')).then(False).otherwise(pl.col('return_valid')).alias('return_valid'))
    assert industry_returns(panel,eligible,cal)[0].filter((pl.col('date')==days[1]) & (pl.col('group_id')=='g'))['daily_return'][0] is None


def test_scoring_keeps_calendar_holes():
    _,_,cal,days=fixture()
    returns=pl.DataFrame({'date':[days[0],days[2],days[3]],'group_id':['g']*3,'daily_return':[.01,.02,.03]})
    scored=score_industries(returns,cal)
    assert scored.height==4
    assert not scored['valid'].any()
    assert scored.filter(pl.col('date')==days[1])['reason'][0]=='insufficient_history'


def test_full_calendar_window_and_gap_cannot_compress():
    panel,eligible,cal,days=fixture()
    days=[date(2020,1,1)+timedelta(days=i) for i in range(62)]
    cal=pl.DataFrame([dict(trade_date=d,known_at=datetime(2019,1,1,tzinfo=ZoneInfo('Asia/Shanghai')),source_sha256='x') for d in days],schema=CALENDAR_SCHEMA)
    x=[.01,.02]*31
    returns=pl.DataFrame({'date':days,'group_id':['g']*62,'daily_return':x})
    scored=score_industries(returns,cal)
    assert scored['valid'][58] is False
    assert scored['valid'][59] is True
    assert scored['return60'][59]==pytest.approx(np.prod(1+np.array(x[:60]))-1)
    assert scored['vol60'][59]==pytest.approx(np.std(x[:60],ddof=1))
    broken=returns.filter(pl.col('date')!=days[30])
    assert not score_industries(broken,cal)['valid'].any()


def test_prior_calendar_day_not_previous_available_membership():
    panel,eligible,cal,days=fixture()
    eligible=eligible.filter(pl.col('date')!=days[1])
    returns,audit=industry_returns(panel,eligible,cal)
    assert returns.filter(pl.col('date')==days[2])['daily_return'].null_count()==2
    assert audit.filter(pl.col('return_date')==days[2]).height==0


def test_prefix_is_unchanged_by_future_membership_and_prices():
    panel,eligible,cal,days=fixture()
    old=industry_returns(panel,eligible,cal)[0].filter(pl.col('date')<=days[1])
    panel=panel.with_columns(pl.when(pl.col('trade_date')>days[1]).then(9999.).otherwise(pl.col('unit_price')).alias('unit_price'))
    eligible=eligible.with_columns(pl.when(pl.col('date')>days[1]).then(pl.lit('future_group')).otherwise(pl.col('group_id')).alias('group_id'))
    new=industry_returns(panel,eligible,cal)[0].filter(pl.col('date')<=days[1])
    assert old.equals(new)


def test_future_group_does_not_create_historical_scores():
    _,_,cal,days=fixture()
    old=pl.DataFrame({'date':days[:2],'group_id':['g']*2,'daily_return':[.01,.02]})
    new=pl.concat([old,pl.DataFrame({'date':days[2:],'group_id':['future']*2,'daily_return':[.02,.03]})])
    a=score_industries(old,cal).filter(pl.col('date')<=days[1])
    b=score_industries(new,cal).filter(pl.col('date')<=days[1])
    assert a.equals(b)


def test_invalid_keys_are_rejected():
    panel,eligible,cal,_=fixture()
    with pytest.raises(ValueError,match='duplicate'):
        industry_returns(panel,pl.concat([eligible,eligible.head(1)]),cal)
    with pytest.raises(ValueError,match='calendar'):
        industry_returns(panel,eligible,pl.concat([cal,cal.head(1)]))
