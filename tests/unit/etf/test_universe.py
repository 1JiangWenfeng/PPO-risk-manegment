from datetime import date
from cvar_portfolio.etf.universe import representative_step

def test_initial_representative_tie():
    rows = [dict(ts_code='B', index_id='IDX', avg_amt_20=20e6), dict(ts_code='A', index_id='IDX', avg_amt_20=20e6)]
    selected, state = representative_step(rows, {}, weekly_check=True, signal_date=date(2021,1,4), previous_market_date=date(2020,12,31))
    assert selected == ['A']
    assert state['IDX']['incumbent'] == 'A'

from datetime import timedelta, datetime, timezone
import polars as pl
from cvar_portfolio.etf.universe import eligibility

def test_streak_weekly_gap_and_disqualification():
    start=date(2021,1,4); state={}; prev=start-timedelta(days=3)
    def rows(b=12):
        return [dict(ts_code='A',index_id='I',avg_amt_20=10),dict(ts_code='B',index_id='I',avg_amt_20=b),dict(ts_code='C',index_id='J',avg_amt_20=20)]
    _,state=representative_step(rows(10),state,True,start,prev)
    prev=start
    for n in range(1,6):
        day=start+timedelta(days=n)
        chosen,state=representative_step(rows(),state,False,day,prev); prev=day
        assert chosen == ['A','C']
        assert state['I']['streak']==n
    chosen,state=representative_step(rows(),state,True,prev+timedelta(days=3),prev)
    assert chosen == ['B','C']
    chosen,state=representative_step([rows()[0]],state,False,prev+timedelta(days=4),prev+timedelta(days=3))
    assert chosen == ['A'] and 'J' not in state
    _,state=representative_step(rows(),state,False,prev+timedelta(days=6),prev+timedelta(days=5))
    assert state['I']['streak']==1

def fixture():
    days=[date(2020,1,1)+timedelta(days=i) for i in range(260)]
    rows=[]
    for d in days:
        t=datetime(d.year,d.month,d.day,16,tzinfo=timezone.utc)
        rows.append(dict(ts_code='A',trade_date=d,signal_as_of=t,price_available_at=t,total_return_close=1.,return_valid=True,open=1.,high=1.,low=1.,close=1.,volume_lots=10.,amount_cny=10_000_000.,name_snapshot='future name'))
    entries=[]
    for req in ('classification','index_id','price_unit','amount_unit','calendar','adjustment','corporate_actions'):
        entries.append(dict(ts_code='A',requirement=req,effective_from=days[0],effective_to=days[-1]+timedelta(days=1),known_at=datetime(2019,1,1,tzinfo=timezone.utc),status='verified',source_ref='source',value={'classification':'ETF|equity|CN_A','index_id':'I'}.get(req)))
    return days, rows, entries

def test_history_missing_and_identity_are_point_in_time():
    days, rows, entries=fixture()
    rows[20]['return_valid']=False
    out=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    assert not out.filter(pl.col('trade_date')==days[252])['history_ok'][0]
    assert out.filter(pl.col('trade_date')==days[254])['eligible'][0]
    entries[0]['known_at']=datetime(2020,9,1,tzinfo=timezone.utc)
    out=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    assert not out.filter(pl.col('trade_date')==days[100])['identity_ok'][0]
    entries[0]['value']='ETF|bond'
    out=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    assert not out['identity_ok'][-1]

def test_future_changes_do_not_change_past_eligibility():
    days,rows,entries=fixture()
    before=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    rows[-1]['amount_cny']=200_000_000.
    rows[-1]['name_snapshot']='changed name'
    after=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    assert before.head(259).equals(after.head(259))
    assert before['avg_amt_20'][-1] != after['avg_amt_20'][-1]

def test_future_liquidity_changes_only_future_representative():
    def run(future_amount):
        state={}; selections=[]; prev=date(2020,12,31)
        for n in range(7):
            day=date(2021,1,1)+timedelta(days=n)
            amount = 10 if n == 0 else (12 if n < 6 else future_amount)
            rows=[dict(ts_code='A',index_id='I',avg_amt_20=10),dict(ts_code='B',index_id='I',avg_amt_20=amount)]
            chosen,state=representative_step(rows,state,n==6,day,prev)
            selections.append(chosen); prev=day
        return selections
    low,high=run(10),run(12)
    assert low[:6]==high[:6]
    assert low[-1]==['A'] and high[-1]==['B']

def test_identity_requires_cn_a_market_and_amount_boundary():
    days,rows,entries=fixture()
    for value in ('ETF|equity|HK','ETF|equity|overseas','ETF|equity|mixed','ETF|equity'):
        entries[0]['value']=value
        result=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
        assert not result['identity_ok'][-1]
    entries[0]['value']='ETF|equity|CN_A'
    result=eligibility(pl.DataFrame(rows),days,pl.DataFrame(entries),{})
    assert result['eligible'][-1] and result['avg_amt_20'][-1] == 10_000_000

def test_alternating_challengers_keep_independent_streaks():
    state={}; prev=date(2020,12,31)
    for n in range(6):
        day=date(2021,1,1)+timedelta(days=n)
        rows=[dict(ts_code='A',index_id='I',avg_amt_20=10),dict(ts_code='B',index_id='I',avg_amt_20=10 if n==0 else (13 if n%2 else 12)),dict(ts_code='C',index_id='I',avg_amt_20=10 if n==0 else (12 if n%2 else 13))]
        chosen,state=representative_step(rows,state,n==5,day,prev); prev=day
    assert chosen==['B']
