from datetime import date
from decimal import Decimal as D
import polars as pl
from cvar_portfolio.etf_rotation.account import simulate_rotation

def test_independent_segments_start_in_cash():
    s=date(2021,1,8); d=date(2021,1,11); n=date(2021,1,12)
    q=dict(price=D(10),observed=True,valid=True,tradable=True,terminated_unsettled=False,
           asset_type='treasury',group_id=None)
    args=([d],pl.DataFrame({'signal_date':[s],'execute_date':[d]}),{s:{'b':q},d:{'b':q}},
          {s:{'b':D(1)}},D(100),D('.0005'),D('.00000001'),{s:d,d:n})
    first=simulate_rotation(*args,account_id='development')
    second=simulate_rotation(*args,account_id='evaluation')
    assert first['failure'] is second['failure'] is None
    assert first['ledger']==second['ledger']
    assert first['orders'][0]['order_id']!=second['orders'][0]['order_id']

def test_holiday_cross_year_account_and_sell_fees_reconcile_independently():
    s=date(2020,12,30); a=date(2020,12,31); b=date(2021,1,4); c=date(2021,1,5)
    def q(p):
        return dict(price=D(p), observed=True, valid=True, tradable=True,
                    terminated_unsettled=False,asset_type='equity',group_id='g')
    result=simulate_rotation([a,b,c],pl.DataFrame({'signal_date':[s,b], 'execute_date':[a,c]}),
        {s:{'a':q(10)},a:{'a':q(9)},b:{'a':q(12)},c:{'a':q(11)}},
        {s:{'a':D(1)},b:{}},D(100),D('.0005'),D(1),{s:a,a:b,b:c,c:date(2021,1,6)})
    assert result['failure'] is None
    # Signal 100 / (10 * 1.0005), floored to 9 units; then two close fills.
    cash_after_buy=D(100)-9*D(9)*D('1.0005')
    cash_after_sell=cash_after_buy+9*D(11)*D('.9995')
    assert [D(x['nav']) for x in result['ledger']]==[
        cash_after_buy+81,cash_after_buy+108,cash_after_sell]
    assert [D(x['fee']) for x in result['fills']]==[D('.0405'),D('.0495')]
    assert result['positions'][-1]['date']==b  # Sold at c, no forced end trade.


def test_no_orders_created_for_execution_beyond_segment_end():
    s=date(2021,1,8); d=date(2021,1,11)
    result=simulate_rotation([s],pl.DataFrame({'signal_date':[s],'execute_date':[d]}),
        {},{s:{'b':D(1)}},D(100),D('.0005'),D(1),{})
    assert result['failure'] is None and result['orders']==[]
    assert result['ledger'][0]['cash']=='100'
