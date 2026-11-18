from datetime import date, timedelta
from decimal import Decimal as D

from cvar_portfolio.research_etf_backtest import simulate


def fixture(prices):
    days=[date(2021,1,4)+timedelta(days=i) for i in range(len(prices))]
    nxt={d:d+timedelta(days=1) for d in days}
    market={d:{'a':dict(price=D(str(p)),valid=True,tradable=True)} for d,p in zip(days,prices)}
    candidates={d:['a'] for d in days}
    return days,nxt,market,candidates


def call(inputs,cost='0',every=5):
    return simulate(*inputs,D(cost),D(100),D('.00000001'),every)


def test_fixed_units_do_not_resize_using_future_price():
    low=call(fixture([10,9,9]))
    high=call(fixture([10,11,11]))
    assert low['failure'] is high['failure'] is None
    assert low['orders']==high['orders']
    assert low['fills'][0]['quantity']==D(10)
    assert low['fills'][0]['status']=='filled'
    assert high['fills'][0]['reason']=='insufficient_cash'
    assert high['ledger'][-1]['nav']==100
    assert low['ledger'][-1]['cash']==10


def test_fee_and_reconciliation_no_terminal_liquidation():
    result=call(fixture([10]*7),cost='.001')
    assert result['failure'] is None
    assert all(f['signal_date']<f['date'] for f in result['fills'])
    assert result['ledger'][1]['fees']>0
    assert result['positions'][-1]['units']!='0'
    assert D(result['max_reconciliation_error'])<D('0.000001')
    assert result['ledger'][-1]['nav']<100


def test_missing_held_quote_halts_without_fill_or_forward_fill():
    inputs=fixture([10]*4)
    inputs[2][inputs[0][2]]={}
    result=call(inputs)
    assert result['failure']['date']==inputs[0][2].isoformat()
    assert len(result['ledger'])==2


def test_anomaly_held_quote_halts_and_untradable_does_not():
    inputs=fixture([10]*4)
    inputs[2][inputs[0][2]]['a']['valid']=False
    assert call(inputs)['failure'] is not None
    inputs[2][inputs[0][2]]['a']['valid']=True
    inputs[2][inputs[0][2]]['a']['tradable']=False
    assert call(inputs)['failure'] is None


def test_t_plus_one_units_mature_before_sale():
    inputs=fixture([10]*4)
    for day in inputs[0]:
        inputs[2][day]['b']=dict(price=D(10),valid=True,tradable=True)
    inputs[3][inputs[0][1]]=['b']
    inputs[3][inputs[0][2]]=['b']
    result=call(inputs,every=1)
    assert result['failure'] is None
    sell=next(f for f in result['fills'] if f['side']=='sell')
    # Signal-day planning conservatively waits for units to mature first.
    assert sell['status']=='filled' and sell['date']==inputs[0][3]


def test_no_trade_on_last_signal_and_empty_candidates_hold():
    inputs=fixture([10]*7)
    inputs[3][inputs[0][5]]=[]
    result=call(inputs)
    assert len(result['orders'])==1
    assert result['diagnostics'][0]['reason']=='invalid_or_empty_candidates'
    assert len(result['ledger'])==7


def test_skip_missing_preserves_units_and_catches_up_on_return():
    inputs=fixture([10,10,10,12,12])
    inputs[2][inputs[0][2]]={}
    result=simulate(*inputs,D(0),D(100),D('.00000001'),missing_policy='carry_last_observed_no_trading')
    assert result['failure'] is None
    assert [r['nav'] for r in result['ledger']]==[100,100,100,120,120]
    assert result['stale_valuations'][0]['price_as_of']==inputs[0][1]
    assert result['stale_valuations'][0]['stale_days']==1
    assert D(result['positions'][1]['units'])==D(10)


def test_skip_missing_rejects_pending_sale_and_retains_position():
    inputs=fixture([10]*5)
    for day in inputs[0]:
        inputs[2][day]['b']=dict(price=D(10),valid=True,tradable=True)
    inputs[3][inputs[0][2]]=['b']
    inputs[2][inputs[0][3]].pop('a')
    result=simulate(*inputs,D(0),D(100),D('.00000001'),1,'carry_last_observed_no_trading')
    assert result['failure'] is None
    sold=next(f for f in result['fills'] if f['side']=='sell')
    assert sold['reason']=='trading_disabled'
    assert result['ledger'][3]['nav']==100
    assert result['ledger'][3]['stale_positions']==1


def test_skip_missing_does_not_override_adjustment_anomaly():
    inputs=fixture([10]*4)
    inputs[2][inputs[0][2]]['a']['valid']=False
    result=simulate(*inputs,D(0),D(100),D('.00000001'),missing_policy='carry_last_observed_no_trading')
    assert result['failure']['date']==inputs[0][2].isoformat()


def test_no_future_fill_and_multi_day_stale_age():
    inputs=fixture([10,10,10,10,10,1000])
    inputs[2][inputs[0][2]]={};inputs[2][inputs[0][3]]={}
    result=simulate(*inputs,D(0),D(100),D('.00000001'),missing_policy='carry_last_observed_no_trading')
    assert result['failure'] is None
    assert [r['stale_days'] for r in result['stale_valuations']]==[1,2]
    assert result['ledger'][3]['nav']==100
