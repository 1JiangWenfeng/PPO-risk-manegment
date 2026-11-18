from datetime import date
from decimal import Decimal as D
import polars as pl
from cvar_portfolio.etf_rotation.account import simulate_rotation

S=date(2021,1,8)
DAYS=[date(2021,1,11),date(2021,1,12),date(2021,1,13)]
def quote(p, **kw):
    return dict(price=D(p), observed=True, valid=True, tradable=True,
                terminated_unsettled=False, asset_type='equity', group_id='g', **kw)
def run(market=None, **kw):
    args=dict(days=DAYS, schedule=pl.DataFrame({'signal_date':[S], 'execute_date':[DAYS[0]]}),
              market=market or {S:{'a':quote('10')},DAYS[0]:{'a':quote('9')},DAYS[1]:{},DAYS[2]:{'a':quote('12')}},
              targets={S:{'a':D(1)}},initial_cash=D(100),cost=D(0),unit_step=D('.00000001'),
              next_date={S:DAYS[0],DAYS[0]:DAYS[1],DAYS[1]:DAYS[2],DAYS[2]:date(2021,1,14)})
    args.update(kw)
    return simulate_rotation(**args)
def test_missing_valuation_and_first_close_execution():
    r=run()
    assert r['failure'] is None
    assert [D(x['nav']) for x in r['ledger']]==[D(100),D(100),D(130)]
    assert r['stale_valuations'][0]['price_as_of']==DAYS[0]
    assert r['positions'][1]['units']=='10'
import pytest

@pytest.mark.parametrize('changes,reason', [({'price':D(0)},'invalid_observed'),
    ({'valid':False},'invalid_observed'),({'terminated_unsettled':True},'terminated_unsettled')])
def test_invalid_held_observation_stops_instead_of_cache(changes, reason):
    m={S:{'a':quote('10')},DAYS[0]:{'a':quote('9')},DAYS[1]:{'a':dict(quote('11'),**changes)}}
    r=run(m)
    assert reason in r['failure']['reason']
    assert len(r['ledger'])==1 and 'metrics' not in r

def test_unobserved_row_does_not_replace_mark_or_allow_sale():
    m={S:{'a':quote('10')},DAYS[0]:{'a':quote('9')},
       DAYS[1]:{'a':dict(quote('1000'),observed=False)},DAYS[2]:{'a':quote('12')}}
    s=pl.DataFrame({'signal_date':[S,DAYS[1]],'execute_date':[DAYS[0],DAYS[2]]})
    r=run(m,schedule=s,targets={S:{'a':D(1)},DAYS[1]:{}})
    assert r['failure'] is None
    assert len(r['orders'])==1
    assert D(r['ledger'][-1]['nav'])==130
    assert any(x['reason']=='not_tradable_at_signal' for x in r['diagnostics'])

def test_missing_terminal_settlement_is_failure():
    r=run(days=[DAYS[0]], next_date={S:DAYS[0]})
    assert 'calendar_unavailable' in r['failure']['reason']
    assert not r['fills']

def test_missing_first_signal_next_date_is_failure():
    r=run(next_date={DAYS[0]:DAYS[1]})
    assert 'calendar_unavailable' in r['failure']['reason']

def test_closure_cancels_original_day_without_moving_to_next_open():
    r=run(days=[DAYS[1],DAYS[2]],schedule=pl.DataFrame({'signal_date':[S],'execute_date':[DAYS[1]]}),
          next_date={S:DAYS[1],DAYS[1]:DAYS[2]},market={S:{'a':quote('10')}})
    # The scheduled day is present above: an absent quote rejects, not a calendar cancellation.
    assert r['fills'][0]['status']=='rejected'
    r=run(days=[DAYS[0],DAYS[2]],schedule=pl.DataFrame({'signal_date':[DAYS[0]],'execute_date':[DAYS[1]]}),
          targets={DAYS[0]:{'a':D(1)}})
    assert r['failure'] is None and not r['fills']
    assert any(x['reason']=='calendar_execution_cancelled' for x in r['diagnostics'])
    assert [D(x['nav']) for x in r['ledger']]==[100,100]

def test_expired_and_out_of_phase_orders_are_not_moved():
    r=run(days=[DAYS[1],DAYS[2]])
    assert r['failure'] is None and not r['orders']
    assert all(D(x['nav'])==100 for x in r['ledger'])

def test_unknown_classification_is_diagnosed_not_equity():
    m={d:{'a':{k:v for k,v in quote('10').items() if k not in ('asset_type','group_id')}} for d in [S,*DAYS]}
    r=run(m)
    assert r['ledger'][0]['actual_equity']=='0'
    assert r['ledger'][0]['actual_unclassified']=='1'
    assert any(x['reason']=='unclassified_held_asset' for x in r['diagnostics'])

def test_no_terminal_liquidation_fee_and_exact_cash_equation():
    r=run(cost=D('.0005'))
    assert r['failure'] is None
    f=r['fills'][0]
    assert len(r['fills'])==1
    assert D(r['ledger'][0]['cash'])==100-D(f['notional'])-D(f['fee'])
    assert D(r['ledger'][0]['nav'])==100-D(f['fee'])
    assert D(r['ledger'][-1]['nav'])==D(r['ledger'][-1]['cash'])+D(r['positions'][-1]['units'])*12

def test_treasury_failed_entry_retries_then_holds_without_rebalance():
    days=[date(2021,1,11),date(2021,1,15),date(2021,1,18),date(2021,1,22),date(2021,1,25)]
    ss=[S,days[1],days[3]]; ee=[days[0],days[2],days[4]]
    q=lambda p:dict(quote(p),asset_type='treasury',group_id=None)
    m={d:{'b':q('10')} for d in [S,*days]}; m[days[0]]={};m[days[4]]={'b':q('20')}
    r=run(days=days, market=m,schedule=pl.DataFrame({'signal_date':ss,'execute_date':ee}),
          targets={s:{'b':D(1)} for s in ss},
          next_date={S:days[0],**{d:days[i+1] if i+1<len(days) else date(2021,1,26) for i,d in enumerate(days)}},
          arm='treasury_hold')
    assert r['failure'] is None
    assert [x['status'] for x in r['fills']]==['rejected','filled']
    assert len(r['orders'])==2 and D(r['ledger'][-1]['nav'])==200
    assert D(r['ledger'][-1]['actual_treasury'])==1

def test_retained_excluded_holding_counts_actual_exposure_when_sale_missing():
    m={d:{'a':quote('10'),'b':dict(quote('10'),asset_type='treasury',group_id=None)} for d in [S,*DAYS]}
    m[DAYS[2]].pop('a')
    s=pl.DataFrame({'signal_date':[S,DAYS[1]],'execute_date':[DAYS[0],DAYS[2]]})
    r=run(m,schedule=s,targets={S:{'a':D(1)},DAYS[1]:{'b':D(1)}})
    assert r['failure'] is None
    assert [x['status'] for x in r['fills']]==['filled','rejected','rejected']
    assert r['ledger'][-1]['target_treasury']=='1'
    assert r['ledger'][-1]['actual_equity']=='1'
    assert r['ledger'][-1]['actual_groups']=={'g':'1'}

def test_all_industries_arm_uses_same_account_engine():
    assert run(arm='all_industries')['failure'] is None

def test_observed_valid_untradable_held_quote_updates_nav_but_cannot_sell():
    m={S:{'a':quote('10')},DAYS[0]:{'a':quote('9')},
       DAYS[1]:{'a':dict(quote('11'),tradable=False)},DAYS[2]:{'a':quote('12')}}
    s=pl.DataFrame({'signal_date':[S,DAYS[1]],'execute_date':[DAYS[0],DAYS[2]]})
    r=run(m,schedule=s,targets={S:{'a':D(1)},DAYS[1]:{}})
    assert r['failure'] is None and len(r['orders'])==1
    assert D(r['ledger'][1]['nav'])==120
    assert not r['stale_valuations']

def test_target_at_signal_close_and_actual_are_consistent():
    m={d:{'a':quote('10')} for d in [S,*DAYS]}
    s=pl.DataFrame({'signal_date':[S,DAYS[1]],'execute_date':[DAYS[0],DAYS[2]]})
    r=run(m,schedule=s,targets={S:{'a':D(1)},DAYS[1]:{}})
    assert r['ledger'][1]['target_weights']=={}
    assert r['ledger'][1]['target_equity']=='0'
    assert r['ledger'][1]['actual_equity']=='1'

def test_treasury_hold_rejects_changing_fixed_proxy():
    s=pl.DataFrame({'signal_date':[S,DAYS[1]],'execute_date':[DAYS[0],DAYS[2]]})
    r=run(schedule=s,targets={S:{'a':D(1)},DAYS[1]:{'b':D(1)}},arm='treasury_hold')
    assert 'target changed' in r['failure']['reason']

def test_closure_diagnostic_appears_on_original_execution_day():
    r=run(days=[DAYS[0],DAYS[2]],schedule=pl.DataFrame({'signal_date':[DAYS[0]],'execute_date':[DAYS[1]]}),
          targets={DAYS[0]:{'a':D(1)}},next_date={DAYS[0]:DAYS[2]})
    assert r['failure'] is None
    cancellation=next(x for x in r['diagnostics'] if x['reason']=='calendar_execution_cancelled')
    assert cancellation['date']==DAYS[1] and len(cancellation['order_ids'])==1
    assert len(r['orders'])==1 and not r['fills']
