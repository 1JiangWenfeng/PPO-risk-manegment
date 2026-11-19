from datetime import date, timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.cvar_only import CvarOnlyTargets
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory

CFG = dict(arm='B5',buffer=False,turnover_penalty=0,alpha=.95,group_cap=.5,
           risk_window=252,min_joint_scenarios=180,tolerance=1e-6)


def setup(budget=.1, include_old=False, future_multiplier=1.):
    days = [date(2020,1,1)+timedelta(days=i) for i in range(270)]
    signal = days[260]; rows = []
    for code in ['a','b','bond','old']:
        price = 1.
        for i,day in enumerate(days):
            price *= 1 + ((-.06 if i%20==0 else .002) if code!='bond' else .0001)
            rows.append(dict(trade_date=day,ts_code=code,unit_price=price*(future_multiplier if day>signal else 1.)))
    history = PriceHistory(pl.DataFrame(rows),days)
    quotes = {c:dict(observed=True,valid=True,tradable=True,group_id=c,asset_type='equity' if c!='bond' else 'treasury')
              for c in ['a','b','bond','old']}
    base = {signal:{'a':D('.400000000000001'),'b':D('.399999999999999'),'bond':D('.2')}}
    schedule = pl.DataFrame(dict(signal_date=[signal],execute_date=[days[261]]))
    policy = CvarOnlyTargets(base,CFG,history,'bond',{2020:budget},[],schedule,{signal:quotes},
                             D(1000),D('.0005'),D('1e-8'),{},'test')
    current = {'__cash__':1.}
    positions = []
    if include_old:
        current = {'old':.4,'__cash__':.6}
        positions = [dict(ts_code='old',group_id='old',asset_type='equity',units='400',sellable='400',price='1')]
    return policy, signal, current, positions


def test_feasible_b4_target_is_bitwise_identical_without_holding_buffer():
    policy,day,_,_ = setup()
    assert policy[day] == policy.base[day]
    assert policy.decisions[0]['identity'] is True
    assert policy.decisions[0]['solver_status']=='identity_feasible'


def test_binding_cvar_reduces_tail_and_does_not_add_stock_candidates():
    policy,day,current,positions = setup(budget=.01)
    target,detail = policy.decide(day,current,positions,1000.)
    assert not detail['identity'] and detail['base_cvar']>.01
    assert detail['cvar']<=.01+1e-6 and target['a']+target['b']<=.8+1e-6
    assert set(target)<= {'a','b','bond','__cash__'}


def test_future_prices_cannot_change_projection():
    first,day,current,positions = setup(budget=.01)
    second,_,_,_ = setup(budget=.01,future_multiplier=99.)
    a,da = first.decide(day,current,positions,1000.)
    b,db = second.decide(day,current,positions,1000.)
    assert a==b and da==db


def test_unselected_old_position_not_voluntarily_retained():
    policy,day,current,positions = setup(budget=.01,include_old=True)
    target,_ = policy.decide(day,current,positions,1000.)
    assert target['old']==0


def test_locked_risky_position_causes_infeasibility_without_budget_relaxation():
    policy,day,current,positions = setup(budget=.001,include_old=True)
    positions[0]['sellable']='0'
    with pytest.raises(ValueError,match='risk_projection_failed'):
        policy.decide(day,current,positions,1000.)


def test_missing_joint_scenarios_fails_instead_of_imputation():
    policy,day,current,positions = setup()
    policy.history.returns[-260:,:] = np.nan
    with pytest.raises(ValueError,match='insufficient_joint_scenarios'):
        policy.decide(day,current,positions,1000.)


def test_execution_lock_can_change_otherwise_risk_feasible_target():
    policy,day,current,positions = setup(include_old=True)
    positions[0]['sellable']='300'
    target,detail = policy.decide(day,current,positions,1000.)
    assert not detail['identity']
    assert target['old']==pytest.approx(.1)
    assert sum(target[c] for c in ['old','a','b'])<=.8+1e-6
