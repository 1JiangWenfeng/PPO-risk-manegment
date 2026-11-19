from datetime import date,timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.radial_cvar import radial_projection, RadialTargets
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory

CFG=dict(arm='B6',buffer=False,turnover_penalty=0,alpha=.95,group_cap=.5,
         risk_window=252,min_joint_scenarios=180,tolerance=1e-6)


def projection(R,base,budget,lo=None,hi=None):
    n=len(base)
    return radial_projection(np.array(R),base,n-1,[1]*(n-1)+[0],
        np.zeros(n) if lo is None else lo,np.ones(n) if hi is None else hi,{},budget)


def test_common_scale_and_all_released_weight_goes_to_bond():
    R=np.tile([[-.1,-.05,0.]],(200,1))
    w,d=projection(R,[.4,.2,.4],.02)
    assert d['scale']==pytest.approx(.4)
    np.testing.assert_allclose(w,[.16,.08,.76],atol=1e-12)
    assert w[0]/w[1]==pytest.approx(2)


def test_nonmonotonic_risk_interior_feasible_even_if_all_bond_unsafe():
    # Perfectly opposite stock and bond tails; feasible set [.45,.55].
    R=np.tile([[1.,-1.],[-1.,1.]],(100,1))
    w,d=projection(R,[1.,0.],.1)
    assert d['scale']==pytest.approx(.55)
    np.testing.assert_allclose(w,[.55,.45],atol=1e-12)


def test_no_feasible_stock_bond_mix_stops_without_cash_fallback():
    with pytest.raises(ValueError,match='radial_projection_infeasible'):
        projection(np.tile([[-.1,-.1]],(200,1)),[.5,.5],.01)


def test_execution_upper_bound_can_limit_the_maximum_scale():
    w,d=projection(np.tile([[.001,.001]],(200,1)),[.8,.2],.01,hi=[.4,1.])
    assert d['scale']==pytest.approx(.5)
    np.testing.assert_allclose(w,[.4,.6],atol=1e-12)


def fixture(budget=.1,future_multiplier=1.):
    days=[date(2020,1,1)+timedelta(days=i) for i in range(270)]; signal=days[260]
    rows=[]
    for code in ['a','b','bond','old']:
        price=1.
        for i,day in enumerate(days):
            price*=1+((-.06 if i%20==0 else .002) if code!='bond' else .0001)
            rows.append(dict(trade_date=day,ts_code=code,unit_price=price*(future_multiplier if day>signal else 1.)))
    history=PriceHistory(pl.DataFrame(rows),days)
    quotes={c:dict(observed=True,valid=True,tradable=True,group_id=c) for c in ['a','b','bond','old']}
    base={signal:{'a':D('.400000000000001'),'b':D('.199999999999999'),'bond':D('.4')}}
    schedule=pl.DataFrame(dict(signal_date=[signal],execute_date=[days[261]]))
    policy=RadialTargets(base,CFG,history,'bond',{2020:budget},[],schedule,{signal:quotes},D(1000),D('.0005'),D('1e-8'),{},'test')
    return policy,signal


def test_feasible_target_preserved_bitwise():
    policy,day=fixture()
    assert policy[day]==policy.base[day]
    assert policy.decisions[0]['identity'] and policy.decisions[0]['scale']==1.


def test_serialized_target_has_same_ratios_and_no_added_cash():
    policy,day=fixture(.01); target=policy[day]
    ratio=float(target['a']/policy.base[day]['a'])
    assert float(target['b']/policy.base[day]['b'])==pytest.approx(ratio,abs=1e-13)
    assert float(target['bond'])==pytest.approx(.4+.6*(1-ratio),abs=1e-13)
    assert abs(float(1-sum(target.values())))<1e-13
    assert policy.decisions[0]['cvar']<=.01+1e-6


def test_future_prices_do_not_change_past_targets():
    first,day=fixture(.01); second,_=fixture(.01,99.)
    assert first[day]==second[day] and first.decisions==second.decisions


def test_unselected_locked_stock_is_infeasible_not_retained():
    policy,day=fixture()
    current={'old':.1,'__cash__':.9}
    positions=[dict(ts_code='old',group_id='old',asset_type='equity',units='100',sellable='0',price='1')]
    with pytest.raises(ValueError,match='radial_projection_infeasible'):
        policy.decide(day,current,positions,1000.)


def test_missing_history_fails_instead_of_compressing_dates():
    policy,day=fixture()
    policy.history.returns[-260:]=np.nan
    with pytest.raises(ValueError,match='insufficient_joint_scenarios'):
        policy[day]


def test_no_equity_keeps_bond_identity():
    policy,day=fixture()
    policy.base[day]={'bond':D(1)}
    assert policy[day]=={'bond':D(1)}
