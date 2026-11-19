from datetime import date, timedelta
from decimal import Decimal as D
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation.risk_policy import PriceHistory, OnlineTargets, decimal_weights
from cvar_portfolio.etf_rotation.account import simulate_rotation


def test_scenarios_do_not_bridge_missing_or_read_future_prices():
    days=[date(2020,1,1)+timedelta(days=i) for i in range(5)]
    p=pl.DataFrame({'trade_date':[days[0],days[1],days[3],days[4]],
                    'ts_code':['a']*4,'unit_price':[10.,11.,20.,1000.]})
    h=PriceHistory(p,days)
    v=h.window(['a'],days[3],4)[:,0]
    np.testing.assert_allclose(v,[np.nan,.1,np.nan,np.nan],equal_nan=True)
    p2=p.with_columns(pl.when(pl.col('trade_date')>days[3]).then(1.).otherwise(pl.col('unit_price')).alias('unit_price'))
    np.testing.assert_allclose(v,PriceHistory(p2,days).window(['a'],days[3],4)[:,0],equal_nan=True)
    with pytest.raises(ValueError,match='insufficient'):
        h.joint(['a'],days[3],4,2)


def test_rounding_preserves_capital_and_implicit_cash():
    w=decimal_weights({'a':.3,'b':.2,'__cash__':.5})
    assert sum(w.values())==D('.5')


class InspectTargets(OnlineTargets):
    def decide(self,day,current,positions,nav):
        # Exercises the production prefix replay, without dependency on financial signals.
        return {'a':1.},dict(observed_weight=current.get('a',0.))


@pytest.mark.parametrize('execution_price,expected', [('10',1.),('20',0.)])
def test_online_policy_sees_executed_position_not_prior_target(execution_price,expected):
    days=[date(2021,1,i) for i in range(4,8)]
    s=date(2020,12,31)
    schedule=pl.DataFrame({'signal_date':[s,days[2]],'execute_date':[days[0],days[3]]})
    q=lambda p:dict(price=D(p),observed=True,valid=True,tradable=True,asset_type='equity',group_id='g')
    market={d:{'a':q('10')} for d in [s,*days]}; market[days[0]]={'a':q(execution_price)}
    nxt=dict(zip([s,*days],[*days,date(2021,1,8)]))
    from cvar_portfolio.etf_rotation.allocation import ELIGIBLE_SCHEMA
    eligible=pl.DataFrame(schema=ELIGIBLE_SCHEMA)
    scores=pl.DataFrame({'date':[s,days[2]],'score':[1.,1.]})
    targets=InspectTargets('B1',{},scores,eligible,None,'b',{},days,schedule,market,D(100),D(0),D('1e-8'),nxt,'test')
    result=simulate_rotation(days,schedule,market,targets,D(100),D(0),D('1e-8'),nxt,account_id='test')
    assert result['failure'] is None
    assert targets.decisions[1]['observed_weight']==pytest.approx(expected)
    assert float(targets.states[days[2]]['nav'])==float(result['ledger'][2]['nav'])
    # Future mutation may change a later fill, never an earlier signal target/state.
    changed={d:dict(v) for d,v in market.items()}; changed[days[3]]={'a':q('1000')}
    other=InspectTargets('B1',{},scores,eligible,None,'b',{},days,schedule,changed,D(100),D(0),D('1e-8'),nxt,'test')
    simulate_rotation(days,schedule,changed,other,D(100),D(0),D('1e-8'),nxt,account_id='test')
    assert targets.states==other.states
