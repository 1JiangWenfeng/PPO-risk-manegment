from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv, calendar, proposal_from_latent
from cvar_portfolio.multiasset_ppo.allocation import weighted_cvar


class ToyMarket:
    def __init__(self):
        self.dates=np.array(pd.bdate_range('2018-01-01',periods=800).strftime('%Y%m%d'),int)
        self.n=10
        self.codes=[f'S{i}' for i in range(10)]+['511010.SH','518880.SH']
        self.positions={c:i for i,c in enumerate(self.codes)}
        self.raw={'amt':np.full((800,10),10000.)}
        self.probs=np.tile([.2,.5,.3],(800,1))
        self.states=pd.DataFrame({'hybrid_stock':.8,'single_cap':.2},index=range(800))
        self.price=np.full((800,12),100.)
        self.block=False
    def ready(self,day): return day>=252
    def signal(self,day): return np.full(10,.1),np.arange(10)/10
    def probabilities(self,day): return np.full(252,1/252)
    def scenarios(self,day,ids=None):
        cols=12 if ids is None else len(ids)+2
        return np.tile(np.linspace(-.01,.01,252)[:,None],(1,cols))
    def quotes(self,day,codes): return {c:float(self.price[day,self.positions[c]]) for c in codes}
    def flags(self,day,codes): return ({c:not self.block for c in codes},{c:True for c in codes})
    def context(self,day):
        r=self.scenarios(day)
        cat=np.column_stack((r[:,:10]@np.full(10,.1),r[:,-2:]))
        p=self.probabilities(day)
        return cat,p,.8,.2,weighted_cvar(-(cat@np.array([.8,.2,0.])),p)
    def current_risk(self,day,w): return weighted_cvar(-(self.scenarios(day)@w[:-1]),self.probabilities(day))


def test_latent_softmax_and_calendar_no_future_execution():
    np.testing.assert_allclose(proposal_from_latent([0,0,0]),.25)
    with pytest.raises(ValueError): proposal_from_latent([0,np.nan,0])
    m=ToyMarket()
    rows,end=calendar(m.dates,20190101,20190131,m.ready)
    assert all(m.dates[i+1]<=20190131 for i in rows)
    assert rows[0]>=252 and end>rows[-1]


def test_next_close_quantity_and_cost_once(tmp_path):
    m=ToyMarket()
    env=PortfolioEnv(m,20190201,20190215,False,record_dir=tmp_path/'account')
    env.reset()
    signal=env.day
    # Future execution quotes must not change today's observation/quantity basis.
    before=env.observation().copy()
    m.price[signal+1:]=200.
    np.testing.assert_array_equal(before,env.observation())
    _,reward,_,info=env.step([0.,0.,0.])
    assert info['signal_date']==m.dates[signal]
    assert env.daily[0]['date']==m.dates[signal+1]
    # No position existed during the 100->200 jump. Only transaction fees lose value.
    assert env.daily[0]['nav']==pytest.approx(1_000_000-env.daily[0]['fee'],abs=1e-6)
    assert sum(x['fee'] for x in env.daily[1:])==0
    assert reward==pytest.approx(np.log(info['nav']/1_000_000)-.5*env.mdd)
    assert info['target_cvar']==env.decisions[0]['target']['certificate']['target_cvar']
    assert len(env.observation())==len(env.exogenous_names)+len(env.account_names)


def test_unfilled_orders_do_not_create_holdings(tmp_path):
    import json
    m=ToyMarket();m.block=True
    env=PortfolioEnv(m,20190201,20190215,True,record_dir=tmp_path/'blocked')
    env.reset()
    _,reward,_,info=env.step([0.,0.,0.])
    assert reward==0 and not any(env.state.units.values())
    assert info['fees']==0 and env.unfilled==1
    assert env.state.cash==1_000_000
    row=json.loads(next((tmp_path/'blocked').glob('*ledger.jsonl')).read_text().splitlines()[0])
    assert not row['fills'] and row['orders']
    assert all(o['reason']=='buy_proxy_blocked' and not o['can_buy'] and o['can_sell'] for o in row['orders'])


def test_terminal_episode_never_reads_next_year():
    m=ToyMarket()
    env=PortfolioEnv(m,20191201,20191231,False)
    env.reset()
    done=False
    while not done:
        _,_,done,info=env.step([0.,0.,0.])
    assert info['end_date']==20191231
    with pytest.raises(ValueError,match='terminated'):env.step([0.,0.,0.])
