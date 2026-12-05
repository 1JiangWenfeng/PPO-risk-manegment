from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.five_state_budget import FiveStateBudgetMarket, LaggedAccountMixin
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.allocation import weighted_cvar
from cvar_portfolio.q5_multiasset.contracts import AccountState


def test_budget_and_portfolio_use_identical_five_state_weights(monkeypatch):
    market=object.__new__(FiveStateBudgetMarket)
    market._cache={};market.dates=np.arange(1000,1300)
    market.five=np.tile([0,0,0,0,1.],(300,1));market.fit_cutoff=np.full(300,999)
    p=np.arange(1,253,dtype=float);p/=p.sum()
    cat=np.column_stack((np.linspace(-.1,.1,252),np.zeros(252),np.ones(252)*.001))
    market.base=SimpleNamespace(states=SimpleNamespace(iloc={298:SimpleNamespace(alert='green')}),
        regime=SimpleNamespace(scenario_weights=lambda prob,cutoff,window,mix,cap:p))
    market.reference_returns=lambda day:np.zeros(252)
    monkeypatch.setattr(JointMarket,'risk_context',lambda self,day:(cat,np.full(252,1/252),.6,.06,.03))
    _,actual,h,_,budget=market.risk_context(299)
    np.testing.assert_array_equal(actual,p)
    assert h==pytest.approx(.2)
    assert budget==pytest.approx(weighted_cvar(-.2*cat[:,0],p))
    # Changing future state probabilities cannot alter this decision's cached risk.
    market.five[299]=[1,0,0,0,0]
    assert market.risk_context(299)[-1]==budget


class TargetBase:
    def _target(self,latent):
        return None,dict(certificate={},units=dict(self.state.units),cash=self.state.cash),[],[],0,None


class Probe(LaggedAccountMixin,TargetBase):
    pass


def probe():
    p=Probe();p.day=3;p.market=SimpleNamespace(dates=np.array([20240101,20240102,20240103,20240104]))
    p.state=AccountState(20240103,{'bond':5.},100.,600.)
    p.peak=600.;p.mdd=0.;p.unfilled=.1;p.last_relax=0.;p.last_target=np.full(4,.25)
    p._initial_snapshot=p._snapshot(20240101)
    p._snapshots=deque([p._snapshot(20240103)],maxlen=3);p.daily=[{}]
    return p


def test_signal_day_fills_and_cashflows_do_not_change_frozen_target():
    p=probe();a=p._target(None)[1]
    live=AccountState(20240104,{'bond':10.,'gold':7.},9000.,15000.)
    p.state=live;p.unfilled=.9;p.peak=15000.;p.mdd=.6
    b=p._target(None)[1]
    assert a==b
    assert p.state is live
    assert b['certificate']['account_cutoff']==20240103
    assert p.lagged_snapshot()['unfilled']==.1
    assert p.lagged_snapshot()['mdd']==0.


def test_missing_exact_cutoff_fails_instead_of_using_signal_day():
    p=probe();p._snapshots.clear()
    with pytest.raises(ValueError,match='exact information cutoff'):
        p.lagged_snapshot()


def test_live_state_restored_even_when_target_fails():
    p=probe();actual=p.state
    with pytest.raises(RuntimeError):
        with p._use_lagged_state():
            raise RuntimeError('solver failed')
    assert p.state is actual


def test_emergency_uses_minimum_turnover_without_relaxing_budget():
    from cvar_portfolio.multiasset_ppo.allocation import allocate, AllocationError
    q=np.full(10,.1)
    r=np.column_stack((np.full((252,10),-.1),np.zeros((252,2))))
    args=(q,np.arange(10.),np.r_[q*.9,0.,0.,.1],r,np.full(252,1/252),.2,.2,[.8,.1,.1,0.],True)
    kwargs=dict(bond_weights=[1.],reference_bond=np.zeros(252),retain_old_bonds=True)
    with pytest.raises(AllocationError,match='Strict turnover cap infeasible'):
        allocate(*args,**kwargs,allow_turnover_relaxation=False)
    c=allocate(*args,**kwargs,allow_turnover_relaxation=True)['certificate']
    assert c['budget']==pytest.approx(.02)
    assert c['minimum_turnover']==pytest.approx(.7,abs=1e-8)
    assert c['turnover_cap']==pytest.approx(.700000001,abs=1e-10)
    assert c['target_cvar']<=c['budget']+2e-6
    assert c['target_turnover']<=c['turnover_cap']+2e-6
