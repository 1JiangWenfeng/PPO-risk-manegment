from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldMarket,CausalOldMixin,CausalOldHMM
from cvar_portfolio.multiasset_ppo.joint_market import JointMarket
from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv,calendar
from cvar_portfolio.q5_multiasset.contracts import AccountState


def test_original_budget_implementation_is_preserved():
    assert CausalOldMarket.risk_context is JointMarket.risk_context
    assert CausalOldMixin.strict_turnover is True
    assert CausalOldMixin.retain_old_bonds is True


def test_denominator_is_causal_and_leaves_original_probabilities(monkeypatch):
    p=object.__new__(CausalOldMixin);p.day=3
    p.market=SimpleNamespace(signal=lambda d:(np.array([.5,.5,0,0]),None),
                             known_counts=np.array([2,2,3,4]))
    original=np.arange(42,dtype=np.float32)
    monkeypatch.setattr(PortfolioEnv,'exogenous',lambda self:original)
    a=p.exogenous()
    assert len(a)==42 and a[21]==pytest.approx(2/3)
    np.testing.assert_array_equal(a[36:39],original[36:39])
    p.market.known_counts[3]=9999
    np.testing.assert_array_equal(a,p.exogenous())
    assert original[21]==21  # cached observation not overwritten


def test_full_account_snapshot_controls_62_input_observation():
    p=object.__new__(CausalOldMixin);p.day=3
    q=np.ones(5)/5
    p.market=SimpleNamespace(dates=np.array([20240101,20240102,20240103,20240104]),
        marks=lambda day,codes:{c:10. for c in codes},context=lambda day:(None,None,None,None,.02),
        signal=lambda day:(q,np.arange(5)))
    p.state=AccountState(20240103,{'s':5.},50.,100.)
    p.peak=100.;p.mdd=0.;p.unfilled=.1;p.last_relax=0.;p.last_target=np.array([.5,0,0,.5])
    p._initial_snapshot=p._snapshot(20240101)
    p._snapshots=deque([p._snapshot(20240103)],maxlen=3);p.daily=[{}]
    p.exogenous=lambda:np.zeros(42)
    p._risk=lambda day,weights:(.01,np.array([weights['s'],0,0,1-weights['s']]),0)
    p._held_categories=lambda weights:(np.array([weights['s'],0,0,0,0]),{},0,1-weights['s'])
    a=p.observation()
    p.state=AccountState(20240104,{'s':900.},10000.,19000.)
    p.peak=19000.;p.mdd=.8;p.unfilled=.95;p.last_target=np.ones(4)/4
    b=p.observation()
    np.testing.assert_array_equal(a,b)
    assert a.shape==(62,) and a[42]==pytest.approx(.5) and a[54]==pytest.approx(.1)


def test_post_listing_weekly_start_needs_available_cutoff():
    dates=np.array([20241014,20241015,20241016,20241017,20241018,
                    20241021,20241022,20241023,20241024,20241025,20241028])
    signals,end=calendar(dates,20241021,20241028,lambda d:True)
    assert dates[signals[0]-1]==20241017
    assert dates[signals[0]]==20241018
    assert dates[signals[0]+1]==20241021


def test_five_state_hmm_preference_stays_separate_from_budget():
    import pandas as pd
    p=object.__new__(CausalOldHMM);p.day=1
    p.market=SimpleNamespace(dates=np.array([20240103,20240104]),
       context=lambda day:(np.column_stack([np.zeros(60),np.linspace(-.01,.01,60),np.linspace(-.03,.03,60)]),None,.85,None,None))
    p.five_states=pd.DataFrame([dict(date=20240103,fit_cutoff=20231229,frozen_preference=.4)]).set_index('date')
    pref=p.allocation_preference(None)
    assert pref[0]==.4 and pref[1:].sum()==pytest.approx(.6)
