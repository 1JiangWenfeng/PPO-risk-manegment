from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.forward_risk_samples import (
    pressure_flags,clone_window,ForwardDriver,InitialPreferenceMixin)


def test_pressure_channels_and_no_future_input():
    x=np.zeros(62)
    assert not any(pressure_flags(x).values())
    for index,value,name in [(38,.5,'hmm_stress'),(5,.1,'stock_drawdown'),
                             (17,.1,'gold_drawdown'),(46,.05,'account_drawdown')]:
        z=x.copy();z[index]=value
        assert pressure_flags(z)[name] and sum(pressure_flags(z).values())==1
    x[47]=.9  # lifetime maximum drawdown is not current drawdown
    assert not any(pressure_flags(x).values())
    with pytest.raises(ValueError):pressure_flags(np.zeros(66))


def test_window_copies_account_and_context_and_excludes_terminal_signal():
    class Env:
        def __init__(self,**kw):self.__dict__.update(kw)
    original=Env(day=5,end=50,signals=np.array([0,5,10,15,20,25,30]),
        state={'units':{'a':2}},_snapshots=deque([{'value':3}]),_initial_snapshot={'value':4},
        last_mixing=np.ones(3)/3,_mixture_evidence={'mix':[1,2]},_exogenous={5:np.ones(3)},
        market=object(),daily=[1],decisions=[1],k=1,record_dir='reference')
    branch=clone_window(original)
    np.testing.assert_array_equal(branch.signals,[5,10,15,20])
    assert branch.end==25 and branch.k==0 and not branch.daily and branch.record_dir is None
    branch.state['units']['a']=100;branch.last_mixing[0]=1
    branch._snapshots[0]['value']=99;branch._exogenous[6]=0
    assert original.state['units']['a']==2 and original._snapshots[0]['value']==3
    assert original.last_mixing[0]==pytest.approx(1/3) and 6 not in original._exogenous
    assert branch.market is original.market
    with pytest.raises(ValueError):clone_window(original,horizon=46)


def test_override_first_action_only_and_preserves_gate_context_update():
    class Base:
        def allocation_preference(self,z):
            self.calls+=1;return np.array([.1,.2,.3,.4])
        def observation(self):return np.ones(62)
    class Env(InitialPreferenceMixin,Base):pass
    env=Env();env.k=0;env.calls=0;env.signals=[1,6];env.first_preference=np.ones(4)/4
    np.testing.assert_array_equal(env.allocation_preference(None),np.ones(4)/4)
    env.k=1
    np.testing.assert_array_equal(env.allocation_preference(None),[.1,.2,.3,.4])
    assert env.calls==2
    env.k=2
    np.testing.assert_array_equal(env.observation(),np.zeros(62))


def test_forward_driver_uses_execution_year_and_branch_state():
    class Policy:
        def act(self,x,deterministic):return (x[:1],)
    class Norm:
        def transform(self,x):return x
    driver=ForwardDriver({2023:(Policy(),Norm())},{'2023':{'last_training_date':20221229}})
    env=SimpleNamespace(day=1,market=SimpleNamespace(dates=np.array([20221229,20221230,20230103])),
        observation=lambda:np.array([7.],np.float32))
    a,v=driver.action(env)
    assert a[0]==7 and v['year']==2023
    env.observation=lambda:np.array([2.],np.float32)
    assert driver.action(env)[0][0]==2
    driver.boundaries['2023']['last_training_date']=20230101
    with pytest.raises(ValueError,match='future policy'):driver.action(env)
