"""Capital changes must not corrupt PPO's scale-free state features."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from run_report_capital_comparison import CapitalMixin


class ObservationParent:
    def observation(self):
        result=np.arange(62,dtype=np.float32)
        result[46:48]=0
        return result

    def _weights_at(self,day):
        return self.state.previous_nav,{}


class Probe(CapitalMixin,ObservationParent):
    pass


@pytest.mark.parametrize('capital',[1_000_000.,100_000_000.])
def test_reset_and_initial_drawdown_preserve_scale(capital):
    env=Probe()
    env.initial_capital=capital
    env.market=SimpleNamespace(dates=np.array([20231228,20231229]))
    env.signals=[1]
    env.reset_count=0
    obs=env.reset()
    assert env.state.cash==env.state.previous_nav==env.peak==capital
    np.testing.assert_array_equal(obs[46:48],[0,0])
    env.state=SimpleNamespace(previous_nav=capital*.9)
    obs=env.observation()
    np.testing.assert_allclose(obs[46:48],[.1,.1])
    np.testing.assert_array_equal(obs[:46],np.arange(46,dtype=np.float32))
    np.testing.assert_array_equal(obs[48:],np.arange(48,62,dtype=np.float32))
    # Once the existing causal historical peak is available it remains authoritative.
    env.daily=[{},{}]
    np.testing.assert_array_equal(env.observation()[46:48],[0,0])
