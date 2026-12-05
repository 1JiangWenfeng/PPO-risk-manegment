from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from cvar_portfolio.multiasset_ppo.policy import ActorCritic, ObservationNormalizer
from cvar_portfolio.multiasset_ppo.training import PPOConfig, load_checkpoint
from cvar_portfolio.multiasset_ppo.expert_mixture_policy import GatePolicy, mixing_weights
from cvar_portfolio.multiasset_ppo.expert_mixture_registry import validate_route, fingerprint, ExpertRegistry
from cvar_portfolio.multiasset_ppo.expert_mixture_environment import RiskExpertEnvironment, MixtureEnvironment, risk_reward
from cvar_portfolio.multiasset_ppo.expert_mixture_training import train, load_gate
from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldPPO


def test_parameter_counts_and_action_probabilities():
    torch.set_num_threads(1)
    expert, gate = ActorCritic(62,128,64), GatePolicy()
    assert sum(p.numel() for p in expert.parameters()) == 32903
    assert sum(p.numel() for p in gate.parameters()) == 6101
    x = torch.zeros(5,77)
    z, logp, _ = gate.act(x)
    assert z.shape == (5,2)
    np.testing.assert_allclose(torch.exp(gate.evaluate_actions(x,z)[0]-logp).detach(),1)
    for logits in ([0,0],[1e6,-1e6],[-1e6,-1e6]):
        w=mixing_weights(logits)
        assert w.sum()==pytest.approx(1) and np.all(w>=0) and np.isfinite(w).all()
    with pytest.raises(ValueError):mixing_weights([1,2,3])


@pytest.mark.parametrize('nav,mdd,old',[(110,.0,.0),(90,.1,0),(95,.1,.1)])
def test_reward_changes_only_drawdown_penalty(nav,mdd,old):
    base=math.log(nav/100)-.5*(mdd-old)
    assert risk_reward(nav,100,mdd,old,.5)==base
    assert risk_reward(nav,100,mdd,old,2.)==pytest.approx(base-1.5*(mdd-old))


def test_execution_year_routing_and_future_rejection():
    validate_route(2026,20260105,20251230,20251230)
    with pytest.raises(ValueError):validate_route(2025,20260105,20251230,20251230)
    with pytest.raises(ValueError):validate_route(2022,20220104,20211230,20231228)


def test_shared_observation_and_mixture(monkeypatch):
    env=object.__new__(MixtureEnvironment)
    env.day=1; env.k=0;env.signals=[1,3];env.last_mixing=np.ones(3)/3
    env.market=SimpleNamespace(dates=np.array([20221229,20221230,20230103,20230106]),probs=np.ones((4,3))/3)
    obs=np.arange(62,dtype=np.float32)
    proposals=np.array([[.1,.4,.2,.3],[.4,.3,.2,.1],[.7,.1,.1,.1]])
    calls=[]
    def compute(raw,**kw):
        calls.append((raw.copy(),kw));return proposals,[]
    env.registry=SimpleNamespace(proposals=compute)
    monkeypatch.setattr(RiskExpertEnvironment,'observation',lambda self:obs)
    env.mode='equal'
    actual=env.allocation_preference([0,0])
    np.testing.assert_allclose(actual,proposals.mean(0))
    np.testing.assert_array_equal(calls[0][0],obs)
    assert calls[0][1]==dict(execution=20230103,cutoff=20221229)
    env.mode='conservative';np.testing.assert_array_equal(env.allocation_preference(None),proposals[0])
    assert env.observation().shape==(77,)
    env.k=2
    assert not env.observation().any()  # no unavailable next-year expert at terminal state


class TinyEnv:
    signals=range(4)
    registry=SimpleNamespace(verify_frozen=lambda:None)
    def __init__(self,dim):self.dim=dim
    def reset(self):self.i=0;return np.zeros(self.dim,dtype=np.float32)
    def step(self,z):
        self.i+=1
        obs=np.full(self.dim,self.i/10,dtype=np.float32)
        reward=float(.01-np.square(z).sum()*.001)
        return obs,reward,self.i==4,dict(target_cvar=.01,budget=.02,turnover_relaxation=0.)


@pytest.mark.parametrize('gate',[False,True])
def test_checkpoint_resume_exact_and_type_isolation(tmp_path,gate):
    cfg=PPOConfig(episodes=3,epochs=2,cpu_threads=1,hidden_width_1=32 if gate else 128,
                  hidden_width_2=16 if gate else 64)
    dim=77 if gate else 62
    a=train(TinyEnv(dim),tmp_path/'a',cfg,gate=gate,identity={'data':'frozen'})
    b=train(TinyEnv(dim),tmp_path/'b',cfg,gate=gate,identity={'data':'frozen'},
            resume=tmp_path/'a/checkpoint-01.pt')
    assert fingerprint(a.policy,a.normalizer)==fingerprint(b.policy,b.normalizer)
    if gate:
        p,n,_,_=load_gate(tmp_path/'a/checkpoint-03.pt')
        assert fingerprint(p,n)==fingerprint(a.policy,a.normalizer)
        with pytest.raises((RuntimeError,ValueError,KeyError)):
            load_checkpoint(tmp_path/'a/checkpoint-03.pt')
    else:
        with pytest.raises(ValueError):load_gate(tmp_path/'a/checkpoint-03.pt')


def test_registry_detects_frozen_normalizer_mutation():
    p=ActorCritic(62,8,8);n=ObservationNormalizer(62)
    reg=ExpertRegistry({});reg.loaded[(2022,'balanced')]=(p,n,fingerprint(p,n))
    reg.verify_frozen()
    n.update(np.ones((2,62)))
    with pytest.raises(ValueError):reg.verify_frozen()


def test_lazy_expert_loading_does_not_change_gate_rng(tmp_path,monkeypatch):
    import hashlib
    from cvar_portfolio.multiasset_ppo import expert_mixture_registry as module
    path=tmp_path/'expert.pt';path.write_bytes(b'frozen test bytes')
    def fake_load(path,restore_rng):
        assert not restore_rng
        return ActorCritic(62,8,8),ObservationNormalizer(62),None,{'completed_episodes':20}
    monkeypatch.setattr(module,'load_checkpoint',fake_load)
    entries={'2022':{'balanced':dict(checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())}}
    reg=ExpertRegistry(entries)
    torch.manual_seed(10);before=torch.get_rng_state().clone()
    reg._load(2022,'balanced')
    assert torch.equal(before,torch.get_rng_state())
    path.write_bytes(b'tampered')
    with pytest.raises(ValueError):ExpertRegistry(entries)._load(2022,'balanced')
