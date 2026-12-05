from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.multiasset_ppo.five_state_ppo import FiveStatePPOEnvironment, replace_probabilities
from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv
from cvar_portfolio.multiasset_ppo.policy import ActorCritic, ObservationNormalizer
from cvar_portfolio.multiasset_ppo.training import PPOConfig, save_checkpoint, load_checkpoint


def test_only_three_probabilities_replaced():
    old = np.arange(42, dtype=np.float32)
    new = replace_probabilities(old, [.1, .2, .3, .25, .15])
    assert len(new) == 44
    np.testing.assert_array_equal(old[:36], new[:36])
    np.testing.assert_array_equal(old[39:], new[41:])
    np.testing.assert_allclose(new[36:41], [.1, .2, .3, .25, .15])
    for bad in ([.2]*3, [.2]*4+[.3], [np.nan]*5):
        with pytest.raises(ValueError):replace_probabilities(old,bad)


def test_observation_reads_previous_day_and_does_not_mutate_risk_inputs(monkeypatch):
    old = np.arange(42, dtype=np.float32)
    monkeypatch.setattr(PortfolioEnv, 'exogenous', lambda self:old)
    e = object.__new__(FiveStatePPOEnvironment)
    e.day = 2
    original_probs = np.array([[.1,.2,.7]]*3)
    e.market = SimpleNamespace(dates=np.array([20240102,20240103,20240104]),probs=original_probs.copy())
    e.five_states = pd.DataFrame([[20231229,1.,0,0,0,0],[20231229,0,0,0,0,1.]],
        index=[20240103,20240104],columns=['fit_cutoff', *[f'p_{i}' for i in range(5)]])
    e.exogenous_names = [str(i) for i in range(42)]
    np.testing.assert_array_equal(e.exogenous()[36:41],[1,0,0,0,0])
    e.five_states.loc[20240104,'p_0']=999
    np.testing.assert_array_equal(e.exogenous()[36:41],[1,0,0,0,0])
    np.testing.assert_array_equal(e.market.probs,original_probs)
    e.five_states.loc[20240103,'fit_cutoff']=20240103
    with pytest.raises(ValueError):e.exogenous()


def test_64_input_wide_checkpoint_restores_exact_predictions(tmp_path):
    import torch
    policy=ActorCritic(64,128,64)
    assert sum(p.numel() for p in policy.parameters())==33415
    normalizer=ObservationNormalizer(64)
    normalizer.update(np.random.default_rng(42).normal(size=(15,64)))
    optimizer=torch.optim.Adam(policy.parameters())
    path=tmp_path/'checkpoint-01.pt'
    save_checkpoint(path,policy,normalizer,optimizer,config=PPOConfig(hidden_width_1=128,hidden_width_2=64),completed_episodes=1,diagnostics=[])
    restored,norm,_,_=load_checkpoint(path,restore_rng=False)
    x=np.random.default_rng(43).normal(size=64)
    np.testing.assert_array_equal(normalizer.transform(x),norm.transform(x))
    with torch.no_grad():
        a=policy.act(torch.from_numpy(normalizer.transform(x)),deterministic=True)
        b=restored.act(torch.from_numpy(norm.transform(x)),deterministic=True)
    for first,second in zip(a,b):torch.testing.assert_close(first,second,rtol=0,atol=0)
    assert FiveStatePPOEnvironment.retain_old_bonds is False
    assert FiveStatePPOEnvironment.strict_turnover is False
