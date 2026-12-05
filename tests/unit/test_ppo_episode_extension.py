from dataclasses import replace
import numpy as np
import torch
import pytest
from cvar_portfolio.multiasset_ppo.training import PPOConfig, train_ppo, load_checkpoint
from cvar_portfolio.multiasset_ppo.episode_extension import extend_episodes

class Env:
    def reset(self):
        self.t=0
        return np.array([0.,0.,1.,0.])
    def step(self,z):
        self.t+=1
        return np.array([0.,self.t/8,1.,z[0]]),.001*(z[0]-.2*z[1]**2),self.t==8,{}

def test_extension_matches_continuous_parameters_rng_and_rollouts(tmp_path):
    cfg=PPOConfig(episodes=2,epochs=2,batch_size=4,hidden_width_1=128)
    train_ppo(Env(),tmp_path/'short',config=cfg)
    train_ppo(Env(),tmp_path/'long',config=replace(cfg,episodes=4))
    extend_episodes(Env(),tmp_path/'short/checkpoint-02.pt',tmp_path/'extended',4)
    def eq(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:eq(a[k],b[k])
        elif isinstance(a,(list,tuple)):
            assert len(a)==len(b)
            for x,y in zip(a,b):eq(x,y)
        elif isinstance(a,torch.Tensor):assert torch.equal(a,b)
        elif isinstance(a,np.ndarray):np.testing.assert_array_equal(a,b)
        else:assert a==b
    a=load_checkpoint(tmp_path/'long/checkpoint-04.pt',restore_rng=False)[3]
    b=load_checkpoint(tmp_path/'extended/checkpoint-04.pt',restore_rng=False)[3]
    for k in ['policy','normalizer','optimizer','torch_rng','numpy_rng','python_rng','config']:eq(a[k],b[k])
    for n in [3,4]:
        with np.load(tmp_path/f'long/rollout-{n:02d}.npz') as a,np.load(tmp_path/f'extended/rollout-{n:02d}.npz') as b:
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    with pytest.raises(ValueError,match='larger count'):
        extend_episodes(Env(),tmp_path/'short/checkpoint-02.pt',tmp_path/'bad',2)
