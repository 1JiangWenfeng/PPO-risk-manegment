from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.safety_critic import loss_label,training_masks,branch_from,fit,probabilities,SafetyCritic
from cvar_portfolio.q5_multiasset.contracts import AccountState


def test_label_is_loss_from_origin_not_peak_drawdown():
    y,loss=loss_label(np.r_[np.full(10,110.),np.full(10,100.)],100.)
    assert y==0 and loss==0
    y,loss=loss_label(np.r_[np.full(19,101.),95.],100.)
    assert y==1 and loss==pytest.approx(.05)
    with pytest.raises(ValueError):loss_label(np.ones(19),1)


def test_mature_group_split_purges_overlapping_labels():
    execution=np.array([20221201,20221215,20230103,20230103,20231220])
    cut=np.array([20221129,20221213,20221229,20221229,20231218])
    exit=np.array([20221228,20230112,20230201,20230201,20240119])
    tr,va=training_masks(execution,cut,exit,2024,20231228)
    np.testing.assert_array_equal(tr,[True,False,False,False,False])
    np.testing.assert_array_equal(va,[False,False,True,True,False])


def test_branch_does_not_share_mutable_account_objects():
    state=AccountState(20220101,{'s':3.},100.,130.)
    original=SimpleNamespace(day=5,market=SimpleNamespace(dates=np.arange(100)),state=state,
        _snapshots=deque([{'state':state}]),_initial_snapshot={'state':state},
        last_target=np.ones(4)/4,last_proposal=np.ones(4)/4)
    branch=branch_from(original)
    branch.state.units['s']=8
    branch._initial_snapshot['state'].units['s']=10
    branch.last_target[0]=1
    assert original.state.units['s']==3 and original.last_target[0]==.25
    assert branch.end==25 and branch.market is original.market


def test_fit_never_uses_excluded_rows_and_frozen_scaling():
    rng=np.random.default_rng(3);x=rng.normal(size=(40,66)).astype(np.float32)
    y=np.tile([0,1],20);tr=np.arange(40)<24;va=(np.arange(40)>=24)&(np.arange(40)<32)
    config=dict(seed=42,epochs=3,minimum_class_samples=5,batch_size=8,learning_rate=.001)
    a,ma=fit(x,y,tr,va,config)
    changed=x.copy();changed[32:]=10000
    changed_y=y.copy();changed_y[32:]=1-changed_y[32:]
    b,mb=fit(changed,changed_y,tr,va,config)
    np.testing.assert_array_equal(probabilities(a,x,ma),probabilities(b,x,mb))
    np.testing.assert_allclose(ma['mean'],x[tr].mean(0))
    assert ma['parameters']==2689
    with pytest.raises(ValueError):fit(x,np.zeros(40),tr,va,config)
