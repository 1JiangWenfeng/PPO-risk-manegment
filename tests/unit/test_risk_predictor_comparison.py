import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.risk_predictor_comparison import date_weights,fit,predict,evaluate


def test_anchor_weights_do_not_multiply_pressure_date_importance():
    w=date_weights([1,1,1,2]);np.testing.assert_allclose(w,[1/6,1/6,1/6,.5])


@pytest.mark.parametrize('kind',['linear','mlp','binary'])
def test_excluded_future_data_never_changes_fit(kind):
    rng=np.random.default_rng(2);x=rng.normal(size=(50,66));loss=np.tile([.01,.05],25)
    tr=np.arange(50)<30;va=(np.arange(50)>=30)&(np.arange(50)<40);signals=np.arange(50)
    config=dict(seed=42,ridge_alpha=1.,learning_rate=.001,huber_delta_pp=1.,epochs=3)
    a,ma=fit(x,loss,signals,tr,va,kind,config)
    changed=x.copy();changed[40:]=10000;ly=loss.copy();ly[40:]=.9
    b,mb=fit(changed,ly,signals,tr,va,kind,config)
    np.testing.assert_array_equal(predict(a,ma,x)[0],predict(b,mb,x)[0])
    assert ma['parameters']==(67 if kind=='linear' else 2689)
    np.testing.assert_allclose(ma['mean'],x[tr].mean(0))


def test_probability_and_loss_metrics_are_not_mixed():
    meta=dict(train_mean_loss=.02,train_prevalence=.2)
    a=evaluate([.01,.04],[.015,.035],'mlp',meta,.025)
    assert a['mae_pp']==pytest.approx(.5) and a['recall']==1 and 'brier' not in a
    b=evaluate([.01,.04],[.2,.8],'binary',meta,.5)
    assert b['brier']==pytest.approx(.04) and 'mae_pp' not in b
