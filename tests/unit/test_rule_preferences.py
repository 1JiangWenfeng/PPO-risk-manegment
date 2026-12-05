import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.rule_preferences import equal_risk_weights,rule_preference,weighted_covariance

def test_erc_diagonal_equals_inverse_vol_and_scale_invariance():
    c=np.diag([.04,.01,.09]);w,rc=equal_risk_weights(c)
    expected=1/np.sqrt(np.diag(c));expected/=expected.sum()
    np.testing.assert_allclose(w,expected,atol=1e-8)
    np.testing.assert_allclose(rc,1/3,atol=1e-7)
    np.testing.assert_allclose(equal_risk_weights(c*100)[0],w,atol=1e-10)

def test_correlations_change_erc_and_raw_contributions_balance():
    c=np.array([[4.,1.5,.2],[1.5,1.,.1],[.2,.1,2.]])
    w,_=equal_risk_weights(c);rc=w*(c@w)/(w@c@w)
    np.testing.assert_allclose(rc,1/3,atol=1e-7)
    inverse=1/np.sqrt(np.diag(c));inverse/=inverse.sum()
    assert np.max(np.abs(w-inverse))>.01

def test_weighted_scenarios_and_cash_preferences():
    rng=np.random.default_rng(7);r=rng.normal(size=(252,3));p=np.arange(1,253,dtype=float);p/=p.sum()
    cov=weighted_covariance(r,p);center=r-p@r
    np.testing.assert_allclose(cov,sum(p[i]*np.outer(center[i],center[i]) for i in range(252)))
    for kind in ['fixed25','inverse_vol','risk_parity']:
        w,meta=rule_preference(kind,r,p);assert w[-1]==.25 and np.all(w>0)
        assert w.sum()==pytest.approx(1)
    with pytest.raises(ValueError):weighted_covariance(np.zeros((252,3)),p)
