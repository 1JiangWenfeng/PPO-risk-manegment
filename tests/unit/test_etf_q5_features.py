"""Formula parity and causality tests against the locally verified reference."""
from pathlib import Path
import numpy as np
import pytest
from cvar_portfolio.etf_q5_features import factor_panel,make_views,load_reference,EXCLUDED
BUNDLE=Path(__file__).resolve().parents[2]/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'
pytestmark=pytest.mark.skipif(not BUNDLE.exists(),reason='local read-only Q5 reference absent')


def sample(n=300,m=55):
    rng=np.random.default_rng(8);c=100*np.exp(np.cumsum(rng.normal(0,.01,(n,m)),axis=0));o=c*np.exp(rng.normal(0,.002,c.shape));v=rng.uniform(1e5,2e5,c.shape)
    return dict(close=c,open=o,high=np.maximum(c,o)*1.005,low=np.minimum(c,o)*.995,volume=v,amt=v*c),c,np.mean(c,axis=1)


def test_all_89_formulas_match_reference():
    full,vwap,bm=sample();ok=np.ones(vwap.shape,bool);ids,x=factor_panel(full,vwap,bm,ok,BUNDLE);f,e,_=load_reference(BUNDLE)
    assert len(ids)==89 and not set(ids)&set(EXCLUDED)
    engine=f.Factor45Engine(full,np.arange(vwap.shape[1]),vwap,np.full(vwap.shape,np.nan),bm,prepared=True);extras=e.Factor91Extra(full,np.full(vwap.shape,np.nan));old=np.empty_like(x)
    for t in range(len(vwap)):
        day=engine.at(t)
        for j,k in enumerate(ids):
            if k in f.FROZEN_IDS:old[t,:,j]=day[f.FROZEN_IDS.index(k)]
    for j,k in enumerate(ids):
        if k not in f.FROZEN_IDS:old[:,:,j]=extras.factor(k)
    np.testing.assert_allclose(x,old,rtol=1e-4,atol=1e-5,equal_nan=True)


def test_prefix_and_ineligible_asset_isolation():
    full,vwap,bm=sample(280,20);ok=np.ones(vwap.shape,bool);ok[:,-1]=False
    ids,x=factor_panel(full,vwap,bm,ok,BUNDLE)
    _,pre=factor_panel({k:v[:265] for k,v in full.items()},vwap[:265],bm[:265],ok[:265],BUNDLE)
    np.testing.assert_allclose(pre,x[:265],equal_nan=True)
    perturbed={k:v.copy() for k,v in full.items()}
    for v in perturbed.values():v[:,-1]*=99
    vw=vwap.copy();vw[:,-1]*=99
    _,other=factor_panel(perturbed,vw,bm,ok,BUNDLE)
    np.testing.assert_allclose(x[:,:-1],other[:,:-1],equal_nan=True)


def test_views_missingness_and_current_pool_only():
    factors=np.array([[[1.,np.nan],[3.,5.],[100.,100.]]],dtype=np.float32);ok=np.array([[True,True,False]])
    tree,mlp,ix=make_views(factors,ok,BUNDLE)
    np.testing.assert_allclose(tree[:,0],[0,1]);assert np.isnan(tree[0,1])
    np.testing.assert_allclose(mlp,[[ -1,0,1,0],[1,0,1,1]])
    assert ix.tolist()==[[0,0],[0,1]]
