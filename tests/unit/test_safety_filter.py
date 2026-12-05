import numpy as np
import pytest
from cvar_portfolio.multiasset_ppo.safety_filter import split_three,calibrate,apply_calibration,choose_order


def test_temporal_calibration_purges_each_boundary():
    execution=np.array([20221201,20221220,20230103,20230620,20230703,20231220])
    cutoff=np.array([20221129,20221218,20221229,20230618,20230629,20231218])
    exit=np.array([20221228,20230117,20230201,20230717,20230801,20240118])
    tr,va,ca=split_three(execution,cutoff,exit,2024,20231228)
    assert np.flatnonzero(tr).tolist()==[0]
    assert np.flatnonzero(va).tolist()==[2]
    assert np.flatnonzero(ca).tolist()==[4]


def test_calibration_preserves_ranking_and_uses_only_given_labels():
    p=np.linspace(.02,.98,30);y=np.r_[np.zeros(20),np.ones(10)];dates=np.arange(30)
    cal=calibrate(p,y,dates);q=apply_calibration(p,cal)
    assert cal['filter_enabled'] and np.all(np.diff(q)>=0)
    assert np.isfinite(q).all() and np.all((q>=0)&(q<=1))
    np.testing.assert_array_equal(q,apply_calibration(p,calibrate(p,y,dates)))


def test_sparse_calibration_disables_filter_instead_of_asserting_safety():
    cal=calibrate(np.linspace(.01,.8,20),np.zeros(20),np.arange(20))
    assert not cal['filter_enabled'] and cal['slope']==0
    assert np.ptp(apply_calibration(np.array([.01,.99]),cal))==0


def test_filter_prefers_minimal_change_and_has_no_unsafe_fallback():
    w=np.array([.25,.25,.25,.25]);choices=np.array([w,[.1,.5,.1,.3],[.3,.2,.2,.3]])
    assert choose_order(w,choices,[.7,.1,.2])==[2,1]
    assert choose_order(w,choices,[.7,.5,.9])==[]
    assert choose_order(w,choices,[.1,.2,.3])[0]==0
