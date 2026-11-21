from dataclasses import replace
import numpy as np
import pytest
from cvar_portfolio.q5_multiasset.contracts import AllocationProblem, ResearchError
from cvar_portfolio.q5_multiasset.allocation import project
from cvar_portfolio.q5_multiasset.solver import assemble_qp, verified_farkas


def problem(**kw):
    args = dict(codes=('stock', 'bond', 'gold'), classes=('stock', 'treasury', 'gold'),
                base=np.array([.2,.6,.2]), mapping=np.eye(3), fixed=np.zeros(3),
                lower=np.zeros(3), upper=np.ones(3),
                scenarios=np.tile([-.02,-.005,-.01], (252,1)),
                probabilities=np.full(252,1/252), equity_cap=1., single_cap=1.,
                budget=.03, active_categories=(True,True,True))
    args.update(kw)
    return AllocationProblem(**args)


def test_feasible_base_unchanged():
    out = project(problem())
    np.testing.assert_allclose(out.weights, [.2,.6,.2], atol=2e-6)
    assert abs(out.cash) < 2e-6


def test_minimum_cash_when_all_invested_assets_exceed_budget():
    out = project(problem(budget=.004))
    assert out.cash == pytest.approx(.2, abs=2e-6)
    assert out.weights[1] == pytest.approx(.8, abs=2e-6)
    assert out.diagnostics['full_infeasible_verified'] is True


def test_stock_caps_are_hard():
    out = project(problem(base=np.array([.8,.1,.1]), equity_cap=.3,single_cap=.2))
    np.testing.assert_allclose(out.weights, [.2,.4,.4], atol=2e-6)


def test_locked_stock_above_cap_is_cash_infeasible():
    p=problem(lower=np.array([.3,0,0]), single_cap=.2)
    with pytest.raises(ResearchError) as err:
        project(p)
    assert err.value.code == 'CASH_INFEASIBLE'


def test_false_farkas_certificate_rejected():
    from scipy.sparse import csc_matrix
    assert not verified_farkas(csc_matrix([[1.],[-1.]]),np.array([1.,0.]),np.ones(2),0)
    assert not verified_farkas(csc_matrix([[1.]]),np.array([-1.]),np.array([0.]),0)


def test_risk_free_problem_has_no_epigraph():
    model = assemble_qp(problem(budget=None), 'full')
    assert model['q'].shape == (4,)
    assert model['P'].format == model['A'].format == 'csc'


def test_100_percent_treasury_and_inactive_gold():
    p = problem(base=np.array([0.,1.,0.]),mapping=np.diag([0.,1.,0.]),
                active_categories=(False,True,False))
    out = project(p)
    np.testing.assert_allclose(out.weights,[0.,1.,0.],atol=2e-6)


def test_weighted_risk_uses_fractional_tail_not_unweighted_mean():
    # Worst stock loss has 3% probability. Remaining tail is zero:
    # CVaR=0.03*0.1*w_stock/0.05=0.06*w_stock, hence cap=0.1.
    r = np.zeros((252,3)); r[:2,0] = -.1
    p = np.full(252,.97/250); p[:2] = .015
    out=project(problem(scenarios=r, probabilities=p,budget=.006))
    np.testing.assert_allclose(out.weights,[.1,.65,.25],atol=2e-6)
    loss=-r @ out.weights
    # Independent threshold representation (not production tail routine).
    risk=min(t+np.dot(p,np.maximum(loss-t,0))/.05 for t in np.unique(loss))
    assert risk <= .006+2e-6


def test_fixed_offbasket_counted_once_in_objective_and_funding():
    p = problem(codes=('new','bond','gold','old'),classes=('stock','treasury','gold','stock'),
                mapping=np.vstack([np.eye(3),np.zeros(3)]),fixed=np.array([0,0,0,.1]),
                lower=np.array([0,0,0,.1]),upper=np.ones(4),
                scenarios=np.tile([-.02,-.005,-.01,-.02],(252,1)))
    out=project(p)
    np.testing.assert_allclose(out.weights,[.1,.6,.2,.1],atol=2e-6)
    np.testing.assert_allclose(out.category_weights,[.2,.6,.2],atol=2e-6)


@pytest.mark.parametrize('change',[
    dict(mapping=np.array([[0,1,0],[1,0,0],[0,0,1]])),
    dict(probabilities=np.r_[.02,np.full(251,.98/251)]),
    dict(base=np.array([.1,.5,.1])),
])
def test_bad_economic_mapping_or_probabilities_rejected(change):
    with pytest.raises(ResearchError) as err:
        project(problem(**change))
    assert err.value.code=='DATA_ERROR'


def test_duplicate_fixed_basket_rejected_by_contract():
    with pytest.raises(ResearchError,match='duplicated'):
        problem(fixed=np.array([.1,0,0]))


def test_numerical_failure_never_opens_cash_and_retries_same_problem(monkeypatch):
    from cvar_portfolio.q5_multiasset import solver
    calls=[]
    def broken(P,q,A,b,cones,settings):
        calls.append((P.toarray(),q.copy(),A.toarray(),b.copy(),settings.max_iter,settings.tol_feas))
        raise RuntimeError('synthetic numerical failure')
    monkeypatch.setattr(solver.clarabel,'DefaultSolver',broken)
    with pytest.raises(ResearchError) as err:
        project(problem(budget=.004))
    assert err.value.code=='NUMERICAL_FAILURE'
    assert not err.value.diagnostics['full_infeasible_verified']
    assert len(calls)==2
    for i in range(4): np.testing.assert_array_equal(calls[0][i],calls[1][i])
    assert [x[4:] for x in calls]==[(200,1e-9),(400,1e-10)]
    assert len(err.value.diagnostics['solves'])==1


def test_fake_infeasible_status_without_certificate_retries_then_fails(monkeypatch):
    from types import SimpleNamespace
    from cvar_portfolio.q5_multiasset import solver
    def fake(P,q,A,b,cones,settings):
        return SimpleNamespace(solve=lambda: SimpleNamespace(status='PrimalInfeasible',x=np.zeros(len(q)),
            z=np.zeros(len(b)),s=np.zeros(len(b)),obj_val=0.,obj_val_dual=0.,r_prim=0.,r_dual=0.,iterations=1))
    monkeypatch.setattr(solver.clarabel,'DefaultSolver',fake)
    with pytest.raises(ResearchError) as err: project(problem(budget=.004))
    assert err.value.code=='NUMERICAL_FAILURE'
    assert len(err.value.diagnostics['solves'])==1
    assert len(err.value.diagnostics['solves'][0]['attempts'])==2


def snapshot_fixture(arm='R1'):
    import json
    import pandas as pd
    from cvar_portfolio.q5_multiasset.contracts import RiskWindow,AccountState
    dates=pd.bdate_range('2022-01-03',periods=253).strftime('%Y%m%d').astype(int).to_numpy()
    codes=('new','old','511010.SH','518880.SH')
    window=RiskWindow(dates[:-1],dates[1:],codes,np.tile([-.01,-.02,-.003,-.005],(252,1)),np.full(252,1/252))
    state=AccountState(int(dates[-1]),{'new':10.,'old':10.},80.,999.)
    snap=dict(date=int(dates[-1]),q={'new':1.},base=[.2,.6,.2],active_categories=(True,True,True),
              prices={c:1. for c in codes},can_buy={c:True for c in codes},can_sell={c:True for c in codes},
              equity_cap=.5,single_cap=.3,budget=.02)
    from pathlib import Path
    cfg=json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    return snap,window,state,cfg


def test_snapshot_actual_mark_lock_bounds_and_exit():
    from cvar_portfolio.q5_multiasset.allocation import make_problem
    snap,window,state,cfg=snapshot_fixture()
    snap['can_sell']['new']=False
    snap['can_buy']['new']=False
    p=make_problem(snap,window,state,cfg,'R1')
    assert p.lower[0]==p.upper[0]==pytest.approx(.1) # actual NAV100, not previous999
    assert p.fixed[0]==0
    assert p.upper[1]==0 # sellable off-basket exits
    snap['can_sell']['old']=False
    p=make_problem(snap,window,state,cfg,'R1')
    assert p.fixed[1]==pytest.approx(.1)
    assert not p.mapping[1].any()
    assert p.codes==window.codes


@pytest.mark.parametrize('mutation', ['price','holding','gold','index','q','date','flag'])
def test_snapshot_invalid_data_fail_closed(mutation):
    from cvar_portfolio.q5_multiasset.allocation import make_problem
    snap,window,state,cfg=snapshot_fixture()
    if mutation=='price': snap['prices']['new']=np.nan
    if mutation=='holding': state=replace(state,units={'missing':1.})
    if mutation=='gold': snap['active_categories']=(True,True,False)
    if mutation=='index': window=replace(window,codes=('new','old','CBA00621','518880.SH'))
    if mutation=='q': snap['q']={}
    if mutation=='date': snap['date']+=1
    if mutation=='flag': snap['can_sell']['new']='False'
    with pytest.raises(ResearchError) as err: make_problem(snap,window,state,cfg,'R1')
    assert err.value.code=='DATA_ERROR'


def test_b0_uses_index_b1_uses_etf_and_no_gold():
    from cvar_portfolio.q5_multiasset.allocation import make_problem
    snap,window,state,cfg=snapshot_fixture()
    snap.update(base=[.2,.8,0],budget=None,active_categories=(True,True,False))
    p=make_problem(snap,window,state,cfg,'B1')
    assert p.mapping[:,2].sum()==0 and p.budget is None
    window=replace(window,codes=('new','old','CBA00621','518880.SH'))
    for key in ('prices','can_buy','can_sell'): snap[key]['CBA00621']=snap[key].pop('511010.SH')
    p=make_problem(snap,window,state,cfg,'B0')
    assert p.mapping[2,1]==1


def test_primal_status_alone_and_bad_dual_not_accepted(monkeypatch):
    from types import SimpleNamespace
    from cvar_portfolio.q5_multiasset import solver
    def fake(P,q,A,b,cones,settings):
        return SimpleNamespace(solve=lambda: SimpleNamespace(status='AlmostSolved',x=np.zeros(len(q)),
            z=np.zeros(len(b)),s=np.zeros(len(b)),obj_val=0.,obj_val_dual=0.,r_prim=0.,r_dual=0.,iterations=1))
    monkeypatch.setattr(solver.clarabel,'DefaultSolver',fake)
    with pytest.raises(ResearchError) as err: project(problem())
    assert err.value.code=='NUMERICAL_FAILURE'




def test_cash_lp_matches_independent_asset_space_highs():
    from scipy.optimize import linprog
    # Independent formulation uses individual asset weights, not production
    # category variables or its assembler. No cached production evidence used.
    rng=np.random.default_rng(17)
    r=-rng.uniform(.003,.02,size=(252,3))
    p=problem(scenarios=r,budget=.004)
    out=project(p)
    # Variables: three asset weights, cash, eta, 252 excess losses.
    cost=np.zeros(257);cost[3]=1
    riskrows=np.zeros((252,257));riskrows[:,:3]=-r; riskrows[:,4]=-1
    riskrows[:,5:]=-np.eye(252)
    budgetrow=np.zeros((1,257));budgetrow[0,4]=1;budgetrow[0,5:]=p.probabilities/.05
    funding=np.zeros((1,257));funding[0,:4]=1
    lp=linprog(cost,A_ub=np.vstack([riskrows,budgetrow]),b_ub=np.r_[np.zeros(252),p.budget],
               A_eq=funding,b_eq=[1.],bounds=[(0,1)]*4+[(None,None)]+[(0,None)]*252,method='highs')
    assert lp.success
    assert out.cash==pytest.approx(lp.fun,abs=2e-8)
    minimum=out.diagnostics['minimum_cash']
    assert out.cash<=minimum+1e-8+1e-10


def test_diagnostics_reconstructable_and_strict_json():
    import json
    from scipy.sparse import csc_matrix
    out=project(problem(budget=.004))
    json.dumps(out.diagnostics,allow_nan=False)
    assert [s['phase'] for s in out.diagnostics['solves']]==['full','min_cash','deviation']
    first=out.diagnostics['solves'][0]
    a=first['model']['A']
    matrix=csc_matrix((a['data'],a['indices'],a['indptr']),shape=a['shape'])
    cert=first['attempts'][-1]['certificate']
    z=np.array(cert['normalized_z'])
    assert np.max(np.abs(matrix.T @ z))<=2e-6
    assert np.dot(first['model']['b'],z)<-2e-6
    for solve in out.diagnostics['solves']:
        assert solve['model']['P']['shape']==[257,257]
        assert all(k in solve['attempts'][-1] for k in ('x','z','s','primal_objective','dual_objective'))


def test_equity_aggregate_cap_with_two_stocks():
    p=problem(codes=('s1','s2','bond','gold'), classes=('stock','stock','treasury','gold'),
              mapping=np.array([[.6,0,0],[.4,0,0],[0,1,0],[0,0,1]]),
              fixed=np.zeros(4),lower=np.zeros(4),upper=np.ones(4),
              scenarios=np.tile([-.01,-.01,-.003,-.005],(252,1)),
              base=np.array([.7,.2,.1]),equity_cap=.3,single_cap=.2)
    out=project(p)
    np.testing.assert_allclose(out.weights,[.18,.12,.4,.3],atol=2e-6)


def test_single_asset_reference_exempts_strategy_caps():
    from cvar_portfolio.q5_multiasset.allocation import make_problem
    snap,window,state,cfg=snapshot_fixture()
    snap.update(base=[1.,0.,0.],active_categories=(True,False,False),budget=None,
                single_cap=.01,equity_cap=.02)
    p=make_problem(snap,window,state,cfg,'S')
    assert p.single_cap==p.equity_cap==1.
    np.testing.assert_allclose(project(p).weights,[1.,0.,0.,0.],atol=2e-6)


def test_true_simple_farkas_and_wrong_model_rejection():
    from scipy.sparse import csc_matrix
    a=csc_matrix([[1.],[-1.]])
    assert verified_farkas(a,np.array([0.,-1.]),np.ones(2),0)
    assert not verified_farkas(a,np.array([1.,0.]),np.ones(2),0)
    assert not verified_farkas(a,np.array([0.,-1.]),np.array([1.,-1.]),0)
    assert not verified_farkas(a,np.array([0.,-1.]),np.array([np.nan,1.]),0)


def test_irreducible_locked_risk_remains_cash_infeasible():
    p=problem(codes=('new','bond','gold','old'),classes=('stock','treasury','gold','stock'),
              mapping=np.vstack([np.eye(3),np.zeros(3)]),fixed=np.array([0,0,0,.1]),
              lower=np.array([0,0,0,.1]),upper=np.ones(4),
              scenarios=np.tile([-.02,-.005,-.01,-.1],(252,1)),budget=.004)
    with pytest.raises(ResearchError) as err: project(p)
    assert err.value.code=='CASH_INFEASIBLE'
    assert err.value.diagnostics['full_infeasible_verified']
    assert [s['phase'] for s in err.value.diagnostics['solves']]==['full','min_cash']
