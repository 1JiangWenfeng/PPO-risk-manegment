"""Degenerate economic problems keep their original constraints and certificates."""
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest

from cvar_portfolio.q5_multiasset.allocation import project
from cvar_portfolio.q5_multiasset.audit_risk import certificate
from cvar_portfolio.q5_multiasset.contracts import AllocationProblem, ResearchError
from cvar_portfolio.q5_multiasset.solver import assemble_qp, solve_qp
from test_q5ma_allocation import problem


def degenerate_problem(tiny=False, budget=None):
    # Many zero/repeated rows reproduce the original certificate degeneracy.
    count = 990 if tiny else 1000
    mapping = np.zeros((2*count+1, 3))
    mapping[:count, 0] = 1/count
    if tiny:
        mapping[:count-1,0]=.001010713563776026
        mapping[count-1,0]=.00040428542551050226
    mapping[-1, 1] = 1
    lower = np.zeros(len(mapping)); lower[0] = 1.5219170391133777e-13 if tiny else 5e-5
    upper = np.ones(len(mapping)); upper[1] = 0
    upper[count:2*count] = 0
    fixed=np.zeros(len(mapping))
    if tiny:fixed[count]=lower[count]=upper[count]=3.707539646476867e-13
    return AllocationProblem(
        codes=tuple([f's{i}' for i in range(2*count)] + ['bond']),
        classes=('stock',)*(2*count)+('treasury',),
        base=np.array([.013433930276826787,.9865660697231733,0]) if tiny else np.array([.02,.98,0]),
        mapping=mapping, fixed=fixed,
        lower=lower, upper=upper, scenarios=np.full((252,len(mapping)), -.005),
        probabilities=np.full(252,1/252), equity_cap=.6 if tiny else .5, single_cap=.03 if tiny else .01,
        budget=budget, active_categories=(True,True,False))


def target(result):
    return dict(raw_asset_weights=dict(zip(result.codes,result.weights)),
                category_weights=result.category_weights, active_cash=result.cash)


def test_tiny_locked_quantity_passes_original_kkt_without_opening_cash():
    p=degenerate_problem(tiny=True)
    result=project(p)
    assert result.diagnostics['status']=='SOLVED'
    assert len(result.diagnostics['solves'])==1
    assert result.cash==0
    assert result.weights[-1]==pytest.approx(1.,abs=2e-6)
    assert result.diagnostics['solves'][0]['attempts'][-1]['validation']['verified']
    attempts=result.diagnostics['solves'][0]['attempts']
    assert [a['equilibrate_enable'] for a in attempts]==[True,False]
    assert all(a['retry_mode']=='exact_rows' for a in attempts)
    certificate(asdict(p),result.diagnostics,target(result))


@pytest.mark.parametrize('budget',[None,.004])
def test_locked_basket_conflict_is_proven_infeasible_even_with_cash(budget):
    p=degenerate_problem(budget=budget)
    with pytest.raises(ResearchError) as caught:
        project(p)
    assert caught.value.code=='CASH_INFEASIBLE'
    record=caught.value.diagnostics
    assert [s['phase'] for s in record['solves']]==['full','min_cash']
    assert all(s['attempts'][-1]['certificate']['verified'] for s in record['solves'])
    certificate(asdict(p),record)


def test_row_reduction_is_exact_and_retains_negative_constant_inequality():
    from scipy import sparse
    from cvar_portfolio.q5_multiasset.solver import _exact_inequality_rows
    model=assemble_qp(problem(budget=None),'full')
    # Artificial matrix isolates rules; even 1e-15 coefficients are significant.
    rows=np.array([[1,0,0,0],[0,0,0,0],[0,0,0,0],
                   [1e-15,0,0,0],[1,0,0,0],[1,0,0,0],
                   [1,0,0,0],[1+1e-15,0,0,0]],float)
    model.update(A=sparse.csc_matrix(rows),b=np.array([0,0,-1,1,2,1,1,1.]),equality_rows=1)
    selected=_exact_inequality_rows(model['A'],model['b'],1)
    np.testing.assert_array_equal(selected,[0,2,3,5,7])
    result=solve_qp(model)
    np.testing.assert_array_equal(result['model']['b'],model['b'])
    assert result['model']['A']['shape']==[8,4]
    assert result['status']=='PrimalInfeasible'
    for attempt in result['attempts']:
        assert len(attempt['z'])==len(attempt['s'])==8


@pytest.mark.parametrize('damage',['delete_essential','delete_inequality','looser_row',
                                   'setting','mode','version','missing_protocol','dual','slack'])
def test_independent_audit_rejects_reduction_metadata_or_lift_tampering(damage):
    p=degenerate_problem()
    with pytest.raises(ResearchError) as caught:project(p)
    record=deepcopy(caught.value.diagnostics);solve=record['solves'][0]
    attempt=solve['attempts'][-1]
    # A producer must describe the exact solve even if the original KKT still passes.
    if damage=='delete_essential':attempt['row_reduction']['selected_rows'].remove(0)
    elif damage=='delete_inequality':attempt['row_reduction']['selected_rows'].pop()
    elif damage=='looser_row':
        from scipy import sparse
        packed=solve['model']['A'];bounds=np.asarray(solve['model']['b'])
        rows=sparse.csc_matrix((packed['data'],packed['indices'],packed['indptr']),
                               shape=packed['shape']).toarray()
        selected=attempt['row_reduction']['selected_rows']
        i,j=next((i,j) for i in selected[solve['model']['equality_rows']:]
                 for j in range(solve['model']['equality_rows'],len(bounds))
                 if bounds[j]>bounds[i] and np.array_equal(rows[i],rows[j]))
        selected[selected.index(i)]=j;selected.sort()
    elif damage=='setting':attempt['equilibrate_enable']=not attempt['equilibrate_enable']
    elif damage=='mode':attempt['retry_mode']='original'
    elif damage=='version':solve['numerical_protocol']='unrecognized'
    elif damage=='missing_protocol':solve.pop('numerical_protocol')
    else:
        selected=attempt['row_reduction']['selected_rows']
        omitted=next(i for i in range(len(solve['model']['b'])) if i not in selected)
        attempt['z' if damage=='dual' else 's'][omitted]+=1e-13
        if damage=='dual':solve['z']=attempt['z']
    with pytest.raises(ValueError):certificate(asdict(p),record)


def test_cash_minimum_and_deviation_are_verified_in_original_coordinates():
    p=problem(budget=.004)
    result=project(p)
    assert result.cash==pytest.approx(.2,abs=2e-8)
    for solve in result.diagnostics['solves']:
        assert len(solve['attempts'])<=2
        assert solve['model']['A']['shape'][0]==len(solve['z'])
    minimum=result.diagnostics['solves'][1]['attempts'][-1]['validation']
    attempts=result.diagnostics['solves'][1]['attempts']
    assert [a['retry_mode'] for a in attempts]==['exact_rows','original']
    assert max(minimum[k] for k in ('feasibility','dual_cone','stationarity','absolute_gap'))<=1e-9
    assert result.cash<=result.diagnostics['minimum_cash']+1e-8+1e-10
    certificate(asdict(p),result.diagnostics,target(result))


def test_legacy_certificate_keeps_independent_mathematical_validation():
    p=problem(budget=.004);result=project(p);record=deepcopy(result.diagnostics)
    for solve in record['solves']:
        solve.pop('numerical_protocol')
        for attempt in solve['attempts']:
            attempt.pop('retry_mode');attempt.pop('equilibrate_enable')
            attempt.pop('row_reduction',None)
    certificate(asdict(p),record,target(result))
    record['solves'][-1]['attempts'][-1]['z'][0]+=1
    with pytest.raises(ValueError):certificate(asdict(p),record,target(result))


def test_exact_row_proof_uses_validated_original_matrix_with_independent_ulp_reconstruction():
    p=problem(codes=('s1','s2','bond','gold'),classes=('stock','stock','treasury','gold'),
              mapping=np.array([[.5,0,0],[.5,0,0],[0,1,0],[0,0,1]]),
              fixed=np.zeros(4),lower=np.zeros(4),upper=np.ones(4),
              scenarios=np.tile([-.02,-.02,-.005,-.01],(252,1)),budget=None)
    result=project(p)
    independent=asdict(p)
    independent['mapping'][0,0]=np.nextafter(.5,1.)
    independent['mapping'][1,0]=np.nextafter(.5,0.)
    # The original solver matrix remains exact; independent economic arithmetic
    # may differ within its existing tolerance without changing the row proof.
    certificate(independent,result.diagnostics,target(result))
