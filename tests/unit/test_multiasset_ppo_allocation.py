import json
from types import SimpleNamespace

import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo import allocation as a


def inputs(n=10):
    return dict(q=np.full(n, 1/n), ranks=np.linspace(0, 1, n),
                previous=np.r_[np.zeros(n+2), 1.],
                scenarios=np.tile(np.r_[np.full(n, -.1), -.01, -.03], (252, 1)),
                probabilities=np.full(252, 1/252), equity_reference=.2,
                single_cap=.15, proposal=np.array([.9, .03, .03, .04]), controlled=True)


def test_controlled_budget_is_exogenous_and_stock_equity_is_free():
    d = inputs()
    out = a.allocate(**d)
    changed = a.allocate(**{**d, 'proposal': np.array([.1, .2, .3, .4])})
    c = out['certificate']
    assert c['budget'] == pytest.approx(.028)
    assert c['budget'] == changed['certificate']['budget']
    assert c['target_cvar'] <= c['budget']+a.TOL
    assert abs(np.sum(out['weights'][:10])-.2) > .001
    assert c['target_turnover'] <= .5+a.TOL
    json.dumps(out, allow_nan=False)


def test_no_hidden_cvar_in_soft_branch():
    d = inputs()
    c = a.allocate(**d)
    s = a.allocate(**{**d, 'controlled': False})
    assert s['certificate']['target_cvar'] > s['certificate']['budget']+.01
    assert np.sum(s['weights'][:10]) > np.sum(c['weights'][:10])+.1


def test_old_holdings_exact_turnover_and_cap():
    d = inputs(20)
    d['q'][:10] = 0.; d['q'][10:] = .1
    d['ranks'][:10] = np.nan
    d['previous'] = np.r_[np.full(10, .07), np.zeros(10), .1, .1, .1]
    d['single_cap'] = .06
    out = a.allocate(**d); w = np.asarray(out['weights']); c = out['certificate']
    assert np.all(w[:10] <= d['previous'][:10]+a.TOL)
    assert w[:20].max() <= .06+a.TOL
    assert c['target_turnover'] == pytest.approx(np.abs(w-d['previous']).sum()/2)
    assert abs(w.sum()-1) < 1e-12


def test_only_minimal_turnover_relaxation():
    d = inputs()
    d['previous'] = np.r_[np.full(10, .1), 0., 0., 0.]
    d['equity_reference'] = 0.
    out = a.allocate(**d); c = out['certificate']
    # Stock losses 10%; bond losses 1%; cash zero: at most 10% stocks.
    assert c['turnover_relaxed']
    assert c['minimum_turnover'] == pytest.approx(.9, abs=2e-6)
    assert c['turnover_cap'] == pytest.approx(.9, abs=2e-6)
    assert c['target_cvar'] <= .01+a.TOL


def test_single_cap_conflict_relaxes_turnover_in_soft_too():
    d = inputs(); d['controlled'] = False
    d['previous'] = np.r_[1., np.zeros(12)]
    d['single_cap'] = .1
    out = a.allocate(**d)
    assert out['certificate']['turnover_relaxed']
    # Bucket contains two stocks in equal proportion, holding no more than .2.
    assert out['certificate']['minimum_turnover'] == pytest.approx(.9, abs=2e-6)


def test_weighted_tail_fractional_boundary():
    assert a.weighted_cvar(np.array([10., 2., -1.]), np.array([.02, .04, .94])) == pytest.approx(5.2)


@pytest.mark.parametrize('seed', range(6))
def test_variable_scenarios_independent_discrete_tail(seed):
    rng = np.random.default_rng(seed)
    d = inputs(30)
    d['scenarios'] = rng.normal(0., .02, (252, 32))
    d['probabilities'] = rng.dirichlet(np.ones(252))
    d['proposal'] = rng.dirichlet(np.ones(4))
    d['q'][:5] = 0.; d['q'][5:] = 1/25
    d['previous'] = rng.dirichlet(np.ones(33))
    out = a.allocate(**d)
    losses = -d['scenarios'] @ out['weights'][:-1]
    # Independent RU minimization over every candidate quantile.
    values = [v + np.maximum(losses-v, 0) @ d['probabilities']/.05 for v in losses]
    assert out['certificate']['target_cvar'] == pytest.approx(min(values), abs=1e-12)
    assert min(values) <= out['certificate']['budget']+a.TOL
    assert np.all(np.asarray(out['weights'][:5]) <= d['previous'][:5]+a.TOL)


def test_zero_risk_budget_can_force_complete_liquidation():
    d = inputs(); d['equity_reference'] = 0.
    d['scenarios'][:, 10] = 0.
    d['previous'] = np.r_[np.full(10, .1), 0., 0., 0.]
    out = a.allocate(**d)
    assert out['certificate']['minimum_turnover'] == pytest.approx(1., abs=a.TOL)
    assert np.sum(out['weights'][:10]) < a.TOL


def test_lp_numerical_failure_never_relaxes(monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(status=4, success=False)
    monkeypatch.setattr(a, 'linprog', fail)
    with pytest.raises(a.AllocationError, match='no relaxation'):
        a.allocate(**inputs())
    assert len(calls) == 2


def test_qp_numerical_failure_never_relaxes(monkeypatch):
    import clarabel
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError('injected failure')
    monkeypatch.setattr(clarabel, 'DefaultSolver', fail)
    with pytest.raises(a.AllocationError, match='no relaxation'):
        a.allocate(**inputs())
    assert len(calls) == 2


@pytest.mark.parametrize('bad_field', ['gap_abs', 'gap_rel', 'r_dual', 'r_prim'])
def test_qp_feasible_but_not_optimal_is_rejected(monkeypatch, bad_field):
    import clarabel
    from scipy import sparse
    calls = []
    class Solver:
        def __init__(self, *args):
            calls.append(1)

        def solve(self):
            data = dict(status='AlmostSolved', x=[0.], r_dual=0., r_prim=0.,
                        obj_val=0., obj_val_dual=0.)
            if bad_field in data:
                data[bad_field] = 1e-4
            return SimpleNamespace(**data)

        def get_info(self):
            data = dict(gap_abs=0., gap_rel=0.)
            if bad_field in data:
                data[bad_field] = 1e-4
            return SimpleNamespace(**data)
    monkeypatch.setattr(clarabel, 'DefaultSolver', Solver)
    with pytest.raises(a.AllocationError, match='no relaxation'):
        a._qp(sparse.eye(1, format='csc'), np.zeros(1),
              sparse.csc_matrix([[-1.]]), np.zeros(1),
              sparse.csc_matrix((0, 1)), np.zeros(0))
    assert len(calls) == 2


def test_certificate_preserves_optimality_precision():
    c = a.allocate(**inputs())['certificate']
    for stage in c['solver_precision']:
        final = stage[-1]
        for name in ('gap_abs', 'gap_rel', 'r_dual', 'r_prim'):
            assert 0 <= final[name] <= c['optimality_tolerance'] == 1e-7


def test_nearest_categories_then_stock_score():
    d = inputs(5); d['controlled'] = False
    d['proposal'] = np.array([.3, .1, .1, .5])
    out = a.allocate(**d)
    assert np.max(np.abs(out['certificate']['category_weights']-d['proposal'])) < 2e-5
    # With fixed total stock weight and no active caps: score/200 + common offset.
    assert np.diff(out['weights'][:5]) == pytest.approx(np.diff(d['ranks'])/200, abs=2e-6)


@pytest.mark.parametrize('field,value', [('single_cap', 0), ('equity_reference', 1.1),
    ('probabilities', np.zeros(252)), ('scenarios', np.zeros((251, 12))),
    ('proposal', np.array([1., 1., 0., 0.]))])
def test_invalid_inputs(field, value):
    d = inputs(); d[field] = value
    with pytest.raises(ValueError):
        a.allocate(**d)

