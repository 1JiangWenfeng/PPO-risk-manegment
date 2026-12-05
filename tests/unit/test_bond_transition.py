import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.allocation import allocate, AllocationError, _profile


def setup_case():
    q = np.full(10, .1)
    returns = np.column_stack((np.full((252, 10), -.02), np.zeros((252, 4))))
    prior = np.r_[np.zeros(12), .85, .05, .10]
    args = (q, np.arange(10.), prior, returns, np.full(252, 1/252),
            .5, .1, [.2, .7, .1, 0.], True)
    kwargs = dict(bond_weights=[.5, .5, 0.], reference_bond=np.zeros(252))
    return args, kwargs


def test_bond_rotation_requires_relaxation_but_retention_is_feasible():
    args, kwargs = setup_case()
    with pytest.raises(AllocationError, match='Strict turnover cap infeasible'):
        allocate(*args, **kwargs, allow_turnover_relaxation=False)
    result = allocate(*args, **kwargs, retain_old_bonds=True, allow_turnover_relaxation=False)
    w, c = np.asarray(result['weights']), result['certificate']
    assert not c['turnover_relaxed'] and c['turnover_cap'] == .5
    assert np.abs(w-args[2]).sum()/2 <= .5+2e-6
    assert 0 < w[12] <= .85+1e-9
    assert w[10] == pytest.approx(w[11], abs=1e-9)
    assert c['target_cvar'] <= c['budget']+2e-6
    assert c['selected_bond_weight']+c['retained_bond_weight'] == pytest.approx(c['category_weights'][1])


def test_old_bonds_cannot_be_bought_or_change_relative_weights():
    q = np.full(10, .1)
    previous = np.r_[np.zeros(11), .6, .2, .1, .1]
    profile, limits, groups = _profile(q, np.arange(10), previous, .1,
                                       np.array([1., 0., 0.]), True)
    j = next(j for j, ids in enumerate(groups) if np.array_equal(ids, [11, 12]))
    np.testing.assert_allclose(profile[[11, 12], j], [.75, .25])
    assert limits[j] == pytest.approx(.8)
    assert np.all(profile[[11, 12], j]*limits[j] <= previous[[11, 12]]+1e-12)


def test_explicit_disabled_transition_preserves_default_results():
    args, kwargs = setup_case()
    a = allocate(*args, **kwargs)
    b = allocate(*args, **kwargs, retain_old_bonds=False, allow_turnover_relaxation=True)
    assert a == b


def test_without_old_bonds_transition_has_identical_solution_and_budget():
    args, kwargs = setup_case()
    args = (*args[:2], np.r_[np.zeros(14), 1.], *args[3:])
    a = allocate(*args, **kwargs, allow_turnover_relaxation=False)
    b = allocate(*args, **kwargs, retain_old_bonds=True, allow_turnover_relaxation=False)
    np.testing.assert_array_equal(a['weights'], b['weights'])
    assert a['certificate']['budget'] == b['certificate']['budget']
    assert b['certificate']['retained_bond_weight'] == 0
