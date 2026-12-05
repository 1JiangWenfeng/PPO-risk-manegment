import numpy as np
import pytest
from scipy import sparse

from cvar_portfolio.multiasset_ppo import allocation
from cvar_portfolio.multiasset_ppo.allocation import allocate
from cvar_portfolio.multiasset_ppo.joint_market import fill_bond_scenarios, _select_bonds
from cvar_portfolio.q5_multiasset.contracts import AccountState, FrozenOrder
from cvar_portfolio.q5_multiasset.execution import execute_order


def test_curve_fills_only_missing_bond_scenarios():
    raw = np.array([[.02, np.nan], [np.nan, -.01]])
    curve = np.array([[2., 3.], [2.5, 3.5], [3., 4.]])
    filled, missing = fill_bond_scenarios(raw, curve, np.zeros(2), (1, 3),
                                          np.array([2., 4.]), np.array([1., 3.]))
    np.testing.assert_allclose(filled, [[.02, -.02], [-.01, -.01]])
    np.testing.assert_array_equal(missing, ~np.isfinite(raw))


def test_joint_allocation_keeps_bond_weights_equal_and_counts_old_bond_sales():
    q = np.full(10, .1)
    r = np.column_stack((np.full((252, 10), -.02), np.zeros((252, 4))))
    previous = np.r_[np.zeros(12), .20, .0, .80]
    result = allocate(q, np.arange(10), previous, r, np.full(252, 1/252),
                      .5, .06, np.full(4, .25), True,
                      bond_weights=[.5, .5, 0.], reference_bond=np.zeros(252))
    w = np.asarray(result["weights"])
    assert w[10] == w[11] and w[12] == 0.
    cert = result["certificate"]
    assert cert["budget"] == pytest.approx(.01)
    assert cert["fixed_turnover_from_exclusions"] == pytest.approx(.1)
    assert cert["target_turnover"] == pytest.approx(np.abs(w-previous).sum()/2)


def test_compact_joint_solve_matches_epigraph_when_risk_and_turnover_bind():
    q = np.full(10, .1)
    r = np.column_stack((np.full((252, 10), -.04), np.zeros((252, 2))))
    p = np.full(252, 1/252)
    previous = np.r_[np.zeros(12), 1.]
    preferred = np.array([.92, .04, .03, .01])
    args = (q, np.arange(10.), previous, r, p, .2, .07, preferred, True)
    original = allocate(*args)
    compact = allocate(*args, bond_weights=[1.], reference_bond=r[:, -2])
    np.testing.assert_allclose(compact["weights"], original["weights"], atol=2e-6, rtol=0)
    cert = compact["certificate"]
    assert cert["target_cvar"] == pytest.approx(cert["budget"], abs=1e-8)
    assert cert["target_turnover"] == pytest.approx(.5, abs=1e-8)
    assert cert["stock_objective"] == pytest.approx(
        original["certificate"]["stock_objective"], abs=1e-8)
    assert all(stage[-1]["formulation"] == "bucket_supporting_cuts"
               for stage in cert["solver_precision"])


def test_joint_cvar_buffer_tightens_target_but_keeps_common_reference():
    stocks = np.full(10, .1)
    returns = np.column_stack((np.full((252, 10), -.04), np.zeros((252, 2))))
    args = (stocks, np.arange(10.), np.r_[np.zeros(12), 1.], returns,
            np.full(252, 1/252), .2, .07, [.92, .04, .03, .01], True)
    bond = dict(bond_weights=[1.], reference_bond=returns[:, -2])
    original = allocate(*args, **bond)
    assert original == allocate(*args, **bond, cvar_buffer=0.)
    buffered = allocate(*args, **bond, cvar_buffer=.001)
    old, new = (result["certificate"] for result in (original, buffered))
    assert old["budget"] == new["budget"]
    assert old["reference_weights"] == new["reference_weights"]
    assert new["optimization_budget"] == pytest.approx(old["budget"] - .001)
    assert new["target_cvar"] == pytest.approx(new["optimization_budget"], abs=1e-8)
    assert new["turnover_cap"] == old["turnover_cap"] == .5


def test_small_qp_recovery_has_independent_objective_certificate(monkeypatch):
    def failed_solver(*args):
        raise allocation.AllocationError("iteration limit")

    monkeypatch.setattr(allocation, "_qp", failed_solver)
    x, records = allocation._certified_small_qp(
        sparse.eye(2, format="csc"), np.array([-1., 0.]),
        sparse.csc_matrix([[1., 0.], [0., -1.]]), np.array([.3, 0.]),
        sparse.csc_matrix([[1., 1.]]), np.array([.5]), np.array([.25, .25]), 1e-8)
    np.testing.assert_allclose(x, [.3, .2], atol=2e-8, rtol=0)
    assert records[-1]["status"] == "CertifiedSLSQP"
    assert records[-1]["gap_abs"] < 1e-8


def test_small_qp_restarts_from_certified_feasible_point(monkeypatch):
    def failed_solver(*args):
        raise allocation.AllocationError("iteration limit")

    real_minimize = allocation.minimize
    starts = []

    def stall_once(objective, initial, **kwargs):
        starts.append(initial.copy())
        if len(starts) == 1:
            from scipy.optimize import OptimizeResult
            return OptimizeResult(x=initial)
        return real_minimize(objective, initial, **kwargs)

    monkeypatch.setattr(allocation, "_qp", failed_solver)
    monkeypatch.setattr(allocation, "minimize", stall_once)
    x, records = allocation._certified_small_qp(
        sparse.eye(2, format="csc"), np.array([-1., 0.]),
        sparse.csc_matrix([[1., 0.], [0., -1.]]), np.array([.3, 0.]),
        sparse.csc_matrix([[1., 1.]]), np.array([.5]), np.array([.4, .1]), 1e-8)
    assert len(starts) == 2 and starts[1][0] <= .3+1.1e-8
    np.testing.assert_allclose(x, [.3, .2], atol=2e-8, rtol=0)
    assert records[-1]["feasible_restart"]
    assert records[-1]["gap_abs"] < 1e-8


def test_execution_cash_uses_trade_price_and_nav_uses_valuation():
    state = AccountState(20240102, {}, 1000., 1000.)
    order = FrozenOrder(20240102, 20240103, {"B": 2.}, "weekly", "test", .5)
    result = execute_order(state, order, {"B": 101.}, {"B": True}, {"B": True}, 20240103,
                           {"cost_per_side": .0005, "unit_step": 1e-8},
                           execution_prices={"B": 100.})
    assert result.state.cash == pytest.approx(799.9)
    assert result.state.previous_nav == pytest.approx(1001.9)


@pytest.mark.parametrize("size,expected", [(1, 1), (44, 9), (50, 10), (51, 11), (74, 15)])
def test_bond_q5_uses_unique_candidate_count_and_deterministic_ties(size, expected):
    import polars as pl
    group = pl.DataFrame(dict(issue_key=[f"I{i:03}" for i in range(size)],
                              ts_code=[f"B{i:03}" for i in range(size)],
                              score=np.ones(size), column=np.arange(size))).reverse()
    selected = _select_bonds(group, "q5")
    assert selected.height == expected
    assert selected["column"].to_list() == list(range(expected))
    if size >= 10:
        assert _select_bonds(group, "top10")["column"].to_list() == list(range(10))


def test_bond_selection_rejects_duplicate_issues_and_missing_scores():
    import polars as pl
    group = pl.DataFrame(dict(issue_key=["I", "I"], ts_code=["A", "B"], score=[1., 2.]))
    with pytest.raises(ValueError, match="unique"):
        _select_bonds(group, "q5")
    group = group.with_columns(pl.Series("issue_key", ["I", "J"]),
                               pl.Series("score", [1., float("nan")]))
    with pytest.raises(ValueError, match="nonfinite"):
        _select_bonds(group, "q5")


@pytest.mark.parametrize("count", [9, 15])
def test_variable_q5_basket_keeps_equal_weights_and_excludes_old_bond(count):
    q = np.full(10, .1)
    returns = np.column_stack((np.full((252, 10), -.02), np.zeros((252, count+2))))
    prior = np.r_[np.zeros(10+count), .2, 0., .8]
    result = allocate(q, np.arange(10), prior, returns, np.full(252, 1/252),
                      .5, .06, np.full(4, .25), True,
                      bond_weights=np.r_[np.full(count, 1/count), 0.],
                      reference_bond=np.zeros(252))
    w = np.array(result["weights"])
    np.testing.assert_allclose(w[10:10+count], result["certificate"]["category_weights"][1]/count,
                               atol=1e-9, rtol=0)
    assert w[10+count] == 0
    assert result["certificate"]["fixed_turnover_from_exclusions"] == pytest.approx(.1)


def test_joint_resume_rejects_top10_checkpoint_for_q5_before_loading_data(tmp_path):
    from cvar_portfolio.multiasset_ppo.joint_run import run
    with pytest.raises(ValueError, match="different bond selection"):
        run(None, None, None, tmp_path / "new", resume_from=tmp_path, bond_selection="q5")
