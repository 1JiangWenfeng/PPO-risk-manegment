import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.allocation import allocate
from cvar_portfolio.multiasset_ppo.joint_market import fill_bond_scenarios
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


def test_execution_cash_uses_trade_price_and_nav_uses_valuation():
    state = AccountState(20240102, {}, 1000., 1000.)
    order = FrozenOrder(20240102, 20240103, {"B": 2.}, "weekly", "test", .5)
    result = execute_order(state, order, {"B": 101.}, {"B": True}, {"B": True}, 20240103,
                           {"cost_per_side": .0005, "unit_step": 1e-8},
                           execution_prices={"B": 100.})
    assert result.state.cash == pytest.approx(799.9)
    assert result.state.previous_nav == pytest.approx(1001.9)
