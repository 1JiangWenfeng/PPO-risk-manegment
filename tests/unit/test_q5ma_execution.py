"""Frozen orders and quantity/cash conservation using synthetic prices only."""
import numpy as np
import pytest

from cvar_portfolio.q5_multiasset.contracts import (
    AccountState, AllocationResult, FrozenOrder, ResearchError,
)
from cvar_portfolio.q5_multiasset.execution import execute_order, make_order, mark_weights


CFG = {'cost_per_side': .0005, 'unit_step': 1e-8}


def allocation(weights, cash=0.):
    return AllocationResult(tuple(weights), np.array(list(weights.values())),
                            np.array([0., 0., 0.]), cash, {})


def order(delta, signal=20240102, execution=20240103):
    return FrozenOrder(signal, execution, delta, 'weekly', 'risk/20240102.npz', 0.)


def fill(state, frozen, prices, buy=None, sell=None, day=20240103):
    flags = {code: True for code in prices}
    return execute_order(state, frozen, prices, flags if buy is None else buy,
                         flags if sell is None else sell, day, CFG)


def test_unsold_stock_cannot_fund_gold():
    state = AccountState(20240102, {'stock': 100.}, 0., 100.)
    result = fill(state, order({'stock': -100., 'gold': 100.}),
                  {'stock': 1., 'gold': 1.}, sell={'stock': False, 'gold': True})
    assert result.state.units['stock'] == 100.
    assert result.state.units.get('gold', 0.) == 0.
    assert result.state.cash == 0.
    assert result.orders[0]['reason'] == 'cash_shortfall'
    assert result.orders[1]['reason'] == 'sell_proxy_blocked'


@pytest.mark.parametrize('price', [.1, 1., 10.])
def test_frozen_requests_do_not_retarget_with_execution_price(price):
    state = AccountState(20240102, {}, 100., 100.)
    frozen = make_order(state, allocation({'gold': 1.}), {'gold': 1.},
                        {'gold': True}, {'gold': True}, 20240103, 'initial', 'risk/a', CFG)
    requested = frozen.delta['gold']
    assert requested == pytest.approx(100 / 1.0005, abs=1e-8)
    result = fill(state, frozen, {'gold': price})
    assert result.orders[0]['requested_delta'] == requested
    assert 0 <= result.state.units['gold'] <= requested
    if price <= 1:
        assert result.state.units['gold'] == requested
    else:
        assert result.state.units['gold'] < requested
    assert frozen.delta['gold'] == requested


def test_sell_then_buy_fees_and_nav_conservation():
    state = AccountState(20240102, {'stock': 100.}, 0., 100.)
    result = fill(state, order({'stock': -100., 'gold': 100.}), {'stock': 2., 'gold': 1.})
    assert result.state.units['stock'] == 0.
    assert result.state.units['gold'] == 100.
    assert result.state.cash == pytest.approx(99.85)
    assert result.ledger['pretrade_nav'] == 200.
    assert result.ledger['fees'] == pytest.approx(.15)
    assert result.ledger['nav'] == pytest.approx(199.85)
    assert result.ledger['daily_return'] == pytest.approx(.9985)
    assert result.state.previous_nav == result.ledger['nav']
    assert result.ledger['previous_nav'] == 100.
    assert sum(f['fee'] for f in result.fills) == result.ledger['fees']


def test_partial_sell_rejection_scales_only_buys_and_preserves_locked_units():
    state = AccountState(20240102, {'locked': 50., 'sale': 50.}, 0., 100.)
    result = fill(state, order({'locked': -50., 'sale': -50., 'gold': 100.}),
                  {'locked': 1., 'sale': 1., 'gold': 1.},
                  sell={'locked': False, 'sale': True, 'gold': True})
    assert result.state.units['locked'] == 50.
    assert result.state.units['sale'] == 0.
    assert result.state.units['gold'] == pytest.approx(49.975 / 1.0005, abs=1e-8)
    assert result.ledger['buy_scale'] == pytest.approx(49.975 / 100.05)
    assert result.state.cash >= -1e-8


def test_signal_precheck_protects_locks_and_refuses_unbuyable_target():
    state = AccountState(20240102, {'locked': 80.}, 20., 1.)
    frozen = make_order(state, allocation({'locked': 0., 'gold': 1.}),
                        {'locked': 1., 'gold': 1.}, {'locked': True, 'gold': True},
                        {'locked': False, 'gold': True}, 20240103, 'weekly', 'risk/a', CFG)
    assert frozen.delta.get('locked', 0.) == 0.
    assert frozen.delta['gold'] == pytest.approx(20. / 1.0005, abs=1e-8)
    denied = make_order(state, allocation({'gold': 1.}), {'locked': 1., 'gold': 1.},
                       {'locked': True, 'gold': False}, {'locked': False, 'gold': True},
                       20240103, 'weekly', 'risk/a', CFG)
    assert not denied.delta


def test_old_off_target_holdings_are_marked_and_exit_only_when_filled():
    state = AccountState(20240102, {'old': 30.}, 70., 100.)
    frozen = make_order(state, allocation({'gold': 1.}), {'old': 2., 'gold': 1.},
                        {'old': True, 'gold': True}, {'old': True, 'gold': True},
                        20240103, 'weekly', 'risk/a', CFG)
    assert frozen.delta['old'] == -30.
    result = fill(state, frozen, {'old': 3., 'gold': 1.}, sell={'old': False, 'gold': True})
    assert result.state.units['old'] == 30.
    assert result.ledger['pretrade_nav'] == 160.


def test_tiny_positive_old_residual_survives_zero_target_and_no_order():
    state = AccountState(20240102, {'old': 1.000000005}, 1., 2.000000005)
    frozen = make_order(state, allocation({}, cash=1.), {'old': 1.},
                        {'old': True}, {'old': True}, 20240103, 'exit', 'risk/a', CFG)
    result = fill(state, frozen, {'old': 1.})
    assert 0 < result.state.units['old'] < 1e-8
    next_day = fill(result.state, None, {'old': 10.}, day=20240104)
    assert next_day.state.units['old'] == result.state.units['old']
    assert next_day.ledger['nav'] > next_day.state.cash


def test_negative_numerical_target_is_zero_without_mutating_solver_result():
    raw = allocation({'old': -1e-10, 'gold': 1.0000000001})
    state = AccountState(20240102, {'old': 1.}, 99., 100.)
    frozen = make_order(state, raw, {'old': 1., 'gold': 1.},
                        {'old': True, 'gold': True}, {'old': True, 'gold': True},
                        20240103, 'weekly', 'risk/a', CFG)
    assert frozen.delta['old'] == -1.
    assert raw.weights[0] == -1e-10
    result = fill(state, frozen, {'old': 1., 'gold': 1.})
    assert all(u >= 0 for u in result.state.units.values())


def test_cash_day_and_no_order_valuation_chain():
    initial = AccountState(20231229, {}, 100., 100.)
    first = fill(initial, None, {}, day=20240102)
    assert first.ledger['daily_return'] == 0.
    assert first.fills == first.orders == ()
    assert first.state.date == 20240102
    state = AccountState(20240102, {'old': 10.}, 5., 15.)
    result = fill(state, None, {'old': 2.})
    assert result.ledger['nav'] == 25.
    assert result.ledger['daily_return'] == pytest.approx(25 / 15 - 1)
    assert result.ledger['fees'] == 0.
    assert mark_weights(result.state, {'old': 2.}) == (25., {'old': .8})


def test_unfilled_order_expires_and_is_not_replayed():
    state = AccountState(20240102, {}, 100., 100.)
    result = fill(state, order({'gold': 20.}), {'gold': 1.}, buy={'gold': False})
    assert result.orders[0]['unfilled_delta'] == 20.
    assert result.orders[0]['reason'] == 'buy_proxy_blocked'
    next_day = fill(result.state, None, {'gold': 1.}, day=20240104)
    assert not next_day.state.units
    with pytest.raises(ResearchError):
        fill(result.state, order({'gold': 20.}), {'gold': 1.}, day=20240104)


def test_final_day_and_explicit_terminal_sale():
    state = AccountState(20240102, {'old': 10.}, 1., 11.)
    final = fill(state, None, {'old': 1.})
    assert final.state.units['old'] == 10.
    closed = fill(state, order({'old': -10.}), {'old': 1.})
    assert closed.state.units['old'] == 0.
    assert closed.state.cash == pytest.approx(10.995)


def test_oversell_is_capped_to_owned_units():
    state = AccountState(20240102, {'old': 2.}, 0., 2.)
    result = fill(state, order({'old': -3.}), {'old': 1.})
    assert result.state.units['old'] == 0.
    assert result.orders[0]['filled_delta'] == -2.
    assert result.orders[0]['unfilled_delta'] == -1.
    assert result.orders[0]['reason'] == 'insufficient_units'


@pytest.mark.parametrize('bad_price', [None, float('nan'), 0., -1.])
def test_missing_or_invalid_old_holding_valuation_fails_even_without_orders(bad_price):
    state = AccountState(20240102, {'old': 1.}, 1., 2.)
    with pytest.raises(ResearchError):
        fill(state, None, {} if bad_price is None else {'old': bad_price})


def test_missing_direction_flag_fails_closed():
    state = AccountState(20240102, {}, 1., 1.)
    with pytest.raises(ResearchError):
        fill(state, order({'gold': 1.}), {'gold': 1.}, buy={})


def test_day_must_strictly_advance_and_order_must_belong_to_previous_state():
    state = AccountState(20240102, {}, 1., 1.)
    with pytest.raises(ResearchError):
        fill(state, None, {}, day=20240102)
    with pytest.raises(ResearchError):
        fill(state, order({'gold': 1.}, signal=20240101), {'gold': 1.})


@pytest.mark.parametrize('cash', [1e-9, .10005, 1e6])
def test_fractional_multi_buy_keeps_strict_cash_bound_and_accounting(cash):
    state = AccountState(20240102, {}, cash, cash)
    result = fill(state, order({'a': 10000., 'b': 20000.}), {'a': .1234, 'b': 9.8765})
    assert result.state.cash >= -1e-8
    nav, _ = mark_weights(result.state, {'a': .1234, 'b': 9.8765})
    assert nav == pytest.approx(cash - result.ledger['fees'], abs=max(1e-6, cash * 1e-12))
    assert all(record['filled_delta'] <= record['requested_delta'] for record in result.orders)


def test_fill_evidence_is_complete_and_inputs_are_not_mutated():
    state = AccountState(20240102, {'old': 10.}, 0., 10.)
    frozen = order({'old': -10., 'gold': 10.})
    result = fill(state, frozen, {'old': 1., 'gold': 1.})
    assert state.units == {'old': 10.} and frozen.delta == {'old': -10., 'gold': 10.}
    for record in result.orders:
        assert record['requested_delta'] == pytest.approx(record['filled_delta'] + record['unfilled_delta'])
        assert record['signal_date'] == 20240102 and record['execution_date'] == 20240103
        assert record['origin'] == 'weekly' and record['risk_ref'] == 'risk/20240102.npz'
        assert record['order_id'] == result.ledger['order_id']
        assert record['fee'] == pytest.approx(abs(record['filled_delta']) * record['price'] * .0005)
    assert set(('previous_nav', 'pretrade_nav', 'nav', 'cash', 'fees', 'daily_return',
                'buy_scale', 'signal_date', 'execution_date', 'origin')) <= result.ledger.keys()


@pytest.mark.parametrize('quantity', [.03, .7, 1.23456789, 299999.99999999])
def test_frozen_grid_quantity_is_not_reduced_when_cash_is_sufficient(quantity):
    state = AccountState(20240102, {}, 1e6, 1e6)
    result = fill(state, order({'gold': quantity}), {'gold': 1.})
    assert result.state.units['gold'] == quantity
    assert result.orders[0]['reason'] == 'full_fill'


def test_negative_cash_within_account_tolerance_is_not_silently_cleaned():
    state = AccountState(20240102, {'old': 1.}, -5e-9, 1.)
    result = fill(state, None, {'old': 1.})
    assert result.state.cash == -5e-9


def test_signal_funding_uses_signal_price_and_leaves_rejected_sale_locked():
    state = AccountState(20240102, {'stock': 100.}, 0., 100.)
    frozen = make_order(state, allocation({'gold': 1.}), {'stock': 1., 'gold': 1.},
                        {'stock': True, 'gold': True}, {'stock': True, 'gold': True},
                        20240103, 'weekly', 'risk/a', CFG)
    expected_buy = np.floor((99.95 / 1.0005) / 1e-8) * 1e-8
    assert frozen.delta['stock'] == -100.
    assert frozen.delta['gold'] == pytest.approx(expected_buy, abs=1e-8)
    result = fill(state, frozen, {'stock': 100., 'gold': 1.},
                  sell={'stock': False, 'gold': True})
    assert result.state.units['stock'] == 100.
    assert result.state.units.get('gold', 0.) == 0.
