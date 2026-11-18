import numpy as np
import pytest

from cvar_portfolio.etf.metrics import cvar_loss, daily_net_returns, direction, sharpe, summarize_returns


def test_fractional_tail_and_negative_cvar():
    r = np.array([-.10, -.05] + [.01] * 23)
    assert cvar_loss(r) == pytest.approx((.10 + .25 * .05) / 1.25)
    assert cvar_loss(np.full(20, .01)) == pytest.approx(-.01)
    assert sharpe(np.zeros(20)) is None
    assert daily_net_returns(1000., np.array([999.75]))[0] == pytest.approx(-.00025)


def test_cvar_against_independent_ru_enumeration():
    returns = np.array([-.2, -.1, -.1, -.1] + list(np.linspace(-.05, .15, 21)))
    losses = -returns
    for alpha in (.8, .9, .95, .99):
        expected = min(eta + np.maximum(losses - eta, 0).sum() / ((1-alpha)*len(losses)) for eta in losses)
        assert cvar_loss(returns, alpha) == pytest.approx(expected)
    assert cvar_loss(np.array([.03])) == pytest.approx(-.03)
    assert cvar_loss(returns, np.nextafter(1., 0.)) == pytest.approx(.2)


def test_sharpe_and_net_returns():
    r = np.array([.01, -.02, .03])
    assert sharpe(r) == pytest.approx(np.sqrt(252) * r.mean() / r.std(ddof=1))
    assert sharpe(r[:1]) is None
    assert daily_net_returns(100., np.array([99., 101.])) == pytest.approx([-.01, 101/99-1])


def test_summary_initial_drawdown_and_ruin():
    s = summarize_returns(np.array([-.1, .1]), 100.)
    assert s['max_drawdown'] == pytest.approx(-.1)
    assert s['annualized_return'] == pytest.approx(.99**126 - 1)
    assert s['geometric_status'] == 'ok'
    s = summarize_returns(np.array([-1.]), 100.)
    assert s['annualized_return'] is None
    assert s['geometric_status'] == 'ruin'


def test_direction_by_cost_and_undefined():
    assert [direction(.2, -.01, 0., 0.), direction(.1, -.02, 0., 0.)] == ['improved', 'improved']
    assert direction(.2, .01, 0., 0.) == 'tradeoff'
    assert direction(0., 0., 0., 0.) == 'equal'
    assert direction(None, -.1, 0., 0.) == 'undefined'
    assert direction(-.2, .1, 0., 0.) == 'deteriorated'


@pytest.mark.parametrize('bad', [np.array([]), np.array([np.nan]), np.array([np.inf]), np.array([[.1]])])
def test_invalid_vectors(bad):
    for fn in (cvar_loss, sharpe, lambda x: summarize_returns(x, 100.)):
        with pytest.raises(ValueError):
            fn(bad)


def test_invalid_arguments():
    for alpha in (0, 1, np.nan):
        with pytest.raises(ValueError): cvar_loss(np.array([0.]), alpha)
    for nav in (0., -1., np.nan):
        with pytest.raises(ValueError): daily_net_returns(nav, np.array([1.]))
    with pytest.raises(ValueError): daily_net_returns(1., np.array([0., 1.]))
    with pytest.raises(ValueError): direction(np.nan, 0., 0., 0.)
    with pytest.raises(ValueError): direction(0., 0., -1., 0.)


def test_large_sharpe_and_independent_drawdown_status():
    assert sharpe(np.array([1e200, 2e200])) == pytest.approx(np.sqrt(252) * 1.5 / np.sqrt(.5))
    zero = summarize_returns(np.array([-.1, -1.]), 100.)
    assert zero['geometric_status'] == 'ruin'
    assert zero['max_drawdown'] == pytest.approx(-1.)
    huge = summarize_returns(np.array([1000., -.5]), 100.)
    assert huge['geometric_status'] == 'overflow'
    assert huge['annualized_return'] is None
    assert huge['max_drawdown'] == pytest.approx(-.5)
    negative = summarize_returns(np.array([-.1, -1.1]), 100.)
    assert negative['geometric_status'] == 'negative_wealth'
    assert negative['max_drawdown'] is None

