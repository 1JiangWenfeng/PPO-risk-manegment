from dataclasses import replace
from datetime import date, timedelta
import numpy as np
import pytest
from cvar_portfolio.treasury_top10.data import Market
from cvar_portfolio.treasury_top10.extended_factors import snapshot, EXTRA


def sample():
    dates = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(100))
    price = np.full((100, 2), 100.)
    curve = np.tile(np.array([1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5]), (100, 1))
    return Market(dates, ('A', 'B'), ('A', 'B'), np.array(['2010-01-01']*2, dtype='datetime64[D]'),
                  np.array(['2025-01-01']*2, dtype='datetime64[D]'), np.array(['NaT']*2, dtype='datetime64[D]'),
                  price.copy(), price.copy(), price.copy()/50, price.copy()/20, price.copy(),
                  np.array(dates, dtype='datetime64[D]'), curve, {}, {})


def test_information_cutoff_ignores_signal_day_and_all_future_values():
    m = sample(); expected = snapshot(m, 70, [0, 1], np.array([3., 4.]))
    changes = {}
    for field in ('traded', 'marks', 'ytm', 'duration', 'curve'):
        x = getattr(m, field).copy(); x[70:] *= 5; changes[field] = x
    actual = snapshot(replace(m, **changes), 70, [0, 1], np.array([3., 4.]))
    for field in EXTRA:
        np.testing.assert_allclose(expected[field], actual[field], equal_nan=True)


def test_units_carry_gap_and_curve_sensitivity():
    m = sample(); m.traded[69, 0] = 99.; m.ytm[69, 0] -= .1; m.curve[69] -= .1
    r = snapshot(m, 70, [0, 1], np.array([3., 4.]))
    assert r['trade_value_gap'][0] == pytest.approx(-.01)
    assert r['ytm_change_5_bp'][0] == pytest.approx(-10.)
    assert r['curve_change_5_bp'][0] == pytest.approx(-10.)
    assert r['duration_curve_5'][0] == pytest.approx(.005)
    assert r['coupon_carry_5'][0] == pytest.approx(.03*5/252)
    assert r['rolldown_5'][0] > 0


def test_gap_requires_same_day_quote_and_no_early_negative_index():
    m = sample(); m.traded[69, 0] = np.nan
    r = snapshot(m, 70, [0], np.array([3., 4.]))
    assert np.isnan(r['trade_value_gap'][0])
    r = snapshot(m, 3, [0], np.array([3., 4.]))
    assert np.isnan(r['ytm_change_20_bp'][0])
    assert np.isnan(r['valuation_momentum_60'][0])
