"""T04 causal HMM adaptation, independent risk math and frozen calibration."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.contracts import MarketPanel, ResearchError
from cvar_portfolio.q5_multiasset.sources import load_reference
from cvar_portfolio.q5_multiasset.risk import inverse_vol, weighted_cvar
from cvar_portfolio.q5_multiasset.regime import build_states, conditional_probabilities
from cvar_portfolio.q5_multiasset.calibration import calibrate


@pytest.fixture(scope='module')
def reference():
    return load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))


def test_fractional_weighted_tail():
    assert weighted_cvar(np.array([.2, .1, 0.]), np.array([.02, .04, .94])) == pytest.approx(.14)
    assert weighted_cvar(np.array([-.1, -.2]), np.array([0., 1.])) == pytest.approx(-.2)


@pytest.mark.parametrize('loss,p,alpha', [([], [], .95), ([1], [1], 1.),
    ([1], [np.nan], .95), ([np.inf], [1], .95), ([1, 2], [-1, 2], .95),
    ([1], [1.00000001], .95), ([[1]], [[1]], .95)])
def test_invalid_risk_fails(loss, p, alpha):
    with pytest.raises(ValueError):
        weighted_cvar(np.asarray(loss), np.asarray(p), alpha)


def test_original_cvar_random_comparison(reference):
    rng = np.random.default_rng(54)
    for n in (3, 17, 252):
        for alpha in (.5, .95, .99):
            returns = rng.normal(0., .04, (n, 4)) @ rng.dirichlet(np.ones(4))
            p = rng.dirichlet(np.ones(n))
            assert weighted_cvar(-returns, p, alpha) == pytest.approx(reference.allocator.cvar(returns, alpha, p), abs=1e-14)


def test_inverse_vol_is_60_ddof1():
    r = np.random.default_rng(11).normal(size=(60, 2)) * [1., 3.]
    expected = 1. / r.std(axis=0, ddof=1)
    np.testing.assert_allclose(inverse_vol(r), expected / expected.sum())
    assert inverse_vol(r[:, :1]).tolist() == [1.]


@pytest.mark.parametrize('r', [np.ones((60, 2)), np.zeros((60, 0)), np.ones((59, 2)),
                              np.full((60, 2), np.nan), np.ones(60)])
def test_inverse_vol_rejects_invalid_or_inactive_zero_filler(r):
    with pytest.raises(ValueError):
        inverse_vol(r)


def dates(n=700, start='2018-01-01'):
    return pd.bdate_range(start, periods=n).strftime('%Y%m%d').astype(int).to_numpy()


def state_table(ds):
    rng = np.random.default_rng(8)
    p = rng.dirichlet(np.ones(3), size=len(ds))
    return pd.DataFrame(dict(date=ds, p_low=p[:, 0], p_normal=p[:, 1], p_stress=p[:, 2]))


def test_conditional_start_alignment_and_bounds(reference):
    ds = dates(300)
    s = state_table(ds)
    p = conditional_probabilities(reference, s, ds, 280)
    expected = reference.regime.scenario_weights(s[['p_low', 'p_normal', 'p_stress']].to_numpy(), 280, 252, .5, 4.)
    np.testing.assert_array_equal(p, expected)
    assert p.sum() == pytest.approx(1., abs=1e-12)
    assert p.min() >= .5 / 252 - 1e-12 and p.max() <= 4 / 252 + 1e-12
    shifted = s.copy(); shifted.loc[29, ['p_low', 'p_normal', 'p_stress']] = [1., 0., 0.]
    assert not np.array_equal(conditional_probabilities(reference, shifted, ds, 280), p)
    future = s.copy(); future.loc[281:, ['p_low', 'p_normal', 'p_stress']] = np.nan
    np.testing.assert_array_equal(conditional_probabilities(reference, future, ds, 280), p)


@pytest.mark.parametrize('damage', ['gap', 'duplicate', 'negative', 'sum', 'nan', 'early'])
def test_conditional_missing_or_bad_state_fails(reference, damage):
    ds = dates(300); s = state_table(ds)
    if damage == 'gap': s = s.drop(index=100)
    elif damage == 'duplicate': s = pd.concat([s, s.iloc[[100]]])
    elif damage == 'negative': s.loc[100, 'p_low'] = -1.
    elif damage == 'sum': s.loc[100, 'p_low'] += .1
    elif damage == 'nan': s.loc[100, 'p_low'] = np.nan
    with pytest.raises(ResearchError):
        conditional_probabilities(reference, s, ds, 251 if damage == 'early' else 280)


def test_unsigned_descending_state_dates_fail(reference):
    ds = dates(300).astype(np.uint64)
    states = state_table(ds)
    with pytest.raises(ResearchError, match='increasing'):
        conditional_probabilities(reference, states.iloc[::-1], ds, 280)


def hmm_inputs(n):
    ds = dates(n)
    rng = np.random.default_rng(37)
    volatility = np.tile(np.repeat([.003, .014, .035], 40), 6)[:n]
    returns = rng.normal(size=(n, 30)) * volatility[:, None] + rng.normal(0., volatility[:, None] / 2, (n, 1))
    return dict(dates=ds, eligible=np.ones(returns.shape, bool), returns=returns, returns_alignment='start')


def test_original_hmm_real_fit_prefix_and_boundary(reference):
    inputs = hmm_inputs(650)
    original_fit = reference.regime._fit
    states, fits = build_states(reference, inputs)
    short = {k: v[:625] if isinstance(v, np.ndarray) else v for k, v in inputs.items()}
    prefix, prefix_fits = build_states(reference, short)
    pd.testing.assert_frame_equal(prefix, states.loc[states.date <= short['dates'][-1]].reset_index(drop=True))
    pd.testing.assert_frame_equal(prefix_fits, fits.loc[fits.refit_date <= short['dates'][-1]].reset_index(drop=True))
    assert reference.regime._fit is original_fit
    assert len(fits) >= 2 and set(fits.seed) <= {7, 19, 42}
    assert states.loc[states.warmup_only, 'p_low'].isna().all()
    for _, fit in fits.iterrows():
        model = reference.regime.GaussianRegime(np.array(fit.scaler_center), np.array(fit.scaler_scale),
            np.array(fit.means), np.array(fit.variance), np.array(fit.transition),
            np.array(fit.training_end_posterior), np.array(fit.occupancy), fit.log_likelihood, fit.iterations, fit.seed)
        row = states.set_index('date').loc[fit.refit_date]
        actual = model.update(np.array(fit.filter_initial_posterior), row[list(reference.regime.FEATURES)].to_numpy(float))
        np.testing.assert_allclose(actual, row[list(reference.regime.PROBABILITIES)].to_numpy(float), atol=1e-14)
    # Direct original execution must be numerically unchanged by instrumentation.
    features = reference.regime.market_features(inputs['dates'], inputs['eligible'], inputs['returns'])
    original, _ = reference.regime.rolling_probabilities(features)
    active = states.loc[~states.warmup_only]
    np.testing.assert_array_equal(active[list(reference.regime.PROBABILITIES)], original[list(reference.regime.PROBABILITIES)])
    rules = features.assign(rule_score=reference.regime.rule_percentiles(features))
    merged = original.merge(rules, on='date').set_index('date')
    alerts = reference.regime.alert_path(merged, confirm=3, cap=.75)
    np.testing.assert_array_equal(active.hybrid_stock, alerts.hybrid_stock)
    np.testing.assert_array_equal(active.single_cap, original[list(reference.regime.PROBABILITIES)].to_numpy() @ [.05, .04, .03])


def test_retained_fit_boundary_is_previous_filter_not_old_training(reference, monkeypatch):
    original_fit = reference.regime._fit
    calls = 0

    def retain_after_first(values):
        nonlocal calls
        calls += 1
        return original_fit(values) if calls == 1 else None

    monkeypatch.setattr(reference.regime, '_fit', retain_after_first)
    states, fits = build_states(reference, hmm_inputs(650))
    assert reference.regime._fit is retain_after_first
    assert fits.retained_previous_fit.iloc[1:].all()
    assert len(fits) >= 2
    for fit in fits.iloc[1:].itertuples():
        assert fit.candidate_training_end_posterior is None
        assert fit.training_end_posterior == fits.training_end_posterior.iloc[0]
        row = np.searchsorted(states.date.to_numpy(), fit.refit_date)
        previous = states.iloc[row - 1][list(reference.regime.PROBABILITIES)].to_numpy(float)
        np.testing.assert_array_equal(fit.filter_initial_posterior, previous)
        assert not np.array_equal(fit.filter_initial_posterior, fit.training_end_posterior)
        model = reference.regime.GaussianRegime(np.array(fit.scaler_center), np.array(fit.scaler_scale),
            np.array(fit.means), np.array(fit.variance), np.array(fit.transition),
            np.array(fit.training_end_posterior), np.array(fit.occupancy), fit.log_likelihood, fit.iterations, fit.seed)
        expected = model.update(previous, states.iloc[row][list(reference.regime.FEATURES)].to_numpy(float))
        np.testing.assert_array_equal(expected, states.iloc[row][list(reference.regime.PROBABILITIES)].to_numpy(float))


def test_build_states_rejects_end_alignment(reference):
    inputs = hmm_inputs(650); inputs['returns_alignment'] = 'end'
    with pytest.raises(ResearchError, match='START'):
        build_states(reference, inputs)


@pytest.fixture
def calibration_case():
    ds = dates(790, '2021-01-01')
    rng = np.random.default_rng(15)
    prices = 100 * np.cumprod(1 + rng.normal(0, .012, (len(ds), 3)), axis=0)
    prices[ds < 20220201] = np.nan
    p = MarketPanel(ds, ('510300.SH', '511010.SH', '518880.SH'), ('calibration', 'treasury', 'gold'),
                    prices, np.ones(prices.shape, bool), np.ones(prices.shape, bool), {})
    cfg = json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    return p, state_table(ds), cfg


def test_fixed_2023_calibration_and_full_scenario_evidence(reference, calibration_case):
    panel, states, cfg = calibration_case
    budget, points = calibrate(panel, states, cfg, reference)
    assert points.date.between(20230101, 20231231).all() and len(points) == 52
    qualified = points.loc[points.status == 'qualified']
    assert (points.status == 'warmup').any()
    assert budget == float(np.quantile(qualified.cvar, .5, method='linear')) > 0
    for row in qualified.itertuples():
        scenario = points.attrs['scenarios'][row.scenario_ref]
        assert len(scenario['returns']) == 252 and tuple(scenario['codes']) == panel.codes
        assert scenario['end_dates'][-1] == row.date
        assert weighted_cvar(-np.asarray(scenario['returns']).mean(axis=1), scenario['probabilities']) == row.cvar
    prices = panel.prices.copy(); prices[panel.dates >= 20240101] *= 20
    altered = MarketPanel(panel.dates, panel.codes, panel.classes, prices, panel.can_buy, panel.can_sell, {})
    future_states = states.copy(); future_states.loc[future_states.date >= 20240101, 'p_low'] = np.nan
    budget2, points2 = calibrate(altered, future_states, cfg, reference)
    assert budget2 == budget
    pd.testing.assert_frame_equal(points, points2)
    assert points.attrs == points2.attrs


@pytest.mark.parametrize('kind', ['price', 'state'])
def test_calibration_internal_missing_is_not_skipped(reference, calibration_case, kind):
    panel, states, cfg = calibration_case
    if kind == 'price':
        prices = panel.prices.copy(); prices[np.searchsorted(panel.dates, 20230120), 1] = np.nan
        panel = MarketPanel(panel.dates, panel.codes, panel.classes, prices, panel.can_buy, panel.can_sell, {})
    else:
        states = states[states.date != panel.dates[np.searchsorted(panel.dates, 20230120)]]
    with pytest.raises(ResearchError, match='(gap|missing|incomplete)'):
        calibrate(panel, states, cfg, reference)


def test_no_hmm_warmup_skip_after_etf_history_ready(reference, calibration_case):
    panel, states, cfg = calibration_case
    states = states[states.date >= 20230201]
    with pytest.raises(ResearchError, match='missing/incomplete'):
        calibrate(panel, states, cfg, reference)


def test_zero_budget_is_not_a_valid_calibration(reference, calibration_case):
    panel, states, cfg = calibration_case
    flat = np.where(np.isnan(panel.prices), np.nan, 100.)
    panel = MarketPanel(panel.dates, panel.codes, panel.classes, flat, panel.can_buy, panel.can_sell, {})
    with pytest.raises(ResearchError, match='positive'):
        calibrate(panel, states, cfg, reference)
