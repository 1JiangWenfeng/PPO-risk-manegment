"""Frozen-alpha adaptation tested with synthetic scores, never real inference."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.contracts import ResearchError
from cvar_portfolio.q5_multiasset.signals import build_signals, ema_panel, infer_scores
from cvar_portfolio.q5_multiasset.sources import load_reference


REPO = Path(__file__).resolve().parents[2]
BUNDLE = REPO / 'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'


@pytest.fixture(scope='module')
def reference():
    return load_reference(BUNDLE)


def axes(n=5, m=10):
    dates = pd.bdate_range('2023-01-02', periods=n).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    return np.arange(n), dates, tuple(f'{i:06}.SZ' for i in range(m))


def test_ema_before_risk_filter_and_reentry(reference):
    scores = np.array([[0., 2.], [8., 2.], [8., 2.]])
    rows, dates, codes = axes(3, 2)
    mask = np.array([[False, True], [False, True], [True, True]])
    panel = build_signals(reference, scores, rows, dates, codes, mask)
    np.testing.assert_array_equal(panel.ema_scores[:, 0], [0., 1., 1.875])
    assert panel.ranks[2, 0] > 0
    assert np.isnan(panel.ranks[:2, 0]).all()
    assert not panel.q5.flags.writeable


def test_original_q5_equivalence_including_fractional_ties_and_gaps(reference):
    rng = np.random.default_rng(42)
    scores = rng.integers(0, 4, (50, 13)).astype(float)
    scores[4:8, 0] = np.nan
    scores[20] = 1
    rows = np.r_[np.arange(25), np.arange(26, 51)]
    _, dates, _ = axes(51)
    codes = tuple(f'{i:06}.SZ' for i in range(13))
    rank, q = reference.model.q5_panel(scores, rows, span=15, buffer=2.25)
    panel = build_signals(reference, scores, rows, dates, codes, np.ones(scores.shape, bool))
    np.testing.assert_array_equal(panel.ranks, rank)
    np.testing.assert_array_equal(panel.q5, q)
    np.testing.assert_allclose(panel.q5.sum(axis=1), 1)
    tied = build_signals(reference, np.ones((50, 13)), rows, dates, codes, np.ones(scores.shape, bool))
    np.testing.assert_allclose(tied.q5, np.full((50, 13), 1/13))


def test_ema_missing_clears_one_stock_and_gap_clears_all():
    scores = np.array([[0., 2.], [8., np.nan], [8., 4.], [20., 10.]])
    result = ema_panel(scores, np.array([10, 11, 12, 14]))
    np.testing.assert_allclose(result, [[0, 2], [1, np.nan], [1.875, 4], [20, 10]], equal_nan=True)
    np.testing.assert_array_equal(ema_panel(scores, np.arange(4), span=1), scores)


def test_warmup_scores_kept_but_members_start_only_after_etf_history(reference):
    rows, dates, codes = axes(5, 2)
    scores = np.array([[0., 2.], [8., 2.], [8., 2.], [8., 2.], [8., 2.]])
    mask = np.ones(scores.shape, bool)
    ready = np.array([False, False, False, True, True])
    panel = build_signals(reference, scores, rows, dates, codes, mask, membership_ready=ready)
    assert np.isnan(panel.ranks[:3]).all()
    assert (panel.q5[:3] == 0).all()
    rank, q = reference.model.q5_panel(panel.ema_scores[3:], rows[3:], span=1, buffer=2.25)
    np.testing.assert_array_equal(panel.ranks[3:], rank)
    np.testing.assert_array_equal(panel.q5[3:], q)
    assert panel.ema_scores[3, 0] == 2.640625


@pytest.mark.parametrize('explicit', [False, True])
def test_empty_pool_after_start_is_error(reference, explicit):
    rows, dates, codes = axes(3, 2)
    mask = np.array([[False, False], [True, True], [False, False]])
    options = {'membership_ready': np.array([False, True, False])} if explicit else {}
    with pytest.raises(ResearchError) as error:
        build_signals(reference, np.ones((3, 2)), rows, dates, codes, mask, **options)
    assert error.value.code == 'EMPTY_POOL'


def test_all_warmup_and_missing_predictions(reference):
    rows, dates, codes = axes(3, 2)
    scores = np.full((3, 2), np.nan)
    panel = build_signals(reference, scores, rows, dates, codes, np.zeros((3, 2), bool))
    assert not panel.q5.any()
    with pytest.raises(ResearchError, match='no finite'):
        build_signals(reference, scores, rows, dates, codes, np.ones((3, 2), bool))


def test_every_owned_stock_has_contiguous_252_return_history(reference):
    from cvar_portfolio.q5_multiasset.market import end_returns, history_mask
    rows, dates, codes = axes(270, 3)
    prices = np.ones((270, 3))
    prices[:4, 1] = np.nan
    prices[5, 2] = np.nan
    risk = history_mask(end_returns(prices), 252)
    scores = np.tile([1., 2., 3.], (270, 1))
    ready = rows >= 252
    panel = build_signals(reference, scores, rows, dates, codes, risk, membership_ready=ready)
    for day, col in np.argwhere(panel.q5 > 0):
        assert np.isfinite(end_returns(prices)[day-251:day+1, col]).all()
    assert panel.q5[252, 0] == pytest.approx(1)
    assert risk[258, 2] and np.isfinite(panel.ranks[258, 2])


@pytest.mark.parametrize('rows', [np.array([-1]), np.array([3]), np.array([0., 1.]), np.array([2, 1], dtype=np.uint64)])
def test_actual_date_binding_rejects_invalid_rows(reference, rows):
    _, dates, codes = axes(3, 2)
    with pytest.raises(ResearchError) as error:
        build_signals(reference, np.ones((len(rows), 2)), rows, dates, codes, np.ones((len(rows), 2), bool))
    assert error.value.code == 'SCORE_ROWS'


def test_full_date_axis_is_bound_to_requested_rows(reference):
    _, dates, codes = axes(10, 2)
    rows = np.array([4, 5, 7])
    panel = build_signals(reference, np.ones((3, 2)), rows, dates, codes, np.ones((3, 2), bool))
    np.testing.assert_array_equal(panel.dates, dates[rows])


def test_future_scores_and_future_new_code_do_not_change_past(reference):
    rows, dates, codes = axes(5, 3)
    scores = np.array([[1, 2, np.nan], [2, 1, np.nan], [3, 0, np.nan], [1, 4, 5], [5, 4, 3.]])
    mask = np.isfinite(scores)
    baseline = build_signals(reference, scores, rows, dates, codes, mask)
    modified = scores.copy()
    modified[3:] = 1e9
    changed = build_signals(reference, modified, rows, dates, codes, mask)
    np.testing.assert_array_equal(baseline.q5[:3], changed.q5[:3])
    smaller = build_signals(reference, scores[:3, :2], rows[:3], dates[:3], codes[:2], mask[:3, :2])
    np.testing.assert_array_equal(baseline.ranks[:3, :2], smaller.ranks)
    np.testing.assert_array_equal(baseline.q5[:3, :2], smaller.q5)


@pytest.mark.parametrize(('scores', 'rows', 'span'), [
    (np.ones((2, 2)), [1, 1], 15), (np.ones((2, 2)), [1., 2.], 15),
    (np.ones((2, 2)), [1, 2], 0), (np.ones((2, 2)), [1, 2], True),
    (np.array([[1., np.inf]]), [1], 15), (np.ones(2), [1, 2], 15),
])
def test_invalid_ema_inputs(scores, rows, span):
    with pytest.raises(ResearchError):
        ema_panel(scores, np.asarray(rows), span)


def fake_inference(tmp_path, monkeypatch):
    root = tmp_path / 'bundle'
    (root / 'configs').mkdir(parents=True)
    cfg = {'weights': {'LightGBM': .375, 'XGBoost': .375, 'MLP': .25}, 'lightgbm_columns': list(range(42))}
    (root / 'configs/strategy.json').write_text(json.dumps(cfg), encoding='utf-8')
    dates = np.array([20220104, 20220105, 20220106, 20220107])
    inputs = {'dates': dates, 'codes': ('000001.SZ', '000002.SZ'), 'quote': {'close': np.arange(8.).reshape(4, 2)},
              'eligible': np.ones((4, 2), bool), 'benchmark': np.arange(4.), 'first': 0}
    recorded = {}
    def model_scores(bundle, selection, quote, eligible, benchmark, dates, rows, first, scratch):
        recorded.update(bundle=bundle, selection=selection, quote=quote, eligible=eligible, rows=rows.copy())
        # Depend exclusively on actual requested history; a future price edit cannot affect a past score.
        base = quote['close'][rows].astype(np.float32)
        return {'LightGBM': base + np.float32(.1234567), 'XGBoost': base * np.float32(.7654321), 'MLP': -base}
    predict = SimpleNamespace(__file__=str(root / 'q5risk/predict.py'), model_scores=model_scores)
    return SimpleNamespace(predict=predict), inputs, recorded, cfg


def test_inference_original_float_order_date_binding_and_readonly_cache(tmp_path, monkeypatch):
    reference, inputs, calls, cfg = fake_inference(tmp_path, monkeypatch)
    rows = np.array([0, 1, 2])
    result = infer_scores(reference, inputs, rows, tmp_path / 'scratch')
    cache = tmp_path / 'scratch/frozen_alpha'
    raw = {name: np.load(cache / f'{name}.npy') for name in cfg['weights']}
    expected = sum(weight * raw[name].astype(np.float64) for name, weight in cfg['weights'].items())
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64 and not result.flags.writeable
    assert all(value.dtype == np.float32 for value in raw.values())
    np.testing.assert_array_equal(calls['rows'], rows)  # no original days-1 shift
    np.testing.assert_array_equal(np.load(cache / 'dates.npy'), inputs['dates'][rows])
    assert calls['eligible'] is inputs['eligible']
    assert calls['quote'] is inputs['quote']
    manifest = json.loads((cache / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['model_order'] == list(cfg['weights'])
    assert set(manifest['files']) >= {'dates.npy', 'rows.npy', 'codes.npy', 'raw_score.npy', 'LightGBM.npy'}
    with pytest.raises(ResearchError) as error:
        infer_scores(reference, inputs, rows, tmp_path / 'scratch')
    assert error.value.code == 'SCORE_CACHE_EXISTS'


def test_inference_future_price_perturbation_and_bad_output(tmp_path, monkeypatch):
    reference, inputs, _, _ = fake_inference(tmp_path, monkeypatch)
    rows = np.array([0, 1])
    first = infer_scores(reference, inputs, rows, tmp_path / 'one')
    inputs['quote']['close'][2:] = 1e9
    np.testing.assert_array_equal(first, infer_scores(reference, inputs, rows, tmp_path / 'two'))
    reference.predict.model_scores = lambda *args: {'LightGBM': np.zeros((2, 2), dtype=np.float32)}
    with pytest.raises(ResearchError) as error:
        infer_scores(reference, inputs, rows, tmp_path / 'bad')
    assert error.value.code == 'MODEL_SCORES'


def test_cache_cannot_write_inside_external_bundle(tmp_path, monkeypatch):
    reference, inputs, _, _ = fake_inference(tmp_path, monkeypatch)
    with pytest.raises(ResearchError) as error:
        infer_scores(reference, inputs, np.array([0, 1]), tmp_path / 'bundle/cache')
    assert error.value.code == 'SCORE_CACHE_PATH'


@pytest.mark.parametrize('defect', ['float64', 'infinity', 'missing_eligible', 'shape'])
def test_each_model_output_contract_checked(tmp_path, monkeypatch, defect):
    reference, inputs, _, cfg = fake_inference(tmp_path, monkeypatch)
    raw = {name: np.ones((2, 2), dtype=np.float32) for name in cfg['weights']}
    if defect == 'float64':
        raw['MLP'] = raw['MLP'].astype(np.float64)
    elif defect == 'infinity':
        inputs['eligible'][0, 0] = False
        for value in raw.values():
            value[0, 0] = np.nan
        raw['MLP'][0, 0] = np.inf
    elif defect == 'missing_eligible':
        raw['MLP'][0, 0] = np.nan
    else:
        raw['MLP'] = raw['MLP'][:1]
    reference.predict.model_scores = lambda *args: raw
    with pytest.raises(ResearchError) as error:
        infer_scores(reference, inputs, np.array([0, 1]), tmp_path / 'scratch')
    assert error.value.code == 'MODEL_SCORES'


def test_inference_checks_benchmark_on_actual_date_before_call(tmp_path, monkeypatch):
    reference, inputs, _, _ = fake_inference(tmp_path, monkeypatch)
    inputs['benchmark'][1] = np.nan
    def forbidden(*args):
        pytest.fail('must fail before inference')
    reference.predict.model_scores = forbidden
    with pytest.raises(ResearchError, match='actual signal dates'):
        infer_scores(reference, inputs, np.array([1]), tmp_path / 'scratch')
    assert not (tmp_path / 'scratch').exists()
