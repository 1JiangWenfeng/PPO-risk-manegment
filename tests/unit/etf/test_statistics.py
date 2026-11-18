from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.etf.metrics import cvar_loss, sharpe
from cvar_portfolio.etf.statistics import paired_intervals, stationary_indices


def sample(n=200):
    # Deliberately synthetic calendar, not an exchange calendar assertion.
    dates = [date(2021, 1, 1) + timedelta(days=i) for i in range(n)]
    r = np.random.default_rng(8).normal(.001, .01, n)
    return pl.DataFrame({'date': dates, 'a': r, 'b': r}), {'expected_dates': dates}


def test_reproducible_shared_blocks():
    a = stationary_indices(200, 20, 1000, 20240101)
    assert a.shape == (1000, 200)
    assert np.array_equal(a, stationary_indices(200, 20, 1000, 20240101))
    assert a.min() >= 0 and a.max() < 200
    rng = np.random.default_rng(20240101)
    reference = np.empty_like(a)
    for b in range(1000):
        reference[b, 0] = rng.integers(200)
        for t in range(1, 200):
            reference[b, t] = (rng.integers(200) if rng.random() < 1/20
                               else (reference[b, t-1]+1) % 200)
    assert np.array_equal(a, reference)


@pytest.mark.parametrize('args', [(0,20,10,1), (20,0,10,1), (20,.5,10,1),
                                 (20,20,0,1), (2.5,20,10,1), (20,np.nan,10,1)])
def test_invalid_indices(args):
    with pytest.raises(ValueError):
        stationary_indices(*args)


def test_identical_nonconstant_arms_exact_zero_and_all_blocks():
    frame, config = sample()
    result = paired_intervals(frame, [('a', 'b')], config)
    assert result.height == 6
    assert result['mean_block'].unique().sort().to_list() == [10., 20., 40.]
    assert result['status'].unique().to_list() == ['formal']
    assert result['direction'].unique().to_list() == ['equal']
    for col in ('observed', 'ci_low', 'ci_high'):
        assert result[col].to_list() == [0.] * 6
    assert result['valid_repeats'].to_list() == [1000] * 6
    assert result['tail_weight'].to_list() == [10.] * 6


def test_recomputes_metrics_with_shared_indices(monkeypatch):
    frame, config = sample(8)
    frame = frame.with_columns((pl.col('a') * 2 + .001).alias('b'))
    indices = np.tile(np.arange(8)[::-1], (1000, 1))
    calls = []
    def fixed(n, mean_block, repeats, seed):
        calls.append((n, mean_block, repeats, seed))
        return indices
    monkeypatch.setattr('cvar_portfolio.etf.statistics.stationary_indices', fixed)
    result = paired_intervals(frame, [('a', 'b'), ('b', 'a')], config)
    assert len(calls) == 3  # once per block, shared by all pairs/cost columns
    for metric, function in [('sharpe', sharpe), ('cvar_loss', cvar_loss)]:
        expected = function(frame['a'].to_numpy()) - function(frame['b'].to_numpy())
        row = result.filter((pl.col('candidate') == 'a') & (pl.col('metric') == metric)).row(0, named=True)
        assert row['observed'] == pytest.approx(expected)
        assert row['ci_low'] == pytest.approx(expected)
        assert row['status'] == 'insufficient_sample'
        assert row['direction'] == 'undefined'


@pytest.mark.parametrize('damage', ['missing_all', 'missing_one', 'nan', 'duplicate', 'unsorted', 'extra'])
def test_complete_calendar_and_finite_alignment_required(damage):
    frame, config = sample(12)
    if damage == 'missing_all':
        frame = frame.filter(pl.col('date') != config['expected_dates'][3])
    elif damage == 'missing_one':
        frame = frame.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col('b')).alias('b'))
    elif damage == 'nan':
        frame = frame.with_columns(pl.lit(float('nan')).alias('b'))
    elif damage == 'duplicate':
        frame = pl.concat([frame, frame.tail(1)])
    elif damage == 'unsorted':
        frame = frame.reverse()
    else:
        config['expected_dates'] = config['expected_dates'][:-1]
    with pytest.raises(ValueError):
        paired_intervals(frame, [('a', 'b')], config)


def test_calendar_mandatory_and_alias():
    frame, config = sample(2)
    with pytest.raises(ValueError, match='calendar|expected_dates'):
        paired_intervals(frame, [('a', 'b')], {})
    result = paired_intervals(frame, [('a', 'b')], {'market_calendar': config['expected_dates']})
    assert result.height == 6


def test_constant_sharpe_is_degenerate_not_zero():
    frame, config = sample()
    result = paired_intervals(frame.with_columns(pl.lit(.01).alias('a')), [('a', 'b')], config)
    s = result.filter(pl.col('metric') == 'sharpe')
    assert s['observed'].null_count() == 3
    assert s['ci_low'].null_count() == 3
    assert s['valid_repeats'].to_list() == [0] * 3
    assert s['status'].to_list() == ['degenerate_sharpe'] * 3
    assert result['direction'].unique().to_list() == ['undefined']


@pytest.mark.parametrize('degenerate, status', [(51, 'unreliable_intervals'), (50, 'formal')])
def test_degenerate_repeats_not_redrawn(monkeypatch, degenerate, status):
    frame, config = sample()
    def mostly_degenerate(n, mean_block, repeats, seed):
        idx = np.tile(np.arange(n), (repeats, 1))
        idx[:degenerate] = 0
        return idx
    monkeypatch.setattr('cvar_portfolio.etf.statistics.stationary_indices', mostly_degenerate)
    result = paired_intervals(frame, [('a', 'b')], config)
    s = result.filter(pl.col('metric') == 'sharpe')
    assert s['valid_repeats'].to_list() == [1000-degenerate] * 3
    assert s['status'].to_list() == [status] * 3
    assert result['direction'].unique().to_list() == ['undefined' if degenerate > 50 else 'equal']


def test_interval_matches_independent_percentiles(monkeypatch):
    frame, config = sample(200)
    frame = frame.with_columns(pl.Series('b', np.random.default_rng(19).normal(.002, .02, 200)))
    indices = stationary_indices(200, 20, 1000, 20240101)
    monkeypatch.setattr('cvar_portfolio.etf.statistics.stationary_indices', lambda *args: indices)
    result = paired_intervals(frame, [('a', 'b')], config)
    for metric, function in [('sharpe', sharpe), ('cvar_loss', cvar_loss)]:
        values = [function(frame['a'].to_numpy()[idx]) - function(frame['b'].to_numpy()[idx]) for idx in indices]
        row = result.filter(pl.col('metric') == metric).row(0, named=True)
        assert [row['ci_low'], row['ci_high']] == pytest.approx(np.quantile(values, [.025, .975]))


def test_protocol_settings_and_fixed_sensitivities():
    frame, config = sample(2)
    config['proposed'] = {'statistics_rules': {'status': 'pending', 'values': {'bootstrap_seed': 20240101}}}
    assert paired_intervals(frame, [('a', 'b')], config).height == 6
    config['sensitivity_blocks'] = [10]
    with pytest.raises(ValueError, match='fixed blocks'):
        paired_intervals(frame, [('a', 'b')], config)


@pytest.mark.parametrize('dates', [
    [date(2023,12,29), date(2024,1,2)],
    [date(2026,9,30), date(2026,10,8)],
])
def test_evaluation_boundaries(dates):
    frame = pl.DataFrame({'date': dates, 'a': [.01, -.01], 'b': [.01, -.01]})
    with pytest.raises(ValueError, match='boundary|final_end'):
        paired_intervals(frame, [('a', 'b')], {'expected_dates': dates})


@pytest.mark.parametrize('settings', [
    {'minimum_valid_repetitions': 1, 'bootstrap_repetitions': 1},
    {'minimum_valid_repetitions': 949},
    {'minimum_valid_repetitions': 1},
    {'minimum_valid_repetitions': 1001},
    {'bootstrap_repetitions': 950},
    {'bootstrap_repetitions': 999},
    {'bootstrap_repetitions': 1001},
])
@pytest.mark.parametrize('nested', [False, True])
def test_runtime_cannot_weaken_fixed_bootstrap_contract(settings, nested):
    frame, config = sample(200)
    if nested:
        config['proposed'] = {'statistics_rules': {'values': settings}}
    else:
        config.update(settings)
    with pytest.raises(ValueError, match='950|1000'):
        paired_intervals(frame, [('a', 'b')], config)


def test_stricter_valid_threshold_is_respected_without_redraw(monkeypatch):
    frame, config = sample(200)
    config['minimum_valid_repetitions'] = 960
    calls = []
    def fixed(n, mean_block, repeats, seed):
        calls.append(repeats)
        idx = np.tile(np.arange(n), (repeats, 1))
        idx[:50] = 0
        return idx
    monkeypatch.setattr('cvar_portfolio.etf.statistics.stationary_indices', fixed)
    result = paired_intervals(frame, [('a', 'b')], config)
    s = result.filter(pl.col('metric') == 'sharpe')
    assert calls == [1000, 1000, 1000]
    assert s['valid_repeats'].to_list() == [950] * 3
    assert s['status'].to_list() == ['unreliable_intervals'] * 3
    assert result['direction'].unique().to_list() == ['undefined']


def test_low_repeat_numerical_indices_are_not_a_formal_report():
    # General index generator remains useful for algorithmic unit diagnostics.
    assert stationary_indices(200, 20, 1, 20240101).shape == (1, 200)
    frame, config = sample(200)
    config['bootstrap_repetitions'] = 1
    with pytest.raises(ValueError, match='exactly 1000'):
        paired_intervals(frame, [('a', 'b')], config)
