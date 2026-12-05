import numpy as np
import pandas as pd
import pytest
from cvar_portfolio.multiasset_ppo import five_state_hmm as h


def test_five_state_filter_matches_sequential_recursion():
    ref, _ = h.original_modules()
    rng = np.random.default_rng(31)
    logs = rng.normal(size=(40, 5))
    transition = rng.uniform(.1, 1, (5, 5))
    transition /= transition.sum(axis=1, keepdims=True)
    initial = np.full(5, .2)
    forward = ref.gaussian_posteriors(logs, initial, transition)[0]
    p = initial
    for i, row in enumerate(logs):
        p = (p if i == 0 else p @ transition)*np.exp(row-row.max())
        p /= p.sum()
        np.testing.assert_allclose(p, forward[i], atol=1e-12, rtol=0)


def test_weighted_anchors_and_original_alert_guard():
    for i, expected in enumerate([1., .8, .6, .4, .2]):
        assert h.preference(np.eye(5)[i]) == expected
    assert h.preference(np.full(5, .2)) == pytest.approx(.6)
    assert h.preference([1, 0, 0, 0, 0], True) == .75
    with pytest.raises(ValueError):
        h.preference([.5, .5, 0])


def test_rolling_excludes_current_and_future_observations(monkeypatch):
    ref, _ = h.original_modules()
    dates = pd.bdate_range('2020-01-01', periods=80).strftime('%Y%m%d').astype(int)
    values = np.random.default_rng(4).normal(size=(80, 3))
    frame = pd.DataFrame(values, columns=h.FEATURES)
    frame.insert(0, 'date', dates)
    windows = []
    def fake_fit(x):
        windows.append(x.copy())
        means = np.arange(5)[:, None]*np.ones((5, 3))/5
        return ref.GaussianRegime(x.mean(axis=0), np.ones(3), means, np.ones((5, 3)),
            np.full((5, 5), .02)+.9*np.eye(5), np.full(5, .2), np.full(5, .2), -1., 1, 7)
    monkeypatch.setattr(h, 'fit', fake_fit)
    before, fits = h.rolling(frame, min_train=10, max_train=25)
    for window, record in zip(windows, fits):
        t = int(np.searchsorted(dates, record['refit_date']))
        np.testing.assert_array_equal(window, values[max(0, t-25):t])
        assert record['active_cutoff'] < record['refit_date']
    changed = frame.copy()
    changed.loc[60:, list(h.FEATURES)] += 1000
    after, _ = h.rolling(changed, min_train=10, max_train=25)
    pd.testing.assert_frame_equal(before[before.date < dates[60]], after[after.date < dates[60]])


def test_em_fits_five_ordered_states():
    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(i*2, .2, size=(100, 3)) for i in range(5)])
    model = h.fit(x)
    assert model is not None and model.means.shape == (5, 3)
    assert np.all(np.diff(model.means.mean(axis=1)) >= 0)
    assert np.all(model.occupancy >= .05)
    np.testing.assert_allclose(model.transition.sum(axis=1), 1, atol=1e-12)
