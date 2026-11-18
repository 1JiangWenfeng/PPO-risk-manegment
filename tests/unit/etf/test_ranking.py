import numpy as np
import pytest

from cvar_portfolio.etf.ranking import day_weights, mean_rank_ic, relevance5


def test_average_ties_and_constant_labels():
    assert relevance5(np.array([1., 1., 2., 3., 4.])).tolist() == [0, 0, 2, 3, 4]
    assert len(set(relevance5(np.ones(7)))) == 1
    assert relevance5(np.arange(10.)).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_daily_weights_equal_day_mass_and_mean_one():
    weights = day_weights(np.array(['a', 'a', 'b', 'b', 'b']))
    assert weights == pytest.approx([1.25, 1.25, 5/6, 5/6, 5/6])
    assert weights[:2].sum() == pytest.approx(weights[2:].sum())
    assert weights.mean() == pytest.approx(1.)


def test_constant_predictions_contribute_zero_with_fixed_denominator():
    value, diag = mean_rank_ic(np.array([0, 0, 0, 1, 2, 3]), np.tile([1, 2, 3], 2), np.repeat(['a', 'b'], 3))
    assert value == pytest.approx(.5)
    assert diag['evaluable_days'] == 2
    assert diag['constant_prediction_days'] == 1
    assert diag['standard_ic_undefined_days'] == ['a']
    assert diag['standard_mean_rank_ic'] == pytest.approx(1.)


def test_labels_constant_days_are_excluded_for_all_models():
    value, diag = mean_rank_ic(np.arange(6), np.array([1, 1, 1, 1, 2, 3]), np.repeat(['a', 'b'], 3))
    assert value == pytest.approx(1.)
    assert diag['label_constant_days'] == ['a']
    with pytest.raises(ValueError):
        mean_rank_ic(np.ones(3), np.ones(3), np.repeat('a', 3))


@pytest.mark.parametrize('fn,args', [
    (relevance5, (np.array([np.nan]),)),
    (day_weights, (np.array([]),)),
    (mean_rank_ic, (np.array([np.nan, 2]), np.array([1, 2]), np.array(['a', 'a']))),
])
def test_invalid_arrays_fail(fn, args):
    with pytest.raises(ValueError):
        fn(*args)
