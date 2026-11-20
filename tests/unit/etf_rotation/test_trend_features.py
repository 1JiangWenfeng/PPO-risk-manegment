from datetime import date, timedelta

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import pytest

from cvar_portfolio.etf_rotation.data import CALENDAR_SCHEMA
from cvar_portfolio.etf_rotation.signals import RETURN_SCHEMA
from cvar_portfolio.etf_rotation.trend_features import build_trend_features, trend_window


def fixture(n=150):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(n)]
    calendar = pl.DataFrame([dict(trade_date=d, known_at=None, source_sha256='x')
                             for d in days], schema=CALENDAR_SCHEMA)
    returns = pl.DataFrame([dict(date=d, group_id='g', daily_return=.01 if i % 2 else -.004,
                                 valid=True, reason='valid') for i, d in enumerate(days)],
                           schema=RETURN_SCHEMA)
    return returns, calendar, days


def test_linear_prices_have_known_means_and_signs():
    p = np.arange(1., 62.)
    f = trend_window(list(p[1:] / p[:-1] - 1))
    assert f['ma5'] == pytest.approx(59.)
    assert f['ma60'] == pytest.approx(31.5)
    assert f['prev_ma60'] == pytest.approx(30.5)
    assert f['order_raw'] == 6 and f['direction_raw'] == 4
    assert f['gap_raw'] == pytest.approx(((59/56.5-1)+(56.5/51.5-1)+(51.5/31.5-1))/3)


def test_flat_and_missing_are_distinct():
    f = trend_window([0.] * 60)
    assert [f[k] for k in ['order_raw', 'gap_raw', 'direction_raw']] == [0., 0., 0.]
    assert trend_window([0.] * 59) is None
    assert trend_window([None] + [0.] * 59) is None


@pytest.mark.parametrize('bad', [None, float('nan'), float('inf'), -1., -2.])
def test_invalid_window(bad):
    assert trend_window([bad] + [0.] * 59) is None


def test_downward_and_mixed_hand_calculation():
    f = trend_window([-.01] * 60)
    assert f['order_raw'] == -6 and f['direction_raw'] == -4
    prices = np.r_[np.arange(1., 42.), np.arange(40., 20., -1.)]
    f = trend_window(list(prices[1:] / prices[:-1] - 1))
    now = [prices[-n:].mean() for n in (5, 10, 20, 60)]
    prior = [prices[-n-1:-1].mean() for n in (5, 10, 20, 60)]
    assert f['order_raw'] == sum(np.sign(now[i]-now[j]) for i in range(4) for j in range(i+1, 4))
    assert abs(f['order_raw']) < 6
    assert f['direction_raw'] == sum(np.sign(a-b) for a, b in zip(now, prior))
    assert f['gap_raw'] == pytest.approx(sum(now[i]/now[i+1]-1 for i in range(3))/3)


def test_future_perturbation_and_truncation():
    returns, calendar, days = fixture(90)
    expected = build_trend_features(returns, calendar).filter(pl.col('date') <= days[74])
    altered = returns.with_columns(pl.when(pl.col('date') > days[74]).then(5.)
                                  .otherwise(pl.col('daily_return')).alias('daily_return'))
    assert_frame_equal(expected, build_trend_features(altered, calendar).head(75))
    assert_frame_equal(expected, build_trend_features(returns.head(75), calendar.head(75)))


@pytest.mark.parametrize('mode', ['absent', 'invalid', 'null', 'loss'])
def test_missing_day_requires_full_new_warmup(mode):
    returns, calendar, days = fixture()
    if mode == 'absent':
        returns = returns.filter(pl.col('date') != days[70])
    elif mode == 'invalid':
        returns = returns.with_columns((pl.col('date') != days[70]).alias('valid'))
    else:
        returns = returns.with_columns(pl.when(pl.col('date') == days[70])
                                      .then(None if mode == 'null' else -1.)
                                      .otherwise(pl.col('daily_return')).alias('daily_return'))
    result = build_trend_features(returns, calendar)
    assert result.height == 150
    assert result.row(58, named=True)['reason'] == 'insufficient_history'
    assert result.row(69, named=True)['valid']
    for row in result.slice(70, 60).to_dicts():
        assert row['reason'] == 'invalid_window'
        assert row['ma5'] is None and row['order_raw'] is None
    assert result.row(130, named=True)['valid']


def test_future_group_and_ordering():
    returns, calendar, days = fixture(90)
    late = returns.tail(10).with_columns(pl.lit('new').alias('group_id'))
    result = build_trend_features(pl.concat([late, returns]).reverse(), calendar.reverse())
    assert result.filter(pl.col('group_id') == 'new')['date'].min() == days[80]
    assert result.height == 100
    assert result.schema['valid'] == pl.Boolean
    assert result.schema['ma5'] == pl.Float64


def test_reject_duplicate_and_outside_keys():
    returns, calendar, _ = fixture(90)
    for r, c in [(pl.concat([returns, returns.head(1)]), calendar),
                 (returns, pl.concat([calendar, calendar.head(1)])),
                 (returns, calendar.head(89))]:
        with pytest.raises(ValueError):
            build_trend_features(r, c)


def test_overflow_reason_and_empty_schema():
    returns, calendar, _ = fixture(60)
    huge = returns.with_columns(pl.lit(1e100).alias('daily_return'))
    row = build_trend_features(huge, calendar).tail(1).row(0, named=True)
    assert row['reason'] == 'nonfinite_feature' and row['ma60'] is None
    empty = build_trend_features(returns.head(0), calendar)
    assert empty.height == 0 and empty.schema['ma60'] == pl.Float64
