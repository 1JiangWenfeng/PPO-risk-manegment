from datetime import date

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.etf_rotation.trend_scores import rank_components, build_trend_scores
from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA
from cvar_portfolio.etf_rotation.universe import SCHEMA
from cvar_portfolio.etf_rotation.allocation import build_targets


def fixture(groups=('a', 'b')):
    day = date(2020, 12, 31)
    raw = pl.DataFrame([dict(date=day, group_id=g, order_raw=float(i), gap_raw=float(i),
                            direction_raw=float(i), valid=True, reason='valid') for i, g in enumerate(groups)])
    base = pl.DataFrame([dict(date=day, group_id=g, return60=.1 if i == 0 else -.1,
                             vol60=.01, score=999., valid=True, reason='valid')
                         for i, g in enumerate(groups)], schema=SCORE_SCHEMA)
    eligible = pl.DataFrame([dict(date=day, ts_code=g.upper(), group_id=g, asset_type='industry',
        history_count=300, amount20=20e6, vol60=.01, member_eligible=True,
        proxy_eligible=True, reason='eligible') for g in groups], schema=SCHEMA)
    schedule = pl.DataFrame(dict(signal_date=[day], execute_date=[date(2021, 1, 4)]))
    return raw, base, eligible, schedule, base.clone()


def test_average_ranks_and_single_member():
    rows = pl.DataFrame(dict(group_id=['a','b','c'], order_raw=[1.,1.,3.],
                            gap_raw=[1.,1.,3.], direction_raw=[1.,1.,3.]))
    np.testing.assert_array_equal(rank_components(rows)['score'].to_numpy(), [-.25,-.25,.5])
    assert rank_components(rows.head(1))['score'].item() == 0.
    assert rank_components(rows.head(0)).height == 0


@pytest.mark.parametrize('value', [None, float('nan'), float('inf')])
def test_nonfinite_rank_rejected(value):
    rows = fixture()[0].with_columns(pl.lit(value, dtype=pl.Float64).alias('gap_raw'))
    with pytest.raises(ValueError, match='nonfinite_rank_input'):
        rank_components(rows)


def test_filter_order_previous_year_signal_and_reference_values_ignored():
    args = fixture()
    scores, detail, audit = build_trend_scores(*args)
    assert scores['score'].to_list() == [-.5, .5]
    assert scores['return60'].to_list() == [.1, -.1]
    assert scores['date'].min() == date(2020, 12, 31)
    targets, diagnostics = build_targets(scores, args[2], args[3], 'T', 'rotation')
    assert 'B' not in targets['ts_code'].to_list()
    assert diagnostics.filter(pl.col('group_id') == 'b')['reason'].item() == 'non_positive_momentum'
    changed = args[-1].with_columns(pl.lit(float('nan')).alias('score'), pl.lit(999.).alias('return60'))
    assert_frame_equal(scores, build_trend_scores(*args[:-1], changed)[0])
    assert detail.filter(pl.col('eligible')).height == 2
    assert audit['candidate_count'] == 2


def test_no_proxy_excluded_and_reference_key_drift():
    raw, base, eligible, schedule, reference = fixture()
    eligible = eligible.filter(pl.col('group_id') == 'a')
    reference = reference.with_columns((pl.col('group_id') == 'a').alias('valid'))
    scores, detail, _ = build_trend_scores(raw, base, eligible, schedule, reference)
    assert scores['score'].to_list() == [0., None]
    assert scores['valid'].to_list() == [True, False]
    assert detail.filter(pl.col('group_id') == 'b')['reason'].item() == 'no_eligible_proxy'
    with pytest.raises(ValueError, match='candidate_drift'):
        build_trend_scores(raw, base, eligible, schedule, base)


@pytest.mark.parametrize('kind', ['missing', 'invalid', 'null', 'duplicate'])
def test_raw_candidate_drift_fails_closed(kind):
    raw, *rest = fixture()
    if kind == 'missing': raw = raw.head(1)
    elif kind == 'invalid': raw = raw.with_columns(pl.lit(False).alias('valid'))
    elif kind == 'null': raw = raw.with_columns(pl.lit(None, dtype=pl.Float64).alias('gap_raw'))
    else: raw = pl.concat([raw, raw.head(1)])
    with pytest.raises(ValueError, match='candidate_drift'):
        build_trend_scores(raw, *rest)


def test_empty_candidates_and_tied_group_order():
    raw, base, eligible, schedule, reference = fixture(('d','c','b','a'))
    raw = raw.with_columns(pl.lit(1.).alias('order_raw'), pl.lit(1.).alias('gap_raw'), pl.lit(1.).alias('direction_raw'))
    base = base.with_columns(pl.lit(.1).alias('return60'))
    scores, _, _ = build_trend_scores(raw, base, eligible, schedule, reference)
    targets, _ = build_targets(scores, eligible, schedule, 'T', 'rotation')
    assert set(targets['ts_code']) == {'A','B','C','T'}
    empty_ref = reference.with_columns(pl.lit(False).alias('valid'))
    scores, detail, audit = build_trend_scores(raw, base, eligible.head(0), schedule, empty_ref)
    assert scores['score'].null_count() == 4
    assert not detail['eligible'].any()
    assert audit['candidate_count'] == 0


def test_base_invalid_group_is_not_ranked_and_proxy_tie_uses_code():
    raw, base, eligible, schedule, reference = fixture()
    base = base.with_columns((pl.col('group_id') == 'a').alias('valid'))
    reference = reference.with_columns((pl.col('group_id') == 'a').alias('valid'))
    alternate = eligible.head(1).with_columns(pl.lit('0').alias('ts_code'))
    scores, detail, _ = build_trend_scores(raw, base, pl.concat([eligible, alternate]), schedule, reference)
    assert scores['score'].to_list() == [0., None]
    assert detail.filter(pl.col('group_id') == 'a')['ts_code'].item() == '0'
    assert detail.filter(pl.col('group_id') == 'b')['reason'].item() == 'base_invalid'
    assert detail.filter(pl.col('group_id') == 'b')['raw_reason'].item() == 'valid'
