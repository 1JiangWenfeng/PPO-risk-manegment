from datetime import date, timedelta
import math

import polars as pl
import pytest

from cvar_portfolio.etf_rotation.allocation import (
    build_targets, capped_inverse_vol, choose_proxies, target_weights)
from cvar_portfolio.etf_rotation.universe import SCHEMA
from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA

DAY = date(2022, 1, 7)


def eligible(items, day=DAY):
    return pl.DataFrame([dict(date=day, ts_code=c, group_id=g, asset_type='industry',
        history_count=252, amount20=a, vol60=v, member_eligible=True,
        proxy_eligible=ok, reason='eligible' if ok else 'invalid_vol60')
        for c, g, a, v, ok in items], schema=SCHEMA)


def scores(items, day=DAY):
    return pl.DataFrame([dict(date=day, group_id=g, return60=r, vol60=.9,
        score=s, valid=ok, reason='valid' if ok else 'incomplete')
        for g, r, s, ok in items], schema=SCORE_SCHEMA)


def test_cap_redistributes_without_changing_equity_budget():
    w = capped_inverse_vol({'a': .01, 'b': .04}, 2/3)
    assert w == pytest.approx({'a': .5, 'b': 1/6})


@pytest.mark.parametrize('vols,equity,cap', [({}, .1, .5), ({'a': 0}, 0, .5),
    ({'a': -1}, 0, .5), ({'a': math.nan}, 0, .5), ({'a': math.inf}, 0, .5),
    ({'a': .1}, .6, .5), ({'a': .1}, -.1, .5), ({}, 0, 0), ({}, math.nan, .5)])
def test_invalid_allocation(vols, equity, cap):
    with pytest.raises(ValueError): capped_inverse_vol(vols, equity, cap)


def test_empty_and_zero_budget():
    assert capped_inverse_vol({}, 0) == {}
    assert capped_inverse_vol({'a': .1}, 0) == {'a': 0}


def test_proxy_liquidity_ties_invalid_vol_and_date():
    pool = eligible([('bad', 'g', 100., None, True), ('z', 'g', 20., .1, True),
                     ('a', 'g', 20., .2, True), ('off', 'g', 50., .1, False)])
    pool = pl.concat([pool, eligible([('future', 'g', 1000., .1, True)], DAY+timedelta(days=3))])
    assert choose_proxies(pool.reverse(), DAY)['ts_code'].to_list() == ['a']


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_equity_budget_k_and_proxy_own_vol(k):
    pool = eligible([(str(i), str(i), 20., v, True) for i, v in enumerate([.01, .04, .1][:k])])
    score = scores([(str(i), .1, 10-i, True) for i in range(k)])
    w = target_weights(score, pool, 'bond', 'rotation')
    assert w['bond'] == pytest.approx(1-k/3)
    assert sum(w.values()) == pytest.approx(1)
    assert all(0 <= v <= .5 for c, v in w.items() if c != 'bond')
    if k == 2: assert w['0'] == pytest.approx(.5)


def test_rank_ties_shuffle_and_controls():
    pool = eligible([(g, g, 20., .1, True) for g in 'abcde'])
    score = scores([(g, -.1 if g == 'e' else .1, 10., True) for g in 'abcde'])
    main = target_weights(score.reverse(), pool.reverse(), 'bond', 'rotation')
    assert main == pytest.approx({'a': 1/3, 'b': 1/3, 'c': 1/3, 'bond': 0})
    assert target_weights(score, pool, 'bond', 'all_industries') == pytest.approx(
        {**{g: .2 for g in 'abcde'}, 'bond': 0})
    assert target_weights(score, pool, 'bond', 'treasury_hold') == {'bond': 1}


def test_build_diagnostics_raw_weights_skips_and_dropouts():
    next_day = DAY + timedelta(days=7)
    pool = eligible([('a', 'a', 20., .01, True), ('b', 'b', 20., .04, True)])
    score = scores([('a', .1, 5., True), ('b', .1, 4., True),
                    ('missing', .1, 3., True), ('negative', -.1, 2., True),
                    ('invalid', .1, 1., False)])
    pool = pl.concat([pool, eligible([('b', 'b', 20., .04, True)], next_day)])
    score = pl.concat([score, scores([('b', .1, 2., True)], next_day)])
    schedule = pl.DataFrame({'signal_date': [DAY, next_day],
                             'execute_date': [DAY+timedelta(days=3), next_day+timedelta(days=3)]})
    targets, audit = build_targets(score, pool, schedule, 'bond', 'rotation')
    a = audit.filter(pl.col('group_id') == 'a').row(0, named=True)
    assert a['raw_weight'] == pytest.approx((2/3)*.8)
    assert a['weight'] == .5
    assert a['reason'] == 'selected'
    assert set(audit['reason']) >= {'selected', 'no_eligible_proxy', 'invalid_score:incomplete'}
    assert 'a' not in targets.filter(pl.col('signal_date') == next_day)['ts_code'].to_list()
    assert targets.filter(pl.col('signal_date') == next_day)['weight'].sum() == pytest.approx(1)


def test_negative_momentum_reason_and_top3_reason():
    pool = eligible([(g, g, 20., .1, True) for g in 'abcde'])
    score = scores([(g, -.1 if g == 'e' else .1, 10-i, True) for i, g in enumerate('abcde')])
    schedule = pl.DataFrame({'signal_date': [DAY], 'execute_date': [DAY+timedelta(days=3)]})
    _, audit = build_targets(score, pool, schedule, 'bond', 'rotation')
    assert dict(zip(audit['group_id'], audit['reason']))['d'] == 'rank_beyond_top3'
    assert dict(zip(audit['group_id'], audit['reason']))['e'] == 'non_positive_momentum'


def test_reject_mixed_dates_duplicate_groups_and_bad_schedule():
    pool = eligible([('a', 'a', 20., .1, True)])
    score = scores([('a', .1, 1., True)], DAY+timedelta(days=1))
    with pytest.raises(ValueError, match='one signal date'):
        target_weights(score, pool, 'bond', 'rotation')
    schedule = pl.DataFrame({'signal_date': [DAY], 'execute_date': [DAY]})
    with pytest.raises(ValueError, match='execution'):
        build_targets(score, pool, schedule, 'bond', 'rotation')


def test_same_day_different_codes_duplicate_proxy_group_is_rejected():
    pool = eligible([('a', 'g', 20., .1, True), ('b', 'g', 30., .2, True)])
    with pytest.raises(ValueError, match='duplicate proxy group'):
        target_weights(scores([('g', .1, 1., True)]), pool, 'bond', 'rotation')
