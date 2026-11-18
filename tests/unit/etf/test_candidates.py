import math
from datetime import date
import polars as pl
import pytest
from cvar_portfolio.etf.candidates import common_pool, select_candidates
from cvar_portfolio.etf.contracts import FEATURE_NAMES, InvalidData


def scores(n=10):
    return [(f'E{i:02}', 10.-i) for i in range(n)]


def test_buffer_and_state_paths():
    out = select_candidates(scores(), ('E02',), 'buffered', 10)
    assert out['valid'] and set(out['selected']) == {'E00', 'E02'}
    assert (out['K'], out['H']) == (2, 3)
    assert select_candidates(scores(11), (), 'buffered', 10)['K'] == 3
    assert select_candidates(scores(11), (), 'buffered', 10)['H'] == 4
    assert select_candidates(scores(), ('E02','E01','E00'), 'buffered', 10)['selected'] == ('E00','E01')
    assert select_candidates(scores(), ('gone',), 'buffered', 10)['selected'] == ('E00','E01')
    first = select_candidates(scores(), ('E02',), 'buffered', 10)
    invalid = select_candidates(scores(9), first['selected'], 'buffered', 10)
    assert not invalid['valid'] and not invalid['state_updated'] and invalid['selected'] == ()
    assert set(select_candidates(scores(), first['selected'], 'buffered', 10)['selected']) == set(first['selected'])
    assert select_candidates([('b',1.),('a',1.),('c',0.)], (), 'raw', 2)['selected'] == ('a',)
    assert not select_candidates([('a',1.),('b',1.)], (), 'raw', 2)['valid']
    assert not select_candidates([('a',float('nan')),('b',1.)], (), 'raw', 2)['valid']
    with pytest.raises(InvalidData): select_candidates([('a',1.),('a',2.)], (), 'raw', 2)


def frames():
    day = date(2024,1,2)
    f = pl.DataFrame([dict(signal_date=day, ts_code='a', valid_count=24, audit='feature', **{n: 1. for n in FEATURE_NAMES}), dict(signal_date=day, ts_code='b', valid_count=24, audit='feature', **{n: (None if n == 'ret_20' else 1.) for n in FEATURE_NAMES})])
    u = pl.DataFrame([dict(trade_date=day,ts_code=x,index_id=x,eligible=True,audit='universe') for x in ['a','b']])
    return f,u


def test_pool_audits_raw_and_recounts():
    f,u=frames(); out=common_pool(f,u).sort('ts_code')
    assert out['in_c'].to_list() == [True,False]
    assert out['finite_feature_count'].to_list() == [24,23]
    assert out['universe_audit'].to_list() == ['universe','universe']
    assert out['feature_audit'].to_list() == ['feature','feature']


def test_pool_rejects_duplicate_representatives():
    f,u=frames()
    with pytest.raises(InvalidData): common_pool(f,pl.concat([u,u.head(1)]))
    with pytest.raises(InvalidData): common_pool(f,u.with_columns(pl.lit('same').alias('index_id')))

