import math
import polars as pl
import pytest
from cvar_portfolio.etf.contracts import FEATURE_NAMES, InvalidData
from cvar_portfolio.etf.preprocessing import fit_processor, transform


def test_processor_is_frozen():
    p = fit_processor(pl.DataFrame({'x':[1.,2.,3.,4.]}), ('x',), ())
    before = repr(p)
    out = transform(pl.DataFrame({'x':[None, 1000.]}), p)
    assert out['missing_x'].to_list() == [1,0]
    assert repr(p) == before
    assert out['x'][1] == pytest.approx((p['x']['upper']-p['x']['median'])/p['x']['scale'])
    assert out['x'][0] == 0


def test_full_frame_order_threshold_and_labels():
    names = FEATURE_NAMES
    train = pl.DataFrame({'signal_date':['2020-01-01']*4, 'ts_code':['a','b','c','d'], 'label':[1,2,3,4], **{n:[1.,2.,3.,4.] for n in names}})
    p = fit_processor(train, names, names[-3:])
    row = {n:[None if i < 2 else 1000.] for i,n in enumerate(names)}
    out = transform(pl.DataFrame({'signal_date':['2021-01-01'], 'ts_code':['a'], 'label':[9], **row}), p)
    assert out.columns == ['signal_date','ts_code','label',*names,*['missing_'+n for n in names]]
    assert out['label'].to_list() == [9]
    assert out[names[-1]][0] == 1000
    assert out['missing_'+names[0]][0] == 1
    row[names[2]] = [float('nan')]
    with pytest.raises(InvalidData): transform(pl.DataFrame(row), p)


def test_missing_training_column_fails():
    with pytest.raises(InvalidData): fit_processor(pl.DataFrame({'x':[None, float('nan'),float('inf')]}), ('x',), ())


def test_scale_fallbacks_and_linear_quantiles():
    p = fit_processor(pl.DataFrame({'x':[1.,1.,1.,1.,5.], 'y':[7.]*5}), ('x','y'), ())
    assert p['x']['scale'] == 4
    assert p['x']['scale_reason'] == 'range'
    assert p['y']['scale'] == 1
    assert p['y']['scale_reason'] == 'constant'
    assert p['x']['upper'] == pytest.approx(4.84)


def test_hash_and_annual_freeze():
    a = pl.DataFrame({'signal_date':['2020-01-01','2020-01-02'], 'ts_code':['a','b'], 'x':[1.,2.]})
    p = fit_processor(a, ('x',), ())
    before = repr(p)
    transform(pl.DataFrame({'x':[100.]}), p)
    assert repr(p) == before
    assert p['__meta__']['fit_key_hash'] == fit_processor(a.reverse(), ('x',), ())['__meta__']['fit_key_hash']
    assert p['__meta__']['fit_key_hash'] != fit_processor(a.with_columns(pl.lit('c').alias('ts_code')), ('x',), ())['__meta__']['fit_key_hash']
