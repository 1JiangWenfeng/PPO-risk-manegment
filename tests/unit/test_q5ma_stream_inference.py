"""Numerical oracle checks against immutable, original Q5 functions/models."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from cvar_portfolio.q5_multiasset.contracts import MarketPanel
from cvar_portfolio.q5_multiasset.market import _mapped_quotes, _mapped_prepared
from cvar_portfolio.q5_multiasset.sources import load_reference
from cvar_portfolio.q5_multiasset.signals import build_signals
from cvar_portfolio.q5_multiasset.streaming_inference import streaming_engine, stream_model_scores, predict_factor_rows
from cvar_portfolio.q5_multiasset.streaming_storage import readonly_mapping, save_array

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'


@pytest.fixture(scope='module')
def reference():
    return load_reference(BUNDLE)


def quotes(t=800, n=64):
    rng = np.random.default_rng(20261122)
    c = np.exp(np.cumsum(rng.normal(0,.018,(t,n)), axis=0))*20
    q = dict(close=c, open=c*(1+rng.normal(0,.004,(t,n))), high=c*1.03,
             low=c*.97, volume=rng.uniform(1,500,(t,n)), amt=rng.uniform(10,100000,(t,n)),
             vwap=c.copy(), turn=rng.uniform(0,10,(t,n)), pct_chg=rng.normal(0,2,(t,n)))
    for a in q.values():
        a[70:74,2] = np.nan
        a[475:481,7] = np.nan
    q['volume'][150:154,3] = 0.
    q['amt'][min(490,t-1),4] = 1e13
    q['close'][min(230,t-1),9] = 0.
    return q


def test_contract_shares_only_immutable_file_mapping(tmp_path):
    a = save_array(tmp_path/'a.npy', np.ones((3,2)))
    dates = np.array([20240101,20240102,20240103])
    p = MarketPanel(dates,('A','B'),('stock','stock'),a,np.ones((3,2),bool),np.ones((3,2),bool),{'e':a})
    assert np.shares_memory(p.prices,a) and readonly_mapping(p.prices)
    assert p.metadata['e'] is a
    with pytest.raises(ValueError):
        p.prices[0,0] = 2
    writable = np.load(tmp_path/'a.npy',mmap_mode='r+')
    p = MarketPanel(dates,('A','B'),('stock','stock'),writable,np.ones((3,2),bool),np.ones((3,2),bool),{'e':writable})
    writable[0,0] = 3
    assert p.prices[0,0] == 1 and p.metadata['e'][0,0] == 1


def test_mapped_signals_equal_original_with_gaps_ties_missing_and_future(reference,tmp_path):
    rng = np.random.default_rng(9)
    scores = rng.integers(-3,4,(90,64)).astype(float)
    scores[15:22,9] = np.nan
    scores[41] = 1.
    rows = np.r_[np.arange(50),np.arange(51,91)]
    dates = pd.bdate_range('2023-01-02',periods=91).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    codes = tuple(f'{i:06}.SZ' for i in range(64))
    risk = np.ones(scores.shape,bool);risk[:10]=False;risk[16:22,3]=False
    ready = np.arange(90)>=10
    ordinary = build_signals(reference,scores,rows,dates,codes,risk,membership_ready=ready)
    mapped = build_signals(reference,scores,rows,dates,codes,risk,membership_ready=ready,scratch=tmp_path/'signals')
    for name in ('raw_scores','ema_scores','risk_eligible','ranks','q5'):
        np.testing.assert_array_equal(getattr(mapped,name),getattr(ordinary,name))
        assert readonly_mapping(getattr(mapped,name))
    changed=scores.copy();changed[70:]+=100
    future=build_signals(reference,changed,rows,dates,codes,risk,membership_ready=ready,scratch=tmp_path/'future')
    for name in ('raw_scores','ema_scores','risk_eligible','ranks','q5'):
        np.testing.assert_array_equal(getattr(mapped,name)[:70],getattr(future,name)[:70])


def test_mapped_quotes_preparation_exact_and_duplicate_rejection(reference,tmp_path):
    q = quotes(83,12)
    ds = pd.bdate_range('2016-11-01',periods=83).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    codes = np.array([f'{i:06}.SZ' for i in range(12)])
    frame = pl.DataFrame(dict(trade_date=np.repeat(ds,12),ts_code=np.tile(codes,83),
                              **{k:v.ravel() for k,v in q.items()})).filter(pl.int_range(pl.len())%19!=0)
    expected = reference.predict.load_quotes(frame.lazy(),ds,codes,tuple(q))
    actual = _mapped_quotes(frame.lazy(),ds,codes,tuple(q),tmp_path/'raw')
    frame.write_parquet(tmp_path/'source.parquet')
    arrow = _mapped_quotes(frame.lazy(),ds,codes,tuple(q),tmp_path/'arrow',source_path=tmp_path/'source.parquet')
    for k in q:
        np.testing.assert_array_equal(actual[k],expected[k])
        np.testing.assert_array_equal(arrow[k],expected[k])
    eligible,forward,first = reference.predict.prepared_market(expected,ds)
    prepared,got_e,got_f,got_first = _mapped_prepared(actual,ds,tmp_path/'prepared')
    for k in q:
        np.testing.assert_array_equal(prepared[k],expected[k])
    np.testing.assert_array_equal(got_e,eligible)
    np.testing.assert_array_equal(got_f,forward)
    assert first==got_first
    with pytest.raises(ValueError,match='duplicate'):
        _mapped_quotes(pl.concat([frame,frame.head(1)]).lazy(),ds,codes,tuple(q),tmp_path/'duplicate')


def test_mapped_signal_warmup_only_has_empty_membership(reference,tmp_path):
    scores=np.ones((35,4));rows=np.arange(35)
    dates=pd.bdate_range('2023-01-02',periods=35).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    risk=np.zeros(scores.shape,bool)
    a=build_signals(reference,scores,rows,dates,('A','B','C','D'),risk)
    b=build_signals(reference,scores,rows,dates,('A','B','C','D'),risk,scratch=tmp_path/'warmup')
    for field in ('raw_scores','ema_scores','risk_eligible','ranks','q5'):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))


def test_duplicate_rejected_across_arrow_batches(tmp_path):
    codes=np.array([f'{i:06}.SZ' for i in range(33000)])
    dates=np.array([20240101,20240102])
    frame=pl.DataFrame(dict(trade_date=np.repeat(dates,len(codes)),ts_code=np.tile(codes,2),close=1.))
    pl.concat([frame,frame.head(1)]).write_parquet(tmp_path/'source.parquet')
    with pytest.raises(ValueError,match='duplicate'):
        _mapped_quotes(frame.lazy(),dates,codes,('close',),tmp_path/'cache',source_path=tmp_path/'source.parquet')


def test_disk_engine_all_factors_exact_layout_and_future_causality(reference,tmp_path):
    q = quotes(330,64)
    for k in reference.predict.f45.FULL_FIELDS:
        q[k][q[k]<=0] = np.nan
    fields = {k:q[k] for k in reference.predict.f45.FULL_FIELDS}
    b = np.linspace(100,130,330)
    original = reference.predict.f45.Factor45Engine(fields,np.arange(64),q['vwap'],q['turn'],b,prepared=True)
    stored = streaming_engine(reference,fields,q['vwap'],q['turn'],b,tmp_path/'core')
    for name in original.pre:
        if original.pre[name] is not None:
            np.testing.assert_array_equal(stored.pre[name],original.pre[name],err_msg=name)
            assert stored.pre[name].flags.c_contiguous
    for row in (0,21,230,251,329):
        np.testing.assert_array_equal(stored.at(row),original.at(row))
    changed = {k:v.copy() for k,v in fields.items()}
    for a in changed.values(): a[300:]*=7
    later = streaming_engine(reference,changed,q['vwap'],q['turn'],b,tmp_path/'changed')
    np.testing.assert_array_equal(stored.at(299),later.at(299))


def test_all_extra_formulas_future_perturbation_preserves_history(reference):
    q=quotes(360,64)
    dates=pd.bdate_range('2017-01-02',periods=360).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    reference.predict.prepared_market(q,dates)
    changed={k:v.copy() for k,v in q.items()}
    for value in changed.values(): value[330:]*=3.7
    fields=reference.predict.f45.FULL_FIELDS
    original=reference.predict.Factor91Extra({k:q[k] for k in fields},q['turn'])
    future=reference.predict.Factor91Extra({k:changed[k] for k in fields},changed['turn'])
    for name in reference.predict.EXTRA_IDS:
        np.testing.assert_array_equal(original.factor(name)[:330],future.factor(name)[:330],err_msg=name)


def test_cached_model_rejects_misaligned_rows_before_output(reference,tmp_path):
    np.save(tmp_path/'factor-session-rows.npy',np.array([2,3,4]))
    with pytest.raises(ValueError,match='factor row identity mismatch'):
        predict_factor_rows(reference,BUNDLE,{},np.ones((5,2),bool),np.array([4]),np.array([0]),tmp_path)
    assert not (tmp_path/'LightGBM.npy').exists()


def test_original_three_models_exact_across_engine_boundaries(reference,tmp_path):
    q = quotes(n=73)  # Cross the 64-stock Wilder storage boundary.
    ds = pd.bdate_range('2017-01-02',periods=800).strftime('%Y%m%d').to_numpy(dtype=np.int64)
    eligible,_,first = reference.predict.prepared_market(q,ds)
    rows = np.array([260,479,480,481,759,799])
    b = np.linspace(100,130,800)
    selection = json.loads((BUNDLE/'configs/strategy.json').read_text(encoding='utf-8'))
    old = tmp_path/'original'; old.mkdir()
    new = tmp_path/'stream'; new.mkdir()
    expected = reference.predict.model_scores(BUNDLE,selection,q,eligible,b,ds,rows,first,old)
    mapped={k:save_array(tmp_path/'quotes'/(k+'.npy'),v) for k,v in q.items()}
    actual = stream_model_scores(reference,BUNDLE,selection,mapped,eligible,b,ds,rows,first,new)
    assert not list(new.glob('core-*/'))
    stored=np.load(new/'core-rows.npy',mmap_mode='r')
    for chunk in range(first,rows[-1]+1,480):
        end=min(len(ds),chunk+480);history=max(0,chunk-280)
        positions=np.flatnonzero((rows>=chunk)&(rows<end))
        if not len(positions): continue
        engine=reference.predict.f45.Factor45Engine(
            {k:v[history:end] for k,v in q.items() if k in reference.predict.f45.FULL_FIELDS},
            np.arange(73),q['vwap'][history:end],q['turn'][history:end],b[history:end],prepared=True)
        engine.pre['CAL_C23-309']=reference.predict.wilder_factor(q)[history:end]
        for i in positions:
            np.testing.assert_array_equal(stored[i],engine.at(rows[i]-history))
    for k in q:
        np.testing.assert_array_equal(mapped[k],q[k])  # Caller mappings remain usable.
    for name in expected:
        np.testing.assert_array_equal(actual[name],expected[name],err_msg=name)
        assert actual[name].dtype==np.float32
    extras = reference.predict.Factor91Extra({k:q[k] for k in reference.predict.f45.FULL_FIELDS},q['turn'])
    for name in reference.predict.EXTRA_IDS:
        np.testing.assert_array_equal(np.load(new/'extra'/(name+'.npy')),extras.factor(name)[rows],err_msg=name)
