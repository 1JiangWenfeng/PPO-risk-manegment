"""Synthetic contract checks; never open market inputs."""
from datetime import date, timedelta
from pathlib import Path
import json
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation import trend_ml as m


def fixture_samples():
    rows=[]
    for i in range(90):
        d=date(2019,1,1)+timedelta(days=7*i)
        for g in ('a','b'):
            rows.append(dict(signal_date=d,execute_date=d+timedelta(days=1),label_exit=d+timedelta(days=8),group_id=g,ts_code=g,label=float(i%5)/100,label_status='valid',**{f:float(i%7)/7 for f in m.FEATURES}))
    for y in (2021,2022,2023):
        rows.append(dict(signal_date=date(y-1,12,31),execute_date=date(y,1,4),label_exit=None,group_id='a',ts_code='a',label=None,label_status='missing',**dict.fromkeys(m.FEATURES,0.)))
    return pl.DataFrame(rows)


def test_ranks_preserve_samples_and_singleton():
    original=fixture_samples().drop(m.FEATURES[-3:]).head(3)
    raw=original.select(pl.col('signal_date').alias('date'),'group_id').with_columns(order_raw=pl.Series([2.,2.,9.]),gap_raw=pl.Series([1.,3.,4.]),direction_raw=pl.Series([3.,1.,2.]))
    got=m.augment_samples(original,raw)
    assert got.select(original.columns).equals(original)
    assert got['order_rank'].to_list()==[0.,0.,0.]
    assert got['gap_rank'].to_list()==[-.5,.5,0.]
    assert got['direction_rank'].to_list()==[.5,-.5,0.]
    assert list(m.FEATURES[-3:])==['order_rank','gap_rank','direction_rank']
    for bad in (raw.head(2),pl.concat([raw,raw.head(1)]),raw.with_columns(pl.lit(float('nan')).alias('gap_raw'))):
        with pytest.raises(ValueError): m.augment_samples(original,bad)
    with pytest.raises(ValueError): m.augment_samples(pl.concat([original,original.head(1)]),raw)


def test_config_is_strict(tmp_path):
    root=Path(__file__).resolve().parents[3]
    cfg=m.load_config(root/'configs/etf-rotation-trend-ml.json')
    assert cfg['execution_slots']=={'T0':'M0','T1':'M1'}
    cfg['lightgbm']['n_estimators']=201
    p=tmp_path/'bad.json'; p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError): m.load_config(p)


def test_annual_maturity_execution_year_unlabeled_and_future(tmp_path):
    cfg=json.loads(m._FIXED_JSON)
    samples=fixture_samples()
    pred,fits=m.fit_annual(samples,cfg,tmp_path/'first')
    assert pred.height==3 and all(r['prediction_rows']==1 for r in fits)
    assert all(r['last_label_exit']<r['fit_as_of'] for r in fits)
    assert [r['first_prediction_signal'] for r in fits]==['2020-12-31','2021-12-31','2022-12-31']
    assert all(r['restored_predictions_equal'] for r in fits)
    changed=samples.with_columns(pl.when(pl.col('signal_date')>=date(2022,1,1)).then(123.).otherwise(pl.col('label')).alias('label'),pl.when(pl.col('signal_date')>=date(2022,1,1)).then(77.).otherwise(pl.col('order_rank')).alias('order_rank'))
    other,other_fits=m.fit_annual(changed,cfg,tmp_path/'second')
    assert pred.filter(pl.col('prediction_year')==2021).equals(other.filter(pl.col('prediction_year')==2021))
    assert fits[0]['checkpoint_sha256']==other_fits[0]['checkpoint_sha256']
    with pytest.raises(ValueError): m.fit_annual(samples.drop('gap_rank'),cfg,tmp_path/'missing')

def test_maturity_strict_equal_boundary_and_same_date_weights(tmp_path):
    cfg=json.loads(m._FIXED_JSON)
    samples=fixture_samples()
    # This row is known by signal date but its exit equals the fit instant.
    boundary=samples.head(1).with_columns(pl.lit(date(2020,12,31)).alias('label_exit'))
    samples=pl.concat([boundary,samples.slice(1)])
    _,fits=m.fit_annual(samples,cfg,tmp_path/'boundary')
    train=pl.read_parquet(tmp_path/'boundary/train-2021.parquet')
    assert train.height==179
    assert train['label_exit'].max()<date(2020,12,31)
    weights=pl.read_parquet(tmp_path/'boundary/weights-2021.parquet')['sample_weight']
    totals=train.with_columns(weights).group_by('signal_date').agg(pl.col('sample_weight').sum())['sample_weight']
    assert np.allclose(totals.to_numpy(),totals[0])


def test_original_contract_adapter_uses_bound_dictionary(monkeypatch):
    cfg=json.loads(m._FIXED_JSON)
    original=json.loads(m.trend_contract._FIXED_JSON)
    seen=[]
    def stop(bound, root):
        seen.append(bound)
        raise RuntimeError('stop before market read')
    monkeypatch.setattr(m.trend_contract,'load_inputs',stop)
    root=Path(__file__).resolve().parents[3]
    with pytest.raises(RuntimeError,match='stop before market read'):
        m.load_data(cfg,root)
    assert seen==[original]
    assert json.loads(m.trend_contract._FIXED_JSON)==original
