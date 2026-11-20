from datetime import date, timedelta
import json
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation import trend_ml as model
from cvar_portfolio.etf_rotation import trend_ml_audit as audit


def samples():
    rows=[]
    for i in range(90):
        d=date(2019,1,1)+timedelta(days=7*i)
        for g in ['a','b']:
            rows.append(dict(signal_date=d,execute_date=d+timedelta(days=1),label_exit=d+timedelta(days=8),group_id=g,ts_code=g,label=float(i%5)/100,label_status='valid',**{f:float(i%7)/7 for f in model.FEATURES}))
    for y in [2021,2022,2023]:
        rows.append(dict(signal_date=date(y-1,12,31),execute_date=date(y,1,4),label_exit=None,group_id='a',ts_code='a',label=None,label_status='missing',**dict.fromkeys(model.FEATURES,0.)))
    return pl.DataFrame(rows)


def test_independent_ranks_and_originals():
    table=samples().head(3).drop(model.FEATURES[-3:])
    raw=table.select(pl.col('signal_date').alias('date'),'group_id').with_columns(order_raw=pl.Series([2.,2.,9.]),gap_raw=pl.Series([1.,3.,4.]),direction_raw=pl.Series([3.,1.,2.]))
    raw=pl.concat([raw,raw.head(1).with_columns(pl.lit('noncandidate').alias('group_id'),pl.lit(1e9).alias('gap_raw'))])
    expected=model.augment_samples(table,raw)
    got=audit.rebuild_samples(table,raw.to_dicts())
    assert got.equals(expected)
    assert got.select(table.columns).equals(table)
    with pytest.raises(ValueError): audit.rebuild_samples(table,raw.head(2).to_dicts())


@pytest.mark.parametrize('tamper',['none','prediction','checkpoint','weights','train','features'])
def test_restore_audit_rejects_tampering_without_fitting(tmp_path,monkeypatch,tamper):
    from cvar_portfolio.etf.artifacts import read_json,atomic_json
    cfg=json.loads(model._FIXED_JSON); table=samples()
    model.fit_annual(table,cfg,tmp_path/'training')
    if tamper=='prediction':
        path=tmp_path/'training/forward-predictions.parquet'
        pl.read_parquet(path).with_columns(pl.lit(999.).alias('prediction')).write_parquet(path)
    elif tamper=='checkpoint': (tmp_path/'training/lightgbm-2021.joblib').unlink()
    elif tamper=='weights':
        path=tmp_path/'training/weights-2021.parquet'
        pl.read_parquet(path).with_columns(pl.lit(2.).alias('sample_weight')).write_parquet(path)
    elif tamper=='train':
        path=tmp_path/'training/train-2021.parquet'; pl.read_parquet(path).head(1).write_parquet(path)
    elif tamper=='features':
        path=tmp_path/'training/fits.json'; fits=read_json(path); fits[0]['features'].reverse(); atomic_json(path,fits)
    from lightgbm import LGBMRegressor
    monkeypatch.setattr(LGBMRegressor,'fit',lambda *a,**k:pytest.fail('audit refit'))
    if tamper=='none': assert audit.audit_training(tmp_path,cfg,table).height==3
    else:
        with pytest.raises((ValueError,FileNotFoundError)): audit.audit_training(tmp_path,cfg,table)


def test_report_business_names_and_fixed_pairs(tmp_path):
    # Reuse only the synthetic account fixture, never historical artifacts.
    from test_etf_trend_report import sample
    out,cfg,roots,paths=sample.__wrapped__(tmp_path)
    cfg.update(arms=['M0','M1'],execution_slots={'T0':'M0','T1':'M1'})
    (out/'training').mkdir()
    pl.DataFrame(dict(signal_date=[date(2021,1,1)]*2,prediction=[.1,.2],label=[.2,.1])).write_parquet(out/'training/forward-predictions.parquet')
    from cvar_portfolio.etf_rotation.trend_ml_report import report
    result=report(out,cfg,roots)
    assert [(r['new'],r['reference']) for r in result['comparisons']]==[('M0','B4'),('M1','M0'),('M1','B6')]
    assert result['execution_slots']==cfg['execution_slots']
    assert result['ic_descriptive']['mean_rank_ic']==pytest.approx(-1.)
    assert 'M0__cost_0.0005' in pl.read_parquet(out/'metrics.parquet')['account'].to_list()
    text=(out/'report.md').read_text(encoding='utf-8')
    assert 'LightGBM' in text and 'T0 -> M0' in text
    assert result['promotion_allowed'] is False
    for name in ['comparison','exposure','risk']:
        assert (out/(name+'.png')).is_file() and (out/(name+'.svg')).is_file()


def test_full_independent_score_target_and_account_audit(tmp_path,monkeypatch):
    from test_etf_trend_audit import bundle
    from cvar_portfolio.etf.artifacts import atomic_json
    out,cfg,data=bundle.__wrapped__(tmp_path,monkeypatch)
    cfg.update(arms=['M0','M1'],execution_slots={'T0':'M0','T1':'M1'})
    atomic_json(out/'config.json',cfg)
    original=pl.DataFrame([dict(signal_date=r['date'],execute_date=r['date']+timedelta(days=1),group_id=r['group_id'],ts_code=r['group_id'],label=.01,label_exit=r['date']+timedelta(days=5),label_status='valid',**dict.fromkeys(model.FEATURES[:9],.1)) for r in data['base_scores'].to_dicts()])
    raw=pl.read_parquet(out/'trend-features.parquet')
    enriched=model.augment_samples(original,raw)
    enriched.write_parquet(out/'samples-augmented.parquet')
    predictions=enriched.with_columns(pl.Series('prediction',[.2,.1,.2,.1]))
    from cvar_portfolio.etf_rotation.multifactor_run import score_table
    score_table(data['base_scores'],predictions.with_columns(pl.lit('lightgbm').alias('method')),'lightgbm').write_parquet(out/'scores-ml.parquet')
    monkeypatch.setattr(model,'load_data',lambda *a:dict(data,samples=original))
    monkeypatch.setattr(audit,'audit_training',lambda *a:predictions)
    result=audit.audit_ml_run(out,cfg,out)
    assert result['status']=='passed' and result['volatility_targets_rebuilt']==2
    assert result['accounts']['T1']['scenarios_rebuilt']==2
    path=out/'scores-ml.parquet'
    pl.read_parquet(path).with_columns(pl.lit(99.).alias('score')).write_parquet(path)
    with pytest.raises(ValueError,match='scores'): audit.audit_ml_run(out,cfg,out)


def test_faulty_production_training_selector_is_independently_rejected(tmp_path,monkeypatch):
    cfg=json.loads(model._FIXED_JSON); table=samples()
    correct=model.training_rows
    # A plausible production bug silently drops an otherwise mature row.
    monkeypatch.setattr(model,'training_rows',lambda *a:correct(*a).slice(1))
    model.fit_annual(table,cfg,tmp_path/'training')
    with pytest.raises(ValueError,match='train_ordered_keys'):
        audit.audit_training(tmp_path,cfg,table)


def test_report_reuses_frozen_validation_boundary_without_legacy_report(tmp_path,monkeypatch):
    from test_etf_trend_report import sample
    from cvar_portfolio.etf_rotation import trend_ml_report as current, trend_report as frozen
    import copy
    out,cfg,roots,_=sample.__wrapped__(tmp_path)
    cfg.update(arms=['M0','M1'],execution_slots={'T0':'M0','T1':'M1'})
    (out/'training').mkdir()
    pl.DataFrame(dict(signal_date=[date(2021,1,1)]*2,prediction=[.1,.2],label=[.2,.1])).write_parquet(out/'training/forward-predictions.parquet')
    assert current._load is frozen._load
    assert current._clean is frozen._clean and current.classify_delta is frozen.classify_delta
    snapshot=copy.deepcopy(frozen.PAIRS)
    original=current._load; calls=[]
    def record(root,arm,*args):
        calls.append(arm)
        return original(root,arm,*args)
    monkeypatch.setattr(current,'_load',record)
    monkeypatch.setattr(frozen,'report',lambda *a:pytest.fail('legacy rule report called'))
    result=current.report(out,cfg,roots)
    assert calls==['T0','T1','B4','B6'] and frozen.PAIRS==snapshot
    assert [r['new'] for r in result['comparisons']]==['M0','M1','M1']
    # Changed source is still rejected by the shared frozen validator.
    (roots['b4']/'B4__cost_0.0005/account.json').write_text('{}')
    with pytest.raises(ValueError,match='reference_output_changed'): current.report(out,cfg,roots)
