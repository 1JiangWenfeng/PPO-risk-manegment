"""Generated regression fixtures only; real/approved fields test admission code.

These records are not business certification, user approval or real observations.
No real fitting/backtesting is performed. Boundary sentinels exercise admission.
"""
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl
import pytest

from cvar_portfolio.etf import pipeline
from cvar_portfolio.etf.account_runner import run_accounts, load_checkpoint
from cvar_portfolio.etf.artifacts import atomic_json, fingerprint, read_json, sha256
from cvar_portfolio.etf.config import (DECISION_GROUPS, _validate, load_protocol,
                                      protocol_fingerprint, research_semantics)
from cvar_portfolio.etf.contracts import InvalidData
from cvar_portfolio.etf.data import build_analysis_prices
from cvar_portfolio.etf.evidence import TRAINING_REQUIREMENTS
from cvar_portfolio.etf.walkforward import _digest, _registry_hash, require_registry_semantics


def protocol(mode='real_train'):
    cfg=load_protocol('configs/etf-ranking.yaml','synthetic')
    cfg.update(mode=mode,input_kind='real',real_training_enabled=mode=='real_train',
               final_evaluation_enabled=mode in ('final_score','real_backtest'),
               real_backtest_enabled=mode=='real_backtest')
    return approve(cfg)


def approve(cfg):
    digest=protocol_fingerprint(cfg)
    for group in DECISION_GROUPS:
        cfg['decisions'][group]=dict(status='approved',source='GENERATED REGRESSION FIXTURE ONLY',
            decided_at='2026-11-18T12:00:00+08:00',config_fingerprint=digest)
    cfg['pending_decisions']=[]
    _validate(cfg)
    return cfg


@pytest.mark.parametrize('missing',[False,True])
@pytest.mark.parametrize('delay',['none','adjustment','proof'])
def test_fallback_analysis_to_accounts_has_separate_raw_clock(tmp_path,missing,delay):
    day=date(2021,1,4); tz=timezone(timedelta(hours=8))
    raw=datetime(2021,1,4,15,tzinfo=tz); late=raw+timedelta(hours=1)
    old=datetime(2020,1,1,tzinfo=tz)
    row=dict(trade_date=day,ts_code='510300.SH',close=5.,adj_factor=2.,
             signal_as_of=raw+timedelta(hours=3))
    if not missing: row['quote_available_at']=None
    entries=[dict(ts_code=row['ts_code'],requirement=r,effective_from=date(2020,1,1),
        effective_to=date(2022,1,1),known_at=late if delay=='adjustment' and r=='adjustment' else old,
        status='verified',source_ref='GENERATED REGRESSION FIXTURE',
        algorithm='price_times_factor' if r=='adjustment' else None,value=None) for r in TRAINING_REQUIREMENTS]
    entries.append(dict(entries[0],requirement='signal_availability',
        known_at=late if delay=='proof' else old,value=raw.isoformat(),algorithm=None))
    panel=build_analysis_prices(pl.DataFrame([row]),pl.DataFrame(entries))
    assert panel['quote_available_at'][0]==(late if delay=='proof' else raw)
    assert panel['quote_available_at'][0].tzinfo is not None
    assert panel['price_available_at'][0]==(raw if delay=='none' else late)
    rules=[dict(date=str(day),ts_code=row['ts_code'],phase=phase,buy_lot='1',
        known_at=old.isoformat(),**{key:stamp.isoformat()}) for phase,key,stamp in
        [('execution','execution_as_of',raw),('signal','signal_as_of',row['signal_as_of'])]]
    args=(panel,[dict(period='development',signal_date=str(day),strategy='all_pool',
        selected=[],valid=False,rebalance=False)],
        [dict(account_id='all_pool_5bp',strategy='all_pool',cost=.0005)],
        {'development':[str(day)]},rules,[],tmp_path,'synthetic:fallback')
    if delay=='proof':
        with pytest.raises(InvalidData,match='incomplete account'): run_accounts(*args)
        failure=load_checkpoint(tmp_path/'checkpoint.json')['failures'][0]
        assert 'EvidenceMissing' in failure['error'] and 'raw quote unavailable' in failure['error']
    else:
        state=run_accounts(*args)
        assert state['failures']==[] and state['accounts'][0]['nav']=='1000000'


UNSUPPORTED=[
    ('metrics','cvar_level',.90),('metrics','annualization',365),('metrics','risk_free',.01),
    ('metrics','std_ddof',0),('metrics','cvar_clip_negative',True),
    ('metrics','cvar_fractional_tail',False),('metrics','cross_cost_requires_both',False),
    ('execution_rules','fixed_requested_units',False),('execution_rules','sell_before_buy',False),
    ('execution_rules','insufficient_cash','partial_fill'),('execution_rules','buy_order','score'),
    ('execution_rules','missing_valuation','carry_forward'),('execution_rules','reset_at_evaluation_boundary',False),
    ('feature_edges','std_ddof',0),('feature_edges','quantile_method','nearest'),
    ('feature_edges','scale_fallback',['one']),('feature_edges','drawdown_complete',False),
    ('pool_rules','q5_rounding','floor'),('pool_rules','tie_break','score'),
    ('pool_rules','common_pool','all'),('portfolio','candidate_weighting','rank'),
    ('portfolio','fixed_cash_fraction','0.05'),('features','winsor_quantiles',[.1,.9]),
    ('split_edges','timezone','UTC'),('split_edges','assumed_available_time','17:00:00'),
    ('output_contract','labels_separate',False),('resource_limits','serial_models',False),
    ('statistics_rules','cash_absolute_tolerance',1.),
]


@pytest.mark.parametrize('section,key,value',UNSUPPORTED)
def test_unsupported_protocol_values_reject_before_execution(tmp_path,monkeypatch,section,key,value):
    cfg=load_protocol('configs/etf-ranking.yaml','synthetic')
    target=cfg.get(section,cfg['proposed'].get(section,{}).get('values'))
    target[key]=value
    with pytest.raises(InvalidData,match='unsupported'): _validate(cfg)
    monkeypatch.setattr(pipeline,'_data',lambda *a:pytest.fail('invalid protocol executed'))
    with pytest.raises(InvalidData,match='unsupported'):
        pipeline.run_stage('data',cfg,{},tmp_path,'synthetic')
    assert not list(tmp_path.iterdir())


def test_consumed_thresholds_and_smoke_scale_remain_supported():
    cfg=load_protocol('configs/etf-ranking.yaml','synthetic')
    cfg['proposed']['feature_edges']['values']['minimum_observations'].update({'5':5,'20':20,'60':60})
    cfg['proposed']['pool_rules']['values']['minimum_pool']=12
    cfg['models'].update(max_rounds=3,earlystop_rounds=2,min_data_in_leaf=2)
    cfg['proposed']['split_edges']['values'].update(minimum_fit_days=2,minimum_fit_rows=20,
        minimum_earlystop_days=2,minimum_earlystop_rows=20)
    cfg['proposed']['resource_limits']['values']['fit_seconds']=10
    _validate(cfg)


@pytest.mark.parametrize('key,value',[(k,v) for s,k,v in UNSUPPORTED if s=='metrics'])
def test_direct_statistics_rejects_changed_metric_before_return_reads(key,value):
    from cvar_portfolio.etf.statistics import paired_intervals
    with pytest.raises(InvalidData,match='metrics'):
        paired_intervals(pl.DataFrame(),[],{'metrics':{key:value}})


@pytest.mark.parametrize('key,value',[(k,v) for s,k,v in UNSUPPORTED if s=='feature_edges'])
def test_direct_features_rejects_unimplemented_policy_before_quote_reads(key,value):
    from cvar_portfolio.etf.features import compute_features
    with pytest.raises(InvalidData,match='feature_edges'):
        compute_features(pl.DataFrame(),pl.DataFrame(),[],{key:value})


def manifest(root,stage,cfg,dependencies=()):
    output=root/stage/'fixture.json'
    atomic_json(output,{'note':'GENERATED REGRESSION FIXTURE ONLY'})
    business=dict(stage=stage,config=deepcopy(cfg))
    value=dict(stage=stage,mode=cfg['mode'],status='completed',business=business,
        identity=fingerprint(business),outputs={output.relative_to(root).as_posix():sha256(output)},
        dependencies={name+'.manifest.json':sha256(root/(name+'.manifest.json')) for name in dependencies})
    atomic_json(root/(stage+'.manifest.json'),value)
    return value


def registry(root,cfg):
    root.mkdir(parents=True,exist_ok=True)
    evidence=dict(input_kind='real',schema_version=1,stage='data_evidence',status='verified',
        source_hashes={'GENERATED REGRESSION FIXTURE':'a'*64},
        manifest_path='DO-NOT-READ-training-labels/receipt.json',
        **{key:'b'*64 for key in ('feature_hash','label_hash','calendar_hash','entries_hash',
            'requirements_hash','manifest_sha256','required_coverage_hash')})
    semantics=research_semantics(cfg,'train')
    identity=dict(evidence_hash=pipeline._evidence_hash(evidence),research_semantics_hash=_digest(semantics),
        **{key:evidence[key] for key in ('feature_hash','label_hash','calendar_hash')})
    files={}
    for name in ['processor.json']+[name for arm in ('huber','mse','lambdarank')
                                     for name in (arm+'.txt',arm+'.txt.metadata.json')]:
        (root/name).write_text('GENERATED BOUNDARY FIXTURE, NOT A FITTED MODEL',encoding='utf-8')
        files[name]=sha256(root/name)
    files.update({'fit.ipc':'d'*64,'earlystop.ipc':'e'*64}) # Deliberately absent: inference must not read.
    value=dict(version_year=2023,kind='final_frozen',identity=identity,research_semantics=semantics,
        evidence=evidence,source_hashes=evidence['source_hashes'],files=files)
    value['registry_hash']=_registry_hash(value)
    path=root/'registry.json'; atomic_json(path,value)
    return path


def test_incompatible_feature_dependency_rejected_before_fitting(tmp_path,monkeypatch):
    a=protocol(); b=deepcopy(a)
    b['proposed']['feature_edges']['values']['minimum_observations']['20']=20
    approve(b)
    manifest(tmp_path,'data',a); manifest(tmp_path,'features',a,('data',))
    monkeypatch.setattr(pipeline,'_root',lambda _:tmp_path)
    monkeypatch.setattr(pipeline,'_fit_versions',lambda *a:pytest.fail('fitting boundary reached'))
    with pytest.raises(InvalidData,match='features: incompatible research semantics'):
        pipeline.run_stage('train',b,{},tmp_path,'real_train')
    assert not (tmp_path/'train.manifest.json').exists()


def test_nested_dependency_checked_even_when_direct_stage_matches(tmp_path,monkeypatch):
    a=protocol(); b=deepcopy(a)
    b['proposed']['feature_edges']['values']['minimum_observations']['20']=20
    approve(b)
    manifest(tmp_path,'data',a); manifest(tmp_path,'features',a,('data',))
    manifest(tmp_path,'candidates',b,('features',))
    with pytest.raises(InvalidData,match='features: incompatible research semantics'):
        pipeline._require_dependency_semantics(tmp_path,read_json(tmp_path/'candidates.manifest.json'),b)


@pytest.mark.parametrize('change',['window','pool','model'])
def test_frozen_semantics_reject_before_inference_files(tmp_path,monkeypatch,change):
    a=protocol(); path=registry(tmp_path/'frozen',a); b=protocol('final_score')
    if change=='window': b['proposed']['feature_edges']['values']['minimum_observations']['20']=20
    if change=='pool': b['proposed']['pool_rules']['values']['minimum_pool']=11
    if change=='model': b['models']['num_leaves']=16
    approve(b)
    original=Path.open
    def only_registry(self,*args,**kwargs):
        assert self.name=='registry.json','semantic mismatch reached an inference/label file'
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',only_registry)
    with pytest.raises(InvalidData,match='incompatible research semantics'):
        pipeline._external_files({'frozen_registry':path},'final_score',b)


def test_registry_semantics_binding_cannot_be_edited_or_omitted(tmp_path):
    a=protocol(); value=read_json(registry(tmp_path/'frozen',a))
    require_registry_semantics(value,a)
    value['research_semantics']['sections']['models']['num_leaves']=16
    with pytest.raises(InvalidData,match='binding'): require_registry_semantics(value,a)
    del value['research_semantics']
    with pytest.raises(InvalidData,match='binding'): require_registry_semantics(value,a)


def test_real_mode_transitions_and_cache_recheck_use_metadata_only(tmp_path,monkeypatch):
    a=protocol(); frozen=registry(tmp_path/'frozen',a)
    final=protocol('final_score')
    final.update(output_root='artifacts/etf-ranking/generated-final',source_root='relocated-source',
                 evidence_path='relocated-evidence')
    final['proposed']['resource_limits']['values']['fit_seconds']=100
    final['proposed']['model_details']['values']['threads']=1
    approve(final)
    assert protocol_fingerprint(a)!=protocol_fingerprint(final)
    assert research_semantics(a,'train')==research_semantics(final,'train')
    manifest(tmp_path,'data',final); manifest(tmp_path,'features',final,('data',))
    atomic_json(tmp_path/'data/provenance.json',{'kind':'real','note':'GENERATED TEST ONLY'})
    monkeypatch.setattr(pipeline,'_root',lambda _:tmp_path)
    monkeypatch.setattr(pipeline,'_fit_versions',lambda *a:pytest.fail('final fitted'))
    calls=[]
    def inference_boundary(root,config,inputs,work,mode,identity):
        calls.append(mode); atomic_json(work/'scores-fixture.json',{'note':'generated boundary only'})
    monkeypatch.setattr(pipeline,'_candidates',inference_boundary)
    original=Path.open
    def no_labels(self,*args,**kwargs):
        assert self.name not in ('fit.ipc','earlystop.ipc','labels.parquet','receipt.json')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',no_labels)
    paths={'frozen_registry':frozen}
    first=pipeline.run_stage('candidates',final,paths,tmp_path,'final_score')
    assert pipeline.run_stage('candidates',final,paths,tmp_path,'final_score')==first
    assert calls==['final_score']
    evaluation=protocol('real_backtest')
    evaluation['output_root']='artifacts/etf-ranking/generated-backtest'; approve(evaluation)
    def account_boundary(root,config,inputs,work,mode,identity):
        calls.append(mode); atomic_json(work/'accounts-fixture.json',{'note':'generated boundary only'})
    monkeypatch.setattr(pipeline,'_backtest',account_boundary)
    assert pipeline.run_stage('backtest',evaluation,{},tmp_path,'real_backtest')['status']=='completed'
    assert calls==['final_score','real_backtest']
    # Replace external registry by internally bound A' while current final B and
    # its completed cache stay unchanged. Admission must run before cache return.
    changed=deepcopy(a); changed['proposed']['feature_edges']['values']['minimum_observations']['20']=20
    registry(tmp_path/'frozen',changed)
    with pytest.raises(InvalidData,match='frozen registry: incompatible research semantics'):
        pipeline.run_stage('candidates',final,paths,tmp_path,'final_score')
    assert calls==['final_score','real_backtest']
    # Even a recursively hash-consistent scoring dependency must prove its
    # external registry matches the current definitions before account cache reuse.
    digest=sha256(frozen); name=str(frozen.resolve())
    rebound=deepcopy(first)
    rebound['model_registries'][name]=digest
    rebound['external_files'][name]=digest
    rebound['input_hashes']['frozen_registry']=digest
    atomic_json(tmp_path/'candidates.manifest.json',rebound)
    with pytest.raises(InvalidData,match='frozen registry: incompatible research semantics'):
        pipeline.run_stage('backtest',evaluation,{},tmp_path,'real_backtest')
    assert calls==['final_score','real_backtest']
