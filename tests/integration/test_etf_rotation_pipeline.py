from pathlib import Path
import pytest
from cvar_portfolio.etf_rotation.pipeline import run_stage

CONFIG = Path('configs/etf-industry-rotation.json')

def test_evaluation_without_freeze_is_blocked_before_read(tmp_path, monkeypatch):
    from cvar_portfolio.etf_rotation import data
    monkeypatch.setattr(data, 'read_quotes', lambda *a: pytest.fail('price read'))
    with pytest.raises(ValueError, match='freeze'):
        run_stage('admit', CONFIG, {}, tmp_path/'run', 'evaluation')

def test_synthetic_backtest_and_audit(tmp_path):
    result=run_stage('backtest', CONFIG, {}, tmp_path/'run', 'synthetic')
    assert result['status']=='completed'
    audited=run_stage('audit', CONFIG, {}, tmp_path/'run', 'synthetic')
    assert audited['status']=='completed'
import json
from decimal import Decimal
import polars as pl
from cvar_portfolio.etf_rotation import pipeline as p
from cvar_portfolio.etf_rotation.protocol import load_protocol
from cvar_portfolio.etf.artifacts import atomic_json, sha256


def test_resume_tamper_and_mode_boundary(tmp_path):
    root=tmp_path/'run'
    first=p.run_stage('signals',CONFIG,{},root,'synthetic')
    again=p.run_stage('signals',CONFIG,{},root,'synthetic')
    assert again['resumed'] and again['manifest_path']==first['manifest_path']
    output=next(iter(first['outputs']))
    (root/output).write_bytes(b'tampered')
    with pytest.raises(ValueError,match='changed'):
        p.run_stage('signals',CONFIG,{},root,'synthetic')
    with pytest.raises(ValueError,match='synthetic'):
        p.freeze_run(root,CONFIG,root/'freeze.json')
    with pytest.raises(ValueError,match='escapes'):
        p.run_stage('admit',CONFIG,{},tmp_path/'real','development')


def test_failure_attempt_retained_then_recomputed(tmp_path,monkeypatch):
    root=tmp_path/'run'; original=p.simulate_rotation
    def failed(*args,**kwargs):
        result=original(*args,**kwargs)
        result['failure']={'reason':'injected interruption'}
        return result
    monkeypatch.setattr(p,'simulate_rotation',failed)
    with pytest.raises(ValueError,match='incomplete'):
        p.run_stage('backtest',CONFIG,{},root,'synthetic')
    failed_manifest=root/'backtest/attempt-0001/manifest.json'
    assert json.loads(failed_manifest.read_text())['status']=='failed'
    monkeypatch.setattr(p,'simulate_rotation',original)
    rerun=p.run_stage('backtest',CONFIG,{},root,'synthetic')
    assert 'attempt-0002' in rerun['manifest_path']
    assert failed_manifest.is_file()
    clean=p.run_stage('backtest',CONFIG,{},tmp_path/'clean','synthetic')
    for name in json.loads((Path(clean['manifest_path']).parent/'accounts.json').read_text()):
        assert (Path(clean['manifest_path']).parent/name/'account.json').read_bytes()==(Path(rerun['manifest_path']).parent/name/'account.json').read_bytes()


def test_six_accounts_independent_costs_and_exposure(tmp_path):
    result=p.run_stage('backtest',CONFIG,{},tmp_path/'run','synthetic')
    root=Path(result['manifest_path']).parent
    names=json.loads((root/'accounts.json').read_text()); assert len(names)==6
    ids=[]
    for name in names:
        a=json.loads((root/name/'account.json').read_text())
        frozen=json.loads((root/name/'audit-inputs.json').read_text())
        assert len(a['ledger'])==len(frozen['days'])==105
        assert a['ledger'][0]['cash']=='1000000'
        assert all(Decimal(r['actual_unclassified'])==0 for r in a['ledger'])
        if name.startswith('all_industries'):
            assert any(Decimal(r['actual_equity'])>0 for r in a['ledger'])
            assert all(r['group_id'] is not None for r in a['positions'])
        ids.extend(r['order_id'] for r in a['orders'])
    assert len(ids)==len(set(ids))
    lo=pl.read_parquet(root/'rotation__cost_0.0005/metrics.parquet')['fees'][0]
    hi=pl.read_parquet(root/'rotation__cost_0.001/metrics.parquet')['fees'][0]
    assert hi>lo>0


def test_empty_real_evidence_blocks_without_raw_read(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'implementation_hashes',lambda:{'test':'hash'})
    monkeypatch.setattr(p,'ROOT',tmp_path)
    (tmp_path/'configs').mkdir()
    atomic_json(tmp_path/'configs/etf-industry-rotation.evidence.json',dict(records=[],calendar=[],gaps=['uncertified']))
    monkeypatch.setattr(p.data,'read_quotes',lambda *a:pytest.fail('raw read'))
    root=tmp_path/'artifacts/etf-industry-rotation/blocked'
    r=p.run_stage('backtest',CONFIG.resolve(),{},root,'development')
    assert r['status']=='blocked_evidence'
    assert not list(root.rglob('account.json'))


def test_freeze_rejects_every_bound_change_before_reader(tmp_path,monkeypatch):
    config=load_protocol(CONFIG)
    ev=tmp_path/'evidence.json'; atomic_json(ev,{'records':[]})
    source=tmp_path/'source';source.mkdir();(source/'x').write_text('bytes')
    config=dict(config,source_root=str(source))
    # Verification API checks frozen protocol first; use canonical valid config
    # while containing a source file beneath its configured root via test mapping.
    config=load_protocol(CONFIG)
    artifact=tmp_path/'artifact';artifact.mkdir();(artifact/'proof').write_text('audit'); atomic_json(artifact/'treasury.json',{'code':'T'})
    inputs={'evidence':ev}
    monkeypatch.setattr(p,'implementation_hashes',lambda:{'test':'hash'})
    monkeypatch.setattr(p,'ROOT',tmp_path)
    metadata=tmp_path/config['source_manifest']; metadata.parent.mkdir(parents=True)
    metadata.write_text('path,sha256\nx,'+sha256(source/'x')+'\n')
    f=dict(status='frozen',mode='development',development_completed=True,versions=p.dependency_versions(),method_selected_on_evaluation=False,protocol_sha256=p.protocol_hash(config),
        implementation=p.implementation_hashes(),inputs=p._binding_inputs(config,inputs,'development'),
        source_files={'x':sha256(source/'x')},files={'proof':sha256(artifact/'proof'),'treasury.json':sha256(artifact/'treasury.json')},artifact_root=str(artifact),treasury={'code':'T'},evidence_sha256=sha256(ev),final_is_blind=False,promotion_allowed=False)
    original_contained=p.contained
    monkeypatch.setattr(p,'contained',lambda root,name:original_contained(source if Path(root)==Path(config['source_root']) else root,name))
    p.verify_freeze(f,config,inputs)
    frozen_path=artifact/'freeze.json'; atomic_json(frozen_path,f)
    p.data.validate_read_freeze(config,ev,{'manifest_path':str(frozen_path),'sha256':sha256(frozen_path)})
    monkeypatch.setattr(p.data,'read_quotes',lambda *a:pytest.fail('raw read'))
    changed=dict(f,treasury={'code':'changed'})
    atomic_json(frozen_path,changed)
    with pytest.raises(ValueError,match='treasury'):
        p.run_stage('admit',CONFIG,dict(inputs,freeze=frozen_path),tmp_path/'evaluation','evaluation')
    for key,value in [('implementation',{}),('protocol_sha256','bad'),('mode','synthetic'),('treasury',{})]:
        altered=dict(f,**{key:value})
        with pytest.raises(ValueError): p.verify_freeze(altered,config,inputs)
    ev.write_text('changed')
    with pytest.raises(ValueError,match='input'):p.verify_freeze(f,config,inputs)
    atomic_json(ev,{'records':[]}); (source/'x').write_text('changed')
    with pytest.raises(ValueError,match='source'):p.verify_freeze(f,config,inputs)
    (source/'x').write_text('bytes'); (artifact/'proof').write_text('changed')
    with pytest.raises(ValueError,match='artifact'):p.verify_freeze(f,config,inputs)
    escaped=dict(f,files={'../elsewhere':'bad'})
    with pytest.raises(ValueError,match='escapes'):p.verify_freeze(escaped,config,inputs)

def test_real_rejects_synthetic_metadata_before_raw_read(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    monkeypatch.setattr(p,'implementation_hashes',lambda:{'test':'hash'})
    ev=tmp_path/'evidence.json';atomic_json(ev,{'synthetic':True,'records':[],'calendar':[]})
    monkeypatch.setattr(p.data,'read_quotes',lambda *a:pytest.fail('raw read'))
    root=tmp_path/'artifacts/etf-industry-rotation/synthetic-misuse'
    with pytest.raises(ValueError,match='synthetic'):
        p.run_stage('admit',CONFIG.resolve(),{'evidence':ev},root,'development')
    manifest=json.loads((root/'admit/attempt-0001/manifest.json').read_text())
    assert manifest['status']=='failed'


def test_running_attempt_is_preserved_and_not_resumed(tmp_path):
    root=tmp_path/'run'
    first=p.run_stage('signals',CONFIG,{},root,'synthetic')
    mp=Path(first['manifest_path']);manifest=json.loads(mp.read_text())
    manifest['status']='running';atomic_json(mp,manifest)
    second=p.run_stage('signals',CONFIG,{},root,'synthetic')
    assert not second['resumed'] and 'attempt-0002' in second['manifest_path']
    assert json.loads(mp.read_text())['status']=='running'


def test_termination_metadata_on_missing_quote_day_is_not_hidden():
    from cvar_portfolio.etf_rotation.synthetic import synthetic_inputs
    from copy import deepcopy
    from datetime import timedelta
    config=load_protocol(CONFIG);fixture=synthetic_inputs(config)
    panel=fixture['panel'];last=panel['trade_date'].max();record=next(r for r in fixture['evidence'] if r['ts_code']=='SYN0' and r['kind']=='termination')
    records=deepcopy(fixture['evidence'])
    next(r for r in records if r['ts_code']=='SYN0' and r['kind']=='termination')['effective_to']=str(last-timedelta(days=1))
    records.append(dict(record,effective_from=str(last),published_at=f'{last}T10:00:00+08:00',payload={'terminated':True}))
    missing=panel.filter(~((pl.col('ts_code')=='SYN0') & (pl.col('trade_date')==last)))
    row=p._market(missing,records,[last])[last]['SYN0']
    assert row['terminated_unsettled'] and not row['observed'] and not row['tradable']
    assert row['asset_type']=='equity' and row['group_id']=='g0'

def test_unpublished_calendar_blocks_with_diagnostics_before_raw_read(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'ROOT',tmp_path)
    monkeypatch.setattr(p,'implementation_hashes',lambda:{'test':'hash'})
    ev=tmp_path/'calendar-gap.json'
    atomic_json(ev,dict(records=[{'kind':'identity','status':'verified'}],calendar=[dict(
        trade_date='2021-01-04',known_at='2021-01-05T12:00:00+08:00',source_sha256='calendar-proof',
        revision_id='late-publication',coverage_start='2021-01-04',coverage_end='2021-01-10')]))
    reads=[]
    def reader(*args):
        reads.append(args)
        pytest.fail('raw prices must remain unread for a calendar evidence gap')
    monkeypatch.setattr(p.data,'read_quotes',reader)
    root=tmp_path/'artifacts/etf-industry-rotation/calendar-gap'
    result=p.run_stage('backtest',CONFIG.resolve(),{'evidence':ev},root,'development')
    assert result['status']=='blocked_evidence'
    assert result['diagnostics']=={'status':'blocked_evidence','reason':'calendar_unavailable'}
    retained=json.loads(Path(result['manifest_path']).read_text())
    assert retained['status']=='blocked_evidence' and retained['diagnostics']==result['diagnostics']
    assert reads==[] and not list(root.rglob('account.json'))
    assert not (root/'backtest').exists()


@pytest.mark.parametrize('change', ['total_return','fees','annualized_turnover',
    'mean_equity_exposure','mean_abs_cash_deviation','mean_industry_count',
    'mean_stale_exposure','proxy_switches','execution_rejections',
    'missing_year','duplicate_year','extra_year','days','status','start_date'])
def test_production_metric_corruption_rebound_hashes_rejected(tmp_path,monkeypatch,change):
    # Corrupt before serialization: normal pipeline writes and hashes the wrong
    # table, so a content audit (not manifest mismatch) must reject it.
    original=p.evaluate_account
    def corrupt(*args,**kwargs):
        table=original(*args,**kwargs)
        if change=='missing_year': return table.filter(pl.col('period')=='all')
        if change=='duplicate_year': return pl.concat([table,table.tail(1)])
        if change=='extra_year': return pl.concat([table,table.tail(1).with_columns(pl.lit('1999').alias('period'))])
        if change=='status': return table.with_columns(pl.lit('incomplete_account').alias(change))
        if change=='start_date': return table.with_columns(pl.col(change)+pl.duration(days=1))
        return table.with_columns((pl.col(change)+1).alias(change))
    monkeypatch.setattr(p,'evaluate_account',corrupt)
    root=tmp_path/'run'
    back=p.run_stage('backtest',CONFIG,{},root,'synthetic')
    from cvar_portfolio.etf.artifacts import validate_manifest
    validate_manifest(root,back)  # hashes are legitimately bound to corrupt output
    with pytest.raises(ValueError,match='metrics period|persisted metric'):
        p.run_stage('audit',CONFIG,{},root,'synthetic')
    assert json.loads((root/'audit/attempt-0001/manifest.json').read_text())['status']=='failed'
    assert not list(root.rglob('audits.json'))


def test_pipeline_rejects_low_level_only_audit(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'audit_run',lambda *a:dict(status='passed',audit_scope='ledger_only',metrics_audit='not_performed'))
    with pytest.raises(ValueError,match='full persisted metrics audit required'):
        p.run_stage('audit',CONFIG,{},tmp_path/'run','synthetic')
