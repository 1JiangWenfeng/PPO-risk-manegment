from collections import defaultdict
from decimal import Decimal as D
from datetime import date, datetime, timedelta, timezone
from copy import deepcopy
from pathlib import Path
import shutil
import time
from uuid import uuid4

import polars as pl
import pytest

from cvar_portfolio.etf import pipeline, account_runner
from cvar_portfolio.etf.artifacts import read_json, sha256, validate_manifest, atomic_json, fingerprint
from cvar_portfolio.etf.config import load_protocol, REPOSITORY_ROOT
from cvar_portfolio.etf.contracts import InvalidData


def new_root():
    return REPOSITORY_ROOT/'artifacts/etf-ranking'/('t13-test-'+uuid4().hex)


@pytest.fixture(scope='module')
def smoke():
    root=new_root(); cfg=load_protocol('configs/etf-ranking.yaml','synthetic')
    protected=[Path('configs/main.yaml'),Path('artifacts/runs/lock.json')]
    hashes={p:sha256(p) for p in protected}
    manifest=pipeline.run_stage('backtest',cfg,{},root,'synthetic')
    validate_manifest(root,manifest)
    assert {p:sha256(p) for p in protected}==hashes
    return root,cfg,manifest


def copy_prerequisites(root, names=('data','features','train')):
    target=new_root(); target.mkdir(parents=True)
    for stage in names:
        shutil.copytree(root/stage,target/stage)
        shutil.copy2(root/f'{stage}.manifest.json',target/f'{stage}.manifest.json')
    if 'train' in names: shutil.copy2(root/'resource-budget.json',target/'resource-budget.json')
    return target


def test_native_models_candidates_and_independent_account_reconstruction(smoke):
    root,cfg,_=smoke
    registry=read_json(root/'train/version-2020/registry.json')
    assert set(registry['models'])=={'huber','mse','lambdarank'}
    assert all(v['best_iteration']>=1 for v in registry['models'].values())
    tasks=read_json(root/'train/fit-tasks.json')['tasks']
    assert len(tasks)==12 and sum(r['kind']=='development' for r in tasks)==9
    candidates=read_json(root/'candidates/candidates.json')['rows']
    assert len(candidates)==20*8
    assert any(r['state_updated'] and not r['rebalance'] for r in candidates if r['strategy']=='huber_buffered')
    rows=pl.read_parquet(root/'backtest/accounts.parquet').to_dicts()
    assert len(rows)==320 and len({r['account_id'] for r in rows})==16
    events=read_json(root/'backtest/daily-events.json')
    assert not events['failures']
    assert any(r['status']=='filled' for r in events['fills'])
    assert sum(D(r['fee']) for r in events['fills'])>0
    raw={(r['trade_date'].isoformat(),r['ts_code']):D(str(r['close']))
         for r in pl.read_parquet(root/'data/panel.parquet').to_dicts()}
    filled=defaultdict(list)
    for fill in events['fills']: filled[(fill['account_id'],fill['date'])].append(fill)
    for account_id in sorted({r['account_id'] for r in rows}):
        account_rows=sorted((r for r in rows if r['account_id']==account_id),key=lambda r:r['date'])
        cash=D('1000000'); holdings=defaultdict(lambda:D('0')); previous=D('1000000')
        for row in account_rows:
            for fill in filled[(account_id,row['date'])]:
                if fill['status']!='filled': continue
                quantity=D(fill['quantity']); price=raw[(row['date'],fill['ts_code'])]
                signed=quantity if fill['side']=='buy' else -quantity
                cash-=signed*price+quantity*price*D(str(row['cost']))
                holdings[fill['ts_code']]+=signed
            independent=cash+sum((q*raw[(row['date'],code)] for code,q in holdings.items()),D('0'))
            assert abs(D(row['cash'])-cash)<D('1e-18')
            assert abs(D(row['nav'])-independent)<D('1e-18')
            assert row['net_return']==pytest.approx(float(independent/previous-1),abs=1e-14)
            previous=independent
        assert len({row['nav'] for row in account_rows})>1


def test_interrupted_candidates_and_accounts_equal_uninterrupted(smoke,monkeypatch):
    root,cfg,_=smoke; target=copy_prerequisites(root)
    def stop_candidates(index):
        if index==5: raise RuntimeError('intentional candidate interruption')
    monkeypatch.setattr(pipeline,'_candidate_hook',stop_candidates)
    with pytest.raises(RuntimeError): pipeline.run_stage('candidates',cfg,{},target,'synthetic')
    assert len(account_runner.load_checkpoint(target/'.work-candidates/checkpoint.json')['done'])==5
    monkeypatch.setattr(pipeline,'_candidate_hook',lambda *_:None)
    def stop_account(stage,index):
        if index==7: raise RuntimeError('intentional account interruption')
    monkeypatch.setattr(account_runner,'_checkpoint_hook',stop_account)
    def nofit(*a,**k): raise AssertionError('resume repeated fit')
    monkeypatch.setattr(pipeline,'fit_annual',nofit)
    with pytest.raises(RuntimeError): pipeline.run_stage('backtest',cfg,{},target,'synthetic')
    monkeypatch.setattr(account_runner,'_checkpoint_hook',lambda *_:None)
    pipeline.run_stage('backtest',cfg,{},target,'synthetic')
    for relative in ('candidates/candidates.json','candidates/checkpoint.json','candidates/scores.parquet',
                     'backtest/checkpoint.json','backtest/accounts.parquet','backtest/daily-events.json','backtest/metrics.json'):
        assert sha256(root/relative)==sha256(target/relative),relative


def test_completed_cache_does_not_repeat_fit_and_rejects_tampering(smoke,monkeypatch):
    root,cfg,_=smoke; target=copy_prerequisites(root,('data','features','train','candidates','backtest'))
    monkeypatch.setattr(pipeline,'fit_annual',lambda *a,**k:pytest.fail('unexpected fit'))
    pipeline.run_stage('backtest',cfg,{},target,'synthetic')
    with (target/'train/version-2020/huber.txt').open('ab') as stream: stream.write(b'tampered')
    with pytest.raises(InvalidData,match='changed'): pipeline.run_stage('backtest',cfg,{},target,'synthetic')


def test_failed_fit_attempts_charge_cumulative_budget(smoke,monkeypatch):
    root,cfg,_=smoke; target=copy_prerequisites(root,('data','features'))
    remaining=[]
    def fail(root,config,work,mode,budget):
        remaining.append(budget); time.sleep(.03); raise RuntimeError('failed fit attempt')
    monkeypatch.setattr(pipeline,'_fit_versions',fail)
    for _ in range(2):
        with pytest.raises(RuntimeError): pipeline.run_stage('train',cfg,{},target,'synthetic')
    budget=account_runner.load_checkpoint(target/'resource-budget.json')
    assert len(budget['attempts'])==2 and budget['consumed_seconds']>=.06
    assert remaining[1]<remaining[0]
    assert len(read_json(target/'train.manifest.json')['attempts'])==2


def test_final_score_native_reload_and_resume_never_open_training_labels(smoke,monkeypatch):
    """Generated fixture isolates inference routing; approval/provenance gates are mocked,
    and the test is NOT real data certification or authorization evidence.
    """
    from cvar_portfolio.etf.contracts import FEATURE_NAMES
    from cvar_portfolio.etf.splits import annual_schedule
    root,cfg,_=smoke; target=new_root(); target.mkdir(parents=True)
    cal=[date(2016,1,1)+timedelta(days=i) for i in range((date(2026,9,30)-date(2016,1,1)).days+1)]
    version=annual_schedule(cal)[3]; rows=[]; labels=[]
    for day in (date(2022,3,1),date(2023,3,1),date(2023,8,1),date(2023,9,1)):
        for i in range(12):
            rows.append(dict(signal_date=day,ts_code=f'{i:06}',signal_as_of=datetime.combine(day,datetime.min.time(),timezone.utc)+timedelta(hours=10),
                **{name:(i+1)*.01+j*.001 for j,name in enumerate(FEATURE_NAMES)}))
            labels.append(dict(signal_date=day,ts_code=f'{i:06}',entry_date=day+timedelta(days=1),exit_date=day+timedelta(days=6),
                available_at=datetime.combine(day+timedelta(days=6),datetime.min.time(),timezone.utc)+timedelta(hours=10),
                return_5d=(i-5)*.002,label_valid=True))
    training=deepcopy(cfg); training['models'].update(max_rounds=3,earlystop_rounds=2,min_data_in_leaf=2)
    training['proposed']['split_edges']['values'].update(minimum_fit_days=2,minimum_fit_rows=20,minimum_earlystop_days=2,minimum_earlystop_rows=20)
    evidence=dict(input_kind='synthetic',provenance={'kind':'generated_fixture','generator':'t13-final-inference-test'},
        source_hashes={'synthetic':fingerprint({'fixture':1})},market_calendar=cal,calendar_hash=fingerprint([d.isoformat() for d in cal]))
    registry=pipeline.fit_annual(version,pl.DataFrame(rows),pl.DataFrame(labels),training,evidence,target/'frozen')
    from cvar_portfolio.etf.contracts import EvidenceMissing
    # The real entry must independently reject this valid native synthetic model.
    with pytest.raises(EvidenceMissing,match='real model evidence'):
        pipeline._external_files({'frozen_registry':target/'frozen/version-2023/registry.json'},'final_score')
    final_day=date(2024,1,1)
    features=pl.DataFrame(rows).head(12).with_columns(pl.lit(final_day).alias('signal_date'),
        pl.lit(datetime(2024,1,1,10,tzinfo=timezone.utc)).alias('signal_as_of'))
    (target/'data').mkdir(); (target/'features').mkdir()
    atomic_json(target/'data/calendar.json',{'dates':[final_day]})
    atomic_json(target/'data/provenance.json',{'kind':'real','fixture_note':'generated test; admission mocked'})
    features.write_parquet(target/'features/features.parquet')
    features.with_columns(pl.lit(True).alias('in_c')).write_parquet(target/'features/coverage.parquet')
    for stage in ('data','features'):
        files={str(p.relative_to(target)).replace('\\','/'):sha256(p) for p in (target/stage).iterdir()}
        atomic_json(target/f'{stage}.manifest.json',dict(status='completed',identity=fingerprint({'test':stage}),
            mode='final_score',outputs=files,dependencies={},business={'config':{'input_kind':'real'}}))
    cfg=deepcopy(cfg); cfg.update(mode='final_score',input_kind='real',final_evaluation_enabled=True)
    monkeypatch.setattr(pipeline,'require_decisions',lambda *a:None)
    # Only this isolation test bypasses native synthetic-vs-real admission.
    real_admission=pipeline._require_real_registry
    monkeypatch.setattr(pipeline,'_require_real_registry',lambda *a:None)
    monkeypatch.setattr(pipeline,'fit_annual',lambda *a,**k:pytest.fail('final scoring fitted'))
    original=Path.open
    def inference_only(self,*args,**kwargs):
        if self.name in ('labels.parquet','fit.ipc','earlystop.ipc','split-diagnostics.json'):
            raise AssertionError('final scoring opened training labels: '+str(self))
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',inference_only)
    paths={'frozen_registry':target/'frozen/version-2023/registry.json'}
    first=pipeline.run_stage('candidates',cfg,paths,target,'final_score')
    restored=pipeline.run_stage('candidates',cfg,paths,target,'final_score')
    assert restored==first
    scored=pl.read_parquet(target/'candidates/scores.parquet')
    assert scored.height==36 and scored['model_version'].unique().to_list()==[2023]
    assert not any('label' in name for name in scored.columns)
    # Restore the real gate: a completed cache cannot grandfather synthetic models.
    with monkeypatch.context() as admission:
        admission.setattr(pipeline,'_require_real_registry',real_admission)
        with pytest.raises(EvidenceMissing,match='real model evidence'):
            pipeline.run_stage('candidates',cfg,paths,target,'final_score')
    with (target/'frozen/version-2023/mse.txt').open('ab') as stream: stream.write(b'tamper')
    with pytest.raises(InvalidData): pipeline.run_stage('candidates',cfg,paths,target,'final_score')


def test_report_dispatch_uses_readonly_backtest_and_separate_output(smoke,monkeypatch):
    import sys
    import types
    root,cfg,manifest=smoke; target=copy_prerequisites(root,('data','features','train','candidates','backtest'))
    before={name:sha256(target/name) for name in manifest['outputs']}
    def build_report(run_root,upstream):
        validate_manifest(run_root,upstream)
        assert upstream['runtime']['report_inputs']=='backtest/report-inputs.json'
        output=Path(upstream['runtime']['output_root'])/'report.md'
        output.write_text('Synthetic dispatch contract only',encoding='utf-8')
        return output
    monkeypatch.setitem(sys.modules,'cvar_portfolio.etf.report',types.SimpleNamespace(build_report=build_report))
    result=pipeline.run_stage('report',cfg,{},target,'synthetic')
    assert result['status']=='completed'
    assert before=={name:sha256(target/name) for name in manifest['outputs']}
