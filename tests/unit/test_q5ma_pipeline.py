"""Finite orchestration: isolation, identity, failure durability and persistence."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

import pytest

from cvar_portfolio.q5_multiasset import pipeline as p
from test_q5ma_audit import good_run


@pytest.fixture(autouse=True)
def inprocess_control_fixture(monkeypatch, tmp_path):
    """Component mocks stay in this process; lifecycle tests use real children."""
    from cvar_portfolio.q5_multiasset.supervisor import PHASES
    monkeypatch.setattr(p,'preflight',p._preflight)
    monkeypatch.setattr(p,'_worker_memory_gate',lambda *args:None)
    def execute(phase, out):
        out=p._run_path(out)
        with p._exclusive(out):
            control=tmp_path/('control-'+__import__('uuid').uuid4().hex);control.mkdir()
            owner=p.read_json(out.parent/'.locks'/(out.name+'.lock'))
            previous=p._WORKER_LEASE
            p._WORKER_LEASE=(out,owner,control)
            try:
                for operation in PHASES[phase]:
                    result=p._worker_stage(operation,out,{})
                    if result.get('reuse'):return result['status']
                return result
            finally:p._WORKER_LEASE=previous
    monkeypatch.setattr(p,'prepare',lambda out:execute('prepare',out))
    monkeypatch.setattr(p,'run_matrix',lambda out:execute('run',out))


def test_no_false_completion():
    assert not p.transition_allowed('preflight_passed', 'completed')
    assert not p.transition_allowed('failed', 'completed')
    assert p.transition_allowed('audited', 'completed')


def test_external_output_rejected(tmp_path):
    with pytest.raises(ValueError, match='output'):
        p.preflight(Path('configs/q5-stock-bond-gold.json'), tmp_path/'outside')


def test_two_lock_contenders(tmp_path):
    root = tmp_path/'run'
    with p._exclusive(root):
        for _ in range(2):
            with pytest.raises(ValueError, match='locked'):
                with p._exclusive(root):
                    pytest.fail('second writer entered')
    assert not (tmp_path/'.locks/run.lock').exists()


def test_forged_prepared_without_manifest_rejected(tmp_path, monkeypatch):
    root=tmp_path/'run'; root.mkdir()
    p._atomic_json(root/'status.json', {'status':'prepared'})
    monkeypatch.setattr(p, '_run_path', lambda path: Path(path))
    with pytest.raises((ValueError, OSError)):
        p.run_matrix(root)
    assert json.loads((root/'status.json').read_text())['status']=='prepared'


@pytest.fixture
def isolated(tmp_path,monkeypatch):
    repo=tmp_path/'repo';repo.mkdir();(repo/'configs').mkdir()
    cfg=json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    p._atomic_json(repo/'configs/q5-stock-bond-gold.json',cfg)
    source=repo/'original.bin';source.write_bytes(b'original')
    bound=dict(config_sha256=p.fingerprint(cfg),sources={'one':{'path':str(source),'sha256':p.sha256(source)}},
               bundle={'path':str(repo/'bundle'),'files':{'model':p.sha256(source)}},derived_dependencies={},
               code={'git_head':'historical','files':{'pipeline.py':'frozen'}},environment={'packages':{'numpy':'installed'}})
    monkeypatch.setattr(p,'REPO',repo)
    def bind(config,root):
        result=json.loads(json.dumps(bound));result['sources']['one']['sha256']=p.sha256(source)
        return result
    monkeypatch.setattr(p,'bind_sources',bind)
    monkeypatch.setattr(p,'reserve_run',lambda root,name: (root/name).mkdir(parents=True,exist_ok=False))
    monkeypatch.setattr(p,'_resource_estimate',lambda *args:dict(passed=True,estimated_peak_bytes=100,
        physical_available_bytes=1000,estimated_disk_bytes=100,disk_free_bytes=1000))
    root=repo/'artifacts/q5-stock-bond-gold/run'
    return root,repo,cfg,bound,source


def prepared_case(isolated):
    root,repo,cfg,bound,source=isolated
    p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    p._atomic_json(root/'inputs/schema.json',{'evidence_kind':'bound_research'})
    p._atomic_json(root/'calibration/budget.json',{'budget':.02})
    p._status(root,'prepared');p._save_checkpoint(root,'prepared')
    return root,cfg


@pytest.mark.parametrize('damage',['changed','deleted'])
def test_prepared_stage_rejects_child_change_before_any_account(isolated,monkeypatch,damage):
    from cvar_portfolio.q5_multiasset.sources import bind_derived_dependencies
    root,repo,cfg,bound,source=isolated
    parent=repo/'etf/manifest.json';child=parent.parent/'unified_panel.parquet'
    child.parent.mkdir();child.write_bytes(b'ETF child')
    p._atomic_json(parent,{'outputs':{'unified_panel.parquet':p.sha256(child)}})
    bound['sources']['etf_manifest']={'path':str(parent),'sha256':p.sha256(parent)}
    original=p.bind_sources
    def bind(config,repository):
        result=original(config,repository)
        result['derived_dependencies']=bind_derived_dependencies(result['sources'])
        return result
    monkeypatch.setattr(p,'bind_sources',bind)
    prepared_case(isolated)
    before=p._inventory(root);parent_before=parent.read_bytes()
    if damage=='changed':child.write_bytes(b'changed only child')
    else:child.unlink()
    monkeypatch.setattr(p,'run_account',lambda *a,**kw:pytest.fail('account reached'))
    with pytest.raises(ValueError):p.run_matrix(root)
    assert p._inventory(root)==before and parent.read_bytes()==parent_before


def test_existing_directory_and_failed_runs_immutable(isolated,monkeypatch):
    root,repo,cfg,bound,source=isolated
    monkeypatch.setattr(p,'_resource_estimate',lambda *args:dict(passed=False,estimated_peak_bytes=2000,
        physical_available_bytes=1000,estimated_disk_bytes=100,disk_free_bytes=1000))
    with pytest.raises(ValueError,match='resource blocked'):
        p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    assert p.read_json(root/'status.json')['status']=='failed'
    before=p._inventory(root)
    with pytest.raises(FileExistsError):
        p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    with pytest.raises(ValueError):p.prepare(root)
    assert p._inventory(root)==before
    p.manifest(root)


@pytest.mark.parametrize('damage',['config','budget','source','code','environment','unlisted','state'])
def test_prepared_identity_rejects_tampering(isolated,monkeypatch,damage):
    root,cfg=prepared_case(isolated)
    _,repo,_,bound,source=isolated
    if damage=='config':
        cfg['cost_per_side']=.001;p._atomic_json(root/'config.json',cfg)
    elif damage=='budget':p._atomic_json(root/'calibration/budget.json',{'budget':.03})
    elif damage=='source':source.write_bytes(b'changed')
    elif damage=='code':bound['code']['files']['pipeline.py']='changed'
    elif damage=='environment':bound['environment']['packages']['numpy']='different'
    elif damage=='unlisted':(root/'unlisted').write_text('unexpected')
    else:p._atomic_json(root/'status.json',{'status':'preflight_passed'})
    if damage in ('config','budget','state'):p._snapshot(root)  # reach semantic checks
    before=p._inventory(root)
    with pytest.raises(ValueError):p.run_matrix(root)
    assert p._inventory(root)==before


def test_prepared_reuse_is_readonly_and_source_heads_are_historical(isolated):
    root,cfg=prepared_case(isolated)
    isolated[3]['code']['git_head']='later-docs-commit'
    before=p._inventory(root)
    assert p.prepare(root)['status']=='prepared'
    assert p._inventory(root)==before


def test_unrelated_configuration_is_not_permanent_dependency(isolated):
    root,cfg=prepared_case(isolated)
    (isolated[1]/'configs/unrelated.json').write_text('{"new":true}')
    assert p._verify_identity(root,cfg)
    # The stage protection itself still detects changes *during* a stage.
    before=p._protected()
    (isolated[1]/'configs/unrelated.json').write_text('{"new":false}')
    with pytest.raises(ValueError,match='during this stage'):p._check_protected(before)


def test_interrupted_prepare_leaves_failure(isolated,monkeypatch):
    root,repo,*_=isolated
    p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    monkeypatch.setattr(p,'load_reference',lambda *args:object())
    def interrupted(*args,**kwargs):raise KeyboardInterrupt()
    monkeypatch.setattr(p,'load_market',interrupted)
    with pytest.raises(KeyboardInterrupt):p.prepare(root)
    assert p.read_json(root/'status.json')['status']=='failed'
    p.manifest(root)


def test_physical_resource_estimate_small_index_only(tmp_path,monkeypatch):
    path=tmp_path/'stock.parquet'
    dates=pd.bdate_range('2022-01-01',periods=300).strftime('%Y%m%d').astype(int)
    pd.DataFrame({'trade_date':np.repeat(dates,2),'ts_code':['a','b']*len(dates),
                  'close':np.ones(len(dates)*2)}).to_parquet(path,index=False)
    monkeypatch.setattr(p,'_capacity',lambda root:dict(physical_total_bytes=16*1024**3,
        physical_available_bytes=8*1024**3,disk_free_bytes=100*1024**3))
    result=p._resource_estimate({'end':'2026-09-30'},{'sources':{'stocks':{'path':str(path)}}},tmp_path)
    assert result['days']==300 and result['stocks']==2
    assert result['index_read_columns']==['trade_date','ts_code']
    assert result['estimated_peak_bytes']==int(max(result[k] for k in
        ('market_peak_bytes','inference_peak_bytes','prepare_audit_peak_bytes','account_peak_bytes'))*1.25)
    assert result['passed']
    assert result['phase']=='preflight' and 'shared preparation' in result['disk_scope']
    monkeypatch.setattr(p,'_capacity',lambda root:dict(physical_total_bytes=16*1024**3,
        physical_available_bytes=512*1024**2,disk_free_bytes=100*1024**3))
    assert not p._resource_estimate({'end':'2026-09-30'},{'sources':{'stocks':{'path':str(path)}}},tmp_path)['passed']
    # No old resident/USS or pagefile credit can lower a new worker's gate.
    peak=result['estimated_peak_bytes']
    capacity=dict(physical_total_bytes=16*1024**3,physical_available_bytes=peak-100*1024**2,
                  disk_free_bytes=100*1024**3,private_commit_bytes=10*1024**3)
    monkeypatch.setattr(p,'_capacity',lambda root:capacity)
    assert not p._resource_estimate({'end':'2026-09-30'},{'sources':{'stocks':{'path':str(path)}}},tmp_path)['passed']
    capacity['current_private_resident_bytes']=200*1024**2
    credited=p._resource_estimate({'end':'2026-09-30'},{'sources':{'stocks':{'path':str(path)}}},tmp_path)
    assert not credited['passed'] and credited['estimated_peak_bytes']==peak
    assert credited['estimated_additional_peak_bytes']==peak
    # A new worker must also reserve its still-resident controller, even if
    # someone reports a large current USS or pagefile value.
    from types import SimpleNamespace
    import psutil
    parent_rss=64*1024**2
    monkeypatch.setattr(p,'_WORKER_LEASE',(tmp_path,{'pid':123},tmp_path))
    monkeypatch.setattr(psutil,'Process',lambda pid:SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=parent_rss)))
    charged=p._resource_estimate({'end':'2026-09-30'},{'sources':{'stocks':{'path':str(path)}}},tmp_path)
    assert charged['estimated_peak_bytes']==peak+int(parent_rss*1.25)
    assert charged['controller_resident_bytes']==parent_rss and not charged['passed']


@pytest.fixture(scope='module')
def persisted(good_run,tmp_path_factory):
    """Real persistence adapter + real independent audits, explicit synthetic sources."""
    root=tmp_path_factory.mktemp('pipeline-persisted')
    cfg=p.read_json(good_run/'config.json');schema=p.read_json(good_run/'inputs/schema.json')
    ds=np.asarray(schema['dates']);codes=tuple(schema['codes']);stock=tuple(schema['stock_codes'])
    prices=pd.read_parquet(good_run/'inputs/prices.parquet')
    quotes=pd.read_parquet(good_run/'inputs/quote_status.parquet')
    scores=pd.read_parquet(good_run/'inputs/scores.parquet')
    n=len(codes);shape=(len(ds),n);cols=[codes.index(c) for c in stock]
    values=prices.research_price.to_numpy().reshape(shape);flags=np.isfinite(values)
    risk=np.zeros(shape,bool)
    for i in range(252,len(ds)):risk[i]=np.isfinite(values[i-252:i+1]).all(axis=0)
    reasons=np.where(~np.isfinite(values),1,np.where(risk,0,2))
    raw={name:quotes[name].to_numpy(float).reshape(shape)[:,cols] for name in
         ('open','high','low','close','volume','amt','pct_chg','direction')}
    etfs=('510300.SH','511010.SH','518880.SH');erows=np.flatnonzero(ds>=20220104);ecols=[codes.index(c) for c in etfs]
    calendar=p.read_json(good_run/'inputs/calendar_audit.json');calendar['calendar_basis']='synthetic'
    metadata=dict(risk_eligible=risk,exclusion_reason=reasons,
        exclusion_reason_labels={0:'complete_history',1:'missing_current_price',2:'incomplete_contiguous_history'},
        calendar_audit=calendar,instruments={c:{'price_basis':'synthetic','source_sha256':next(iter(cfg['sources'].values()))['sha256']} for c in codes},
        stock_quote_status=dict(codes=stock,reason=np.zeros((len(ds),len(stock))),reason_bits={'1':'invalid'},**raw),
        etf_quote_status=dict(codes=etfs,dates=ds[erows],source_sha256='synthetic',available_at=[],price_basis=[],
            tradable=np.ones((len(erows),3),bool),volume_lots=np.full((len(erows),3),100.),amount_cny=np.full((len(erows),3),1000.)))
    panel=p.MarketPanel(ds,codes,tuple(prices['class'].iloc[:n]),values,flags,flags,metadata)
    rows=scores.observation_row.unique();ss=(len(rows),len(stock))
    sig=p.SignalPanel(ds[rows],stock,*(scores[c].to_numpy().reshape(ss) for c in
                      ('raw_score','ema_score','risk_eligible','rank','q5_weight')))
    forward=np.full((len(ds),len(stock)),np.nan);forward[:-1]=values[1:,cols]/values[:-1,cols]-1
    original=dict(returns=forward,eligible=np.ones(forward.shape,bool))
    cache=root/'alpha/frozen_alpha';cache.mkdir(parents=True)
    for name in schema['model_order']:np.save(cache/(name+'.npy'),scores[name].to_numpy(np.float32).reshape(ss))
    p._atomic_json(cache/'manifest.json',{'model_order':schema['model_order']})
    points=pd.read_csv(good_run/'calibration/points.csv',float_precision='round_trip').fillna({'scenario_ref':''})
    points.attrs['budget_evidence']=p.read_json(good_run/'calibration/budget.json')
    scenarios={}
    for name in points.scenario_ref:
        if name:
            with np.load(good_run/name,allow_pickle=False) as data:
                scenarios[name]={k:data[k].tolist() for k in data.files}
    points.attrs['scenarios']=scenarios
    p._persist_shared(root,cfg,panel,original,sig,rows,pd.read_parquet(good_run/'inputs/states.parquet'),
        pd.DataFrame(p.read_json(good_run/'hmm_fits.json')),points,evidence_kind='synthetic_engineering')
    for name in ('config.json','source_manifest.json','environment.json'):shutil.copyfile(good_run/name,root/name)
    shutil.copytree(good_run/'accounts',root/'accounts')
    p._snapshot(root)
    return root


def test_persistence_exact_schema_and_independent_inputs(persisted):
    result=p.audit_inputs(persisted)
    assert result['passed'],result
    assert result['evidence_kind']=='synthetic_engineering'
    panel,sig,states,budget=p._load_prepared(persisted)
    assert panel.codes==tuple(p.read_json(persisted/'inputs/schema.json')['codes'])
    assert budget==p.read_json(persisted/'calibration/budget.json')['budget']
    assert not panel.prices.flags.writeable and not sig.q5.flags.writeable
    assert len(p.read_json(persisted/'hmm_fits.json'))>0
    assert 'alpha/frozen_alpha/manifest.json' in p.read_json(persisted/'manifest.json')['files']


def test_all_eight_loaded_accounts_independently_audit(persisted,tmp_path):
    root=tmp_path/'eight';shutil.copytree(persisted,root)
    panel,sig,states,budget=p._load_prepared(root)
    cfg=json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    ref=p.load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))
    for arm in p.ARMS:
        if (root/'accounts'/arm).exists():continue
        result=p.run_account(arm,panel,sig,states,budget,cfg,root/'accounts'/arm,reference=ref)
        assert result['status']=='completed',result
    p._snapshot(root,pending=True)
    checks=p._audit_all(root,p.read_json(root/'config.json'),persist=True)
    assert checks['inputs']['passed'],checks
    for kind in ('accounts','risk'):
        for arm,result in checks[kind].items():assert result['passed'],(kind,arm,result)
    with pytest.raises(ValueError,match='bound research'):
        p._completion_checks(root,cfg,checks)
    report=p._atomic_report(root,root)
    assert set(report['complete_accounts'])==set(p.ARMS),report
    assert set(report['outputs'])==p.REPORT_FILES
    assert p.read_json(root/'metrics.json')['evidence_kind']=='synthetic_engineering'
    assert all((root/name).is_file() for name in p.REPORT_FILES)
    # Source bundle is verified again after real synthetic execution/reporting.
    p.load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))


@pytest.fixture
def orchestrated(isolated,monkeypatch):
    """Control-plane fixture: audit verdicts deliberately mocked, never research evidence."""
    root,cfg=prepared_case(isolated)
    dates=[20240102,20260930]
    p._csv(root/'inputs/calendar.csv',pd.DataFrame({'date':dates}))
    p._save_checkpoint(root,'prepared')
    monkeypatch.setattr(p,'_load_prepared',lambda out:(object(),object(),pd.DataFrame(),.02))
    reference=object();monkeypatch.setattr(p,'load_regime_reference',lambda bundle:reference)
    called=[]
    def account(arm,panel,signals,states,budget,config,out,*,reference):
        called.append(arm);out.mkdir(exist_ok=False)
        result={'status':'completed','arm':arm}
        p._atomic_json(out/'status.json',result)
        p._csv(out/'ledger.csv',pd.DataFrame({'date':dates}))
        return result
    monkeypatch.setattr(p,'run_account',account)
    verdict=dict(passed=True,engineering_integrity=True,execution_completed=True,
                 evidence_kind='bound_research',risk_coverage_complete=True,financial_constraints_always_satisfied=False)
    monkeypatch.setattr(p,'audit_inputs',lambda root:verdict.copy())
    def account_verdict(account, *args):
        if not (account/'status.json').is_file():
            return {**verdict, 'passed':False, 'engineering_integrity':False, 'execution_completed':False}
        return {**verdict, 'execution_completed':p.read_json(account/'status.json')['status']=='completed'}
    monkeypatch.setattr(p,'audit_account',account_verdict)
    monkeypatch.setattr(p,'audit_risk',account_verdict)
    def report(run,out):
        p.manifest(run)
        for name in p.REPORT_FILES:p._atomic_bytes(out/name,b'synthetic control plane output')
        return {'outputs':sorted(p.REPORT_FILES),'complete_accounts':[arm for arm in p.ARMS
            if p.read_json(run/'accounts'/arm/'status.json')['status']=='completed']}
    monkeypatch.setattr(p,'build_report',report)
    return root,cfg,called,isolated


def test_atomic_complete_and_readonly_reaudit(orchestrated,monkeypatch):
    root,cfg,called,isolated=orchestrated
    source_sha=p.sha256(isolated[4])
    assert p.run_matrix(root)['status']=='completed'
    assert called==list(p.ARMS)
    assert p.manifest(root)['scope']=='sealed'
    before=p._inventory(root)
    # Legitimate unrelated configurations do not invalidate completed evidence.
    (isolated[1]/'configs/other-project.json').write_text('{"changed":true}')
    assert p.audit_run(root)['completed'] is True
    assert p._inventory(root)==before and p.sha256(isolated[4])==source_sha
    exported=root.parent/'separate-report'
    assert set(p.export_report(root,exported)['outputs'])==p.REPORT_FILES
    assert p._inventory(root)==before
    with pytest.raises(ValueError):p.export_report(root,root/'nested')
    with pytest.raises(ValueError):p.run_matrix(root)
    assert p._inventory(root)==before


@pytest.mark.parametrize('tamper',[False,True])
def test_run_check_binds_new_control_files_before_strict_manifest(orchestrated,monkeypatch,tamper):
    root,cfg,called,_=orchestrated
    verdict=p.audit_inputs
    checked=[]
    def strict_inputs(folder):
        if not checked:
            if tamper:
                (folder/'inputs/calendar.csv').write_text('changed after snapshot',encoding='utf-8')
            inventory=p.manifest(folder)
            assert inventory['scope']=='audit_pending'
            assert {'protected-run.json','resources-run.json'} <= inventory['files'].keys()
            checked.append(True)
        return verdict(folder)
    monkeypatch.setattr(p,'audit_inputs',strict_inputs)
    if tamper:
        with pytest.raises(ValueError,match='SHA mismatch'):
            p.run_matrix(root)
        assert not called and p.read_json(root/'status.json')['status']=='failed'
    else:
        assert p.run_matrix(root)['status']=='completed'
        assert checked==[True] and called==list(p.ARMS)


@pytest.mark.parametrize('failure',['report','interrupt','failed_arm','shared_error','audit','missing_day','synthetic'])
def test_no_false_success_from_partial_or_failed_stage(orchestrated,monkeypatch,failure):
    root,cfg,called,isolated=orchestrated
    if failure in ('report','interrupt'):
        def bad_report(run,out):
            p._atomic_bytes(out/'report.md',b'partial report')
            if failure=='interrupt':raise KeyboardInterrupt()
            raise ValueError('report renderer failed')
        monkeypatch.setattr(p,'build_report',bad_report)
    elif failure in ('failed_arm','shared_error','missing_day'):
        real=p.run_account
        def damaged(*args,**kwargs):
            result=real(*args,**kwargs)
            if args[0]=='G':
                if failure=='missing_day':p._csv(args[-1]/'ledger.csv',pd.DataFrame({'date':[20240102]}))
                else:
                    result.update(status='failed',error_code='NUMERICAL_FAILURE' if failure=='failed_arm' else 'DATA_ERROR')
                    p._atomic_json(args[-1]/'status.json',result)
            return result
        monkeypatch.setattr(p,'run_account',damaged)
    elif failure=='audit':
        monkeypatch.setattr(p,'audit_risk',lambda *args:dict(passed=False,engineering_integrity=False,
            execution_completed=True,evidence_kind='bound_research',risk_coverage_complete=False))
    else:
        monkeypatch.setattr(p,'audit_inputs',lambda root:dict(passed=True,evidence_kind='synthetic_engineering'))
    with pytest.raises((ValueError,KeyboardInterrupt)):p.run_matrix(root)
    assert p.read_json(root/'status.json')['status']=='failed'
    p.manifest(root)
    before=p._inventory(root)
    with pytest.raises(ValueError):p.run_matrix(root)
    assert p._inventory(root)==before
    if failure=='failed_arm':
        assert called==list(p.ARMS)
        assert all((root/name).is_file() for name in p.REPORT_FILES)
    if failure=='shared_error':assert not (root/'report.md').exists()
    if failure=='shared_error':assert called==['T','G']
    if failure=='synthetic':assert called==[]


def test_interruption_between_manifest_and_final_status(orchestrated,monkeypatch):
    root,_,_,_=orchestrated
    p._status(root,'running');p._status(root,'audited')
    write=p._atomic_bytes
    def interrupted(path,payload):
        if Path(path)==root/'status.json':raise KeyboardInterrupt()
        return write(path,payload)
    monkeypatch.setattr(p,'_atomic_bytes',interrupted)
    with pytest.raises(KeyboardInterrupt):p._seal_completed(root,{'outputs':sorted(p.REPORT_FILES)})
    assert p.read_json(root/'status.json')['status']=='audited'
    with pytest.raises(ValueError,match='SHA mismatch'):p.manifest(root)


def test_failed_diagnostic_report_requires_independent_risk_audit(orchestrated,monkeypatch):
    root,cfg,called,_=orchestrated
    original=p.run_account
    def failed(*args,**kwargs):
        result=original(*args,**kwargs)
        if args[0]=='G':
            result.update(status='failed',error_code='CASH_INFEASIBLE')
            p._atomic_json(args[-1]/'status.json',result)
        return result
    monkeypatch.setattr(p,'run_account',failed)
    monkeypatch.setattr(p,'audit_risk',lambda *args:dict(passed=False,engineering_integrity=False,
        evidence_kind='bound_research',execution_completed=False,risk_coverage_complete=False))
    monkeypatch.setattr(p,'build_report',lambda *args:pytest.fail('unaudited diagnostic report reached'))
    with pytest.raises(ValueError,match='diagnostic independent audit'):
        p.run_matrix(root)
    assert called==list(p.ARMS)
    assert p.read_json(root/'status.json')['status']=='failed'
    assert not (root/'report.md').exists()
    assert p.manifest(root)['scope']=='sealed'


def test_child_process_cannot_acquire_lock(tmp_path):
    root=tmp_path/'locked-run'
    script="from pathlib import Path\nfrom cvar_portfolio.q5_multiasset.pipeline import _exclusive\nwith _exclusive(Path(__import__('sys').argv[1])): pass"
    with p._exclusive(root):
        for _ in range(2):
            result=subprocess.run([sys.executable,'-c',script,str(root)],capture_output=True,text=True)
            assert result.returncode!=0 and 'run locked' in result.stderr


@pytest.mark.parametrize('args',[['--phase','run','--config','x','--out','x'],
    ['--phase','prepare','--config','x','--out','x'],['--phase','preflight','--out','x'],
    ['--phase','preflight','--config','x','--out','x','--synthetic']])
def test_cli_rejects_mutable_or_synthetic_protocol(args):
    result=subprocess.run([sys.executable,'scripts/run_q5_multiasset.py',*args],capture_output=True,text=True)
    assert result.returncode==2


def test_market_aggregates_keep_original_pre2017_warmup():
    ds=np.array([20161201,20161202,20161205,20161206,20161207])
    forward=np.array([[np.nan,np.nan],[np.nan,np.nan],[.02,-.01],[-.03,.02],[np.nan,np.nan]])
    eligible=np.array([[False,False],[False,False],[True,True],[True,False],[True,True]])
    result=p._market_aggregates(ds,{'returns':forward,'eligible':eligible})
    assert result.date.tolist()==ds[1:].tolist()
    assert result.valid_stocks.tolist()==[0,0,1,2]
    assert result.market_return.iloc[:2].isna().all()
    assert result.market_return.iloc[2:].to_list()==pytest.approx([.02,-.005])
    assert result.breadth.iloc[2:].to_list()==[0,.5]


def test_technical_fix_new_run_links_immutable_failure(isolated):
    root,repo,*_=isolated
    p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    p._fail(root,ValueError('old defect'),'prepare')
    old=p._inventory(root)
    new=root.parent/'technical-fix'
    assert p.preflight(repo/'configs/q5-stock-bond-gold.json',new,previous_run=root,reason='repair engineering defect')['status']=='preflight_passed'
    link=p.read_json(new/'technical_fix.json')
    assert link['previous_run']==str(root) and link['manifest_sha256']==p.sha256(root/'manifest.json')
    assert p._inventory(root)==old
    with pytest.raises(ValueError):p.preflight(repo/'configs/q5-stock-bond-gold.json',root,previous_run=root,reason='overwrite')


def test_prepare_wires_full_axes_and_explicit_joint_readiness(isolated,monkeypatch):
    from types import SimpleNamespace
    root,repo,cfg,*_=isolated
    p.preflight(repo/'configs/q5-stock-bond-gold.json',root)
    dates=pd.bdate_range('2022-01-04',periods=400).strftime('%Y%m%d').astype(int).to_numpy()
    codes=('000001.SZ','511010.SH','518880.SH')
    risk=np.zeros((len(dates),3),bool);risk[252:]=True
    panel=p.MarketPanel(dates,codes,('stock','treasury','gold'),np.ones((len(dates),3)),
        np.ones((len(dates),3),bool),np.ones((len(dates),3),bool),{'risk_eligible':risk})
    original={'first':240,'codes':codes[:1],'dates':dates,'eligible':np.ones((len(dates),1),bool),
              'returns':np.zeros((len(dates),1)),'returns_alignment':'start'}
    called=[]
    def q5(scores,rows,span,buffer):
        assert rows[0]==252 and span==1 and buffer==2.25
        return np.ones_like(scores),np.ones_like(scores)
    ref=SimpleNamespace(model=SimpleNamespace(q5_panel=q5))
    monkeypatch.setattr(p,'load_reference',lambda path:ref)
    monkeypatch.setattr(p,'load_market',lambda config,bound,**kwargs:(panel,original))
    def infer(reference,inputs,rows,scratch):
        assert reference is ref and inputs is original
        assert rows.tolist()==list(range(240,400)) and scratch.parent==root and scratch.name.startswith('alpha-stage-')
        cache=scratch/'frozen_alpha';cache.mkdir(parents=True)
        np.save(cache/'raw_score.npy',np.ones((len(rows),1)))
        called.append('infer');return np.load(cache/'raw_score.npy',mmap_mode='r')
    monkeypatch.setattr(p,'infer_scores',infer)
    state=pd.DataFrame({'date':dates});fits=pd.DataFrame()
    monkeypatch.setattr(p,'build_states',lambda reference,inputs:(state,fits))
    points=pd.DataFrame();points.attrs['budget_evidence']={'budget':.02}
    monkeypatch.setattr(p,'calibrate',lambda market,states,config,reference:(.02,points))
    def persist(out,config,market,inputs,sig,rows,states,actual_fits,actual_points):
        assert market is panel and inputs is original and states is state and actual_fits is fits
        assert actual_points is points
        assert sig.dates.tolist()==dates[240:].tolist()
        assert not sig.q5[:12].any() and np.all(sig.q5[12:]==1)
        p._atomic_json(out/'inputs/schema.json',{'evidence_kind':'bound_research'})
        p._atomic_json(out/'calibration/budget.json',{'budget':.02})
        pd.DataFrame({'date':np.repeat(dates,len(codes)),
                      'code':list(codes)*len(dates),
                      'research_price':panel.prices.ravel()}).to_parquet(out/'inputs/prices.parquet',index=False)
        called.append('persist')
    monkeypatch.setattr(p,'_persist_shared',persist)
    monkeypatch.setattr(p,'audit_inputs',lambda out:dict(passed=True,evidence_kind='bound_research'))
    assert p.prepare(root)['status']=='prepared'
    assert called==['infer','persist']
    assert (root/'alpha/frozen_alpha/raw_score.npy').is_file()
    np.testing.assert_array_equal(np.load(root/'inputs/risk-window-store/prices.npy'),panel.prices)
    assert not list(root.glob('alpha-stage-*'))
    assert p.prepare(root)['status']=='prepared'
    assert called==['infer','persist']  # No repeated inference or calibration.


def test_report_publication_uses_external_staging(orchestrated,monkeypatch):
    root,_,_,_=orchestrated
    p._snapshot(root,pending=True)
    def build(run,out):
        assert out!=run and not out.is_relative_to(run)
        assert not (run/'report.md').exists()
        for name in p.REPORT_FILES:p._atomic_bytes(out/name,b'finished report')
        return {'outputs':sorted(p.REPORT_FILES),'complete_accounts':list(p.ARMS)}
    monkeypatch.setattr(p,'build_report',build)
    p._atomic_report(root,root)
    assert all((root/name).read_bytes()==b'finished report' for name in p.REPORT_FILES)


def test_failed_inference_cache_is_not_published(tmp_path,monkeypatch):
    def infer(reference,original,rows,stage):
        stage.mkdir();(stage/'partial.npy').write_bytes(b'partial')
        raise KeyboardInterrupt()
    monkeypatch.setattr(p,'infer_scores',infer)
    with pytest.raises(KeyboardInterrupt):p._infer_atomic(None,{},np.arange(1),tmp_path)
    assert not (tmp_path/'alpha').exists()
    assert len(list(tmp_path.glob('alpha-stage-*/partial.npy')))==1


def test_different_runs_compete_for_one_export_directory(tmp_path):
    """Real competing processes; synchronize the old TOCTOU existence checks."""
    cfg=p.read_json(Path('configs/q5-stock-bond-gold.json'))
    roots=[tmp_path/'source-a',tmp_path/'source-b']
    for root in roots:
        root.mkdir()
        p._atomic_json(root/'config.json',cfg)
        p._atomic_json(root/'status.json',{'status':'completed'})
        p._snapshot(root)
    before=[p._inventory(root) for root in roots]
    out=tmp_path/'shared-export';barrier=tmp_path/'barrier';barrier.mkdir()
    script=r'''
import sys,time
from pathlib import Path
from cvar_portfolio.q5_multiasset import pipeline as p
run,out,barrier=map(lambda x:Path(x).resolve(),sys.argv[1:])
p._run_path=lambda path:Path(path).resolve()
p._verify_identity=lambda *args:None
exists=Path.exists
def synchronized_exists(path):
    result=exists(path)
    if path==out and not result:
        (barrier/run.name).write_text('ready')
        deadline=time.monotonic()+20
        while not all(exists(barrier/name) for name in ('source-a','source-b')):
            if time.monotonic()>deadline:raise RuntimeError('barrier timeout')
            time.sleep(.01)
    return result
Path.exists=synchronized_exists
def build(source,stage):
    for name in sorted(p.REPORT_FILES):
        p._atomic_bytes(stage/name,source.name.encode())
    return {'outputs':sorted(p.REPORT_FILES),'complete_accounts':list(p.ARMS)}
p.build_report=build
try:
    p.export_report(run,out)
except (ValueError,FileExistsError):
    raise SystemExit(3)
'''
    children=[subprocess.Popen([sys.executable,'-c',script,str(root),str(out),str(barrier)],
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for root in roots]
    results=[]
    try:
        for child in children:
            stdout,stderr=child.communicate(timeout=40)
            results.append((child.returncode,stdout,stderr))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill();child.communicate()
    assert sorted(item[0] for item in results)==[0,3],results
    winner=roots[[item[0] for item in results].index(0)].name.encode()
    assert {file.relative_to(out).as_posix() for file in out.rglob('*') if file.is_file()}==p.REPORT_FILES
    assert all((out/name).read_bytes()==winner for name in p.REPORT_FILES)
    assert [p._inventory(root) for root in roots]==before


@pytest.mark.parametrize('partial',[False,True])
def test_failed_export_reservation_is_never_reused(orchestrated,monkeypatch,partial):
    root,_,_,_=orchestrated
    p.run_matrix(root)
    source_before=p._inventory(root)
    out=root.parent/'failed-export'
    def failed_report(run,stage):
        if partial:p._atomic_bytes(stage/'report.md',b'failed renderer evidence')
        raise ValueError('renderer failed')
    monkeypatch.setattr(p,'build_report',failed_report)
    with pytest.raises(ValueError,match='renderer failed'):p.export_report(root,out)
    assert out.is_dir()
    before=p._inventory(out)
    with pytest.raises(ValueError,match='new separate'):p.export_report(root,out)
    assert p._inventory(out)==before and p._inventory(root)==source_before
