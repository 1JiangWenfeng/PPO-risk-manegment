"""Synthetic source adapter only; real selection, targets, accounts, audit and report."""
import copy
import shutil
from pathlib import Path
import numpy as np
import polars as pl
import pytest
from cvar_portfolio.etf_rotation import cluster_run as m, cluster
from cvar_portfolio.etf.artifacts import atomic_json,read_json,sha256


@pytest.fixture
def synthetic(tmp_path,monkeypatch):
    from test_etf_trend_accounts import make_case
    from cvar_portfolio.etf_rotation.trend_accounts import decode_frozen,run_accounts
    from cvar_portfolio.etf_rotation.signals import RETURN_SCHEMA,SCORE_SCHEMA
    from cvar_portfolio.etf_rotation.universe import SCHEMA
    cfg,base,history,frozen=make_case(); cfg.update(vol_window=60,annual_vol_target=.1)
    dates=history.dates; schedule=decode_frozen(frozen)['schedule']
    config=cluster.load_config(Path('configs/etf-rotation-cluster.json'))
    config.update(start=frozen['days'][0],end=frozen['days'][-1],expected_days=len(frozen['days']),expected_signals=2)
    prices=pl.DataFrame([dict(trade_date=d,ts_code=c,unit_price=float(np.exp(rate*i))) for c,rate in {'a':.001,'b':.0005,'bond':.0001}.items() for i,d in enumerate(dates)])
    returns=pl.DataFrame([dict(date=d,group_id=g,daily_return=float(.001+.002*np.sin(i/4)+(0 if g=='a' else .00001*np.cos(i))),valid=True,reason='valid') for g in ['a','b'] for i,d in enumerate(dates)],schema=RETURN_SCHEMA)
    scores=pl.DataFrame([dict(date=d,group_id=g,score=2.-i,return60=.1,vol60=.1,valid=True,reason='valid') for d in schedule['signal_date'] for i,g in enumerate(['a','b'])],schema=SCORE_SCHEMA)
    eligible=pl.DataFrame([dict(date=d,ts_code=g,group_id=g,asset_type='industry',history_count=290,amount20=100.,vol60=.1,member_eligible=True,proxy_eligible=True,reason='valid') for d in schedule['signal_date'] for g in ['a','b']],schema=SCHEMA)
    refs=tmp_path/'references'; run_accounts(refs,cfg,base,history,'bond',{2020:.1},frozen)
    roots={}
    for name in ['b4','b6']:
        root=tmp_path/name; root.mkdir(); shutil.copytree(refs/'T0__cost_0.0005',root/(name.upper()+'__cost_0.0005'))
        atomic_json(root/'manifest.json',dict(status='completed',outputs=m._outputs(root)))
        config['sources'][name]['manifest_sha256']=sha256(root/'manifest.json'); roots[name]=root
    data=dict(prices=prices,calendar=pl.DataFrame({'trade_date':dates}),returns=returns,schedule=schedule,eligible=eligible,base_scores=scores,reference_scores=scores,treasury='bond',budgets={2020:.1},frozen=frozen,roots=roots)
    monkeypatch.setattr(cluster,'_validate',lambda cfg:None)
    monkeypatch.setattr(cluster,'load_inputs',lambda *args:data)
    monkeypatch.setattr(m,'ROOT',tmp_path); monkeypatch.setattr(m,'load_config',lambda p:copy.deepcopy(config)); monkeypatch.setattr(m,'load_inputs',lambda *args:data)
    monkeypatch.setattr(m,'identity',lambda *args:dict(synthetic=True))
    monkeypatch.setattr(m,'verify_sources',lambda *args:{k:dict(completed_accounts=n,outputs={}) for k,n in {'source':6,'scores':6,'risk':10,'b4':2,'b6':2}.items()})
    return tmp_path,config,data


def test_full_synthetic_frozen_run_and_readonly_audit(synthetic):
    root,cfg,data=synthetic; parent=root/'artifacts/etf-industry-rotation'
    pre=m.preflight(Path('synthetic'),parent/'preflight')
    assert pre['completed_accounts']==0 and pre['status']=='preflight_passed'
    state=m.run(Path('synthetic'),parent/'run',parent/'preflight/freeze.json')
    assert state['completed_fits']==0 and state['execution_slots']=={'T0':'G0','T1':'G1'} and state['completed_accounts']==2
    before=m._outputs(parent/'run'); assert m.audit_completed(parent/'run')['status']=='passed'; assert before==m._outputs(parent/'run')
    summary=read_json(parent/'run/summary.json')
    assert [(r['new'],r['reference']) for r in summary['comparisons']]==[('G0','B4'),('G1','G0'),('G1','B6')]
    assert set(r['account'] for r in summary['metrics'])=={'G0','G1','B4','B6'}
    assert summary['execution']['G0']['filled']+summary['execution']['G0']['rejected']+summary['execution']['G0']['other_receipts']==len(read_json(parent/'run/T0__cost_0.0005/account.json')['fills'])


def test_drift_stops_before_accounts_and_keeps_failure(synthetic,monkeypatch):
    root,_,_=synthetic; parent=root/'artifacts/etf-industry-rotation'; m.preflight(Path('cfg'),parent/'pre')
    monkeypatch.setattr(m,'identity',lambda *args:dict(synthetic=False))
    with pytest.raises(ValueError,match='freeze_identity_changed'): m.run(Path('cfg'),parent/'bad',parent/'pre/freeze.json')
    assert read_json(parent/'bad/manifest.json')['status']=='failed'; assert not (parent/'bad/T0__cost_0.0005').exists()


def test_source_change_is_durable(synthetic,monkeypatch):
    root,_,_=synthetic
    monkeypatch.setattr(m,'verify_sources',lambda *a:(_ for _ in ()).throw(ValueError('source_changed')))
    out=root/'artifacts/etf-industry-rotation/bad-source'
    with pytest.raises(ValueError,match='source_changed'): m.preflight(Path('cfg'),out)
    assert read_json(out/'manifest.json')['status']=='failed'


@pytest.mark.parametrize('status,count,fits,slots,error',[
    ('running',2,0,{'T0':'G0','T1':'G1'},'completed_manifest'),
    ('completed',1,0,{'T0':'G0','T1':'G1'},'completed_manifest'),
    ('completed',2,1,{'T0':'G0','T1':'G1'},'completed_manifest'),
    ('completed',2,0,{'T0':'M0','T1':'M1'},'execution_mapping')])
def test_invalid_seal_rejected(tmp_path,status,count,fits,slots,error):
    atomic_json(tmp_path/'manifest.json',dict(status=status,completed_accounts=count,completed_fits=fits,execution_slots=slots))
    with pytest.raises(ValueError,match=error): m.audit_completed(tmp_path)


def test_new_output_and_missing_outputs(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    for out in [tmp_path/'outside',tmp_path/'artifacts/etf-industry-rotation']:
        with pytest.raises(ValueError,match='new_isolated_output'): m._new_output(out)
    out=tmp_path/'artifacts/etf-industry-rotation/existing'; out.mkdir(parents=True)
    with pytest.raises(ValueError,match='new_isolated_output'): m._new_output(out)
    with pytest.raises(ValueError,match='required_account_outputs'): m.required_outputs(tmp_path)


def test_cli_preflight_and_readonly(monkeypatch,tmp_path):
    from scripts import run_etf_rotation_cluster as cli,audit_etf_rotation_cluster as audit
    calls=[]; monkeypatch.setattr(cli,'preflight',lambda *a:calls.append('preflight') or {'status':'preflight_passed'})
    monkeypatch.setattr(cli,'run',lambda *a:pytest.fail('unexpected production'))
    cli.main(['--output',str(tmp_path)]); assert calls==['preflight']
    monkeypatch.setattr(audit,'audit_completed',lambda p:{'status':'passed'})
    assert audit.main(['--run',str(tmp_path)])['status']=='passed'; assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault',['hash','seal','missing_output'])
def test_failed_seal_never_completes(synthetic,monkeypatch,fault):
    root,_,_=synthetic; parent=root/'artifacts/etf-industry-rotation'; m.preflight(Path('cfg'),parent/'pre')
    out=parent/'bad'; original=m.atomic_json
    if fault=='hash': monkeypatch.setattr(m,'_outputs',lambda *a:(_ for _ in ()).throw(OSError('injected hash failure')))
    elif fault=='seal':
        def write(path,payload):
            if path.name=='manifest.json' and payload.get('status')=='completed': raise OSError('injected seal failure')
            return original(path,payload)
        monkeypatch.setattr(m,'atomic_json',write)
    else:
        original_report=m.report
        def report(out,*args):
            result=original_report(out,*args); (out/'comparison.svg').unlink(); return result
        monkeypatch.setattr(m,'report',report)
    with pytest.raises((ValueError,OSError)): m.run(Path('cfg'),out,parent/'pre/freeze.json')
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_accounts']==2 and state['outputs']['T0__cost_0.0005/account.json']


def test_identity_ignores_future_unrelated_module_but_binds_imports(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path); monkeypatch.setattr(m,'DEPENDENCIES',('src/cvar_portfolio/etf_rotation/entry.py',))
    folder=tmp_path/'src/cvar_portfolio/etf_rotation'; folder.mkdir(parents=True)
    (folder/'entry.py').write_text('from .helper import function\n',encoding='utf-8')
    helper=folder/'helper.py'; helper.write_text('def function(): return 1\n',encoding='utf-8')
    design=tmp_path/m.DESIGN; design.parent.mkdir(parents=True); design.write_text('fixed design')
    source=tmp_path/'source'; source.mkdir(); atomic_json(source/'manifest.json',dict(identity=dict(implementation={})))
    cfg=dict(version='synthetic',sources=dict(source=dict(path='source')))
    before=m.identity(None,cfg)
    (folder/'future_unrelated.py').write_text('unrelated=True\n',encoding='utf-8')
    assert m.identity(None,cfg)==before
    helper.write_text('def function(): return 2\n',encoding='utf-8')
    assert m.identity(None,cfg)!=before
