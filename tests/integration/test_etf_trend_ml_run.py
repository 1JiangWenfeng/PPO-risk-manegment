import pytest
from pathlib import Path
from cvar_portfolio.etf_rotation import trend_ml_run as m

def test_existing_output_never_overwritten(tmp_path):
    out=tmp_path/'existing'; out.mkdir(); (out/'keep').write_text('keep')
    with pytest.raises(ValueError,match='new_isolated_output'): m.preflight(Path('configs/etf-rotation-trend-ml.json'),out)
    assert (out/'keep').read_text()=='keep'

def test_production_counts_reject_missing():
    with pytest.raises(ValueError,match='production_counts'): m.production_counts({'days':[], 'schedule':[]},{'expected_days':727,'expected_signals':152})

def test_missing_candidate_quote():
    import polars as pl
    from datetime import date
    details=pl.DataFrame({'date':[date(2021,1,1)],'ts_code':['a'],'eligible':[True]})
    data={'frozen':{'market':[]},'schedule':pl.DataFrame({'signal_date':[date(2021,1,1)],'execute_date':[date(2021,1,4)]}),'treasury':'bond'}
    with pytest.raises(ValueError,match='candidate_quote_coverage'): m.quote_coverage(data,details)

def test_identity_fingerprint_drift():
    from cvar_portfolio.etf.artifacts import fingerprint
    identity={'config_sha256':'original'}
    frozen={'identity':identity,'identity_sha256':fingerprint(identity),'status':'preflight_passed'}
    m.verify_freeze(frozen,identity)
    with pytest.raises(ValueError,match='freeze_identity_changed'): m.verify_freeze(frozen,{'config_sha256':'changed'})

def test_cli_defaults_preflight(monkeypatch,tmp_path):
    from scripts import run_etf_rotation_trend_ml as cli
    called=[]
    monkeypatch.setattr(cli,'preflight',lambda *a: called.append('preflight') or {'status':'preflight_passed'})
    monkeypatch.setattr(cli,'run',lambda *a: pytest.fail('execute called'))
    cli.main(['--output',str(tmp_path/'out')]); assert called==['preflight']
    with pytest.raises(SystemExit): cli.main(['--output',str(tmp_path/'out'),'--preflight','--freeze','x'])

def test_failed_preflight_preserves_manifest(monkeypatch,tmp_path):
    from cvar_portfolio.etf.artifacts import read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    out=tmp_path/'artifacts/etf-industry-rotation/new'
    monkeypatch.setattr(m,'load_config',lambda p: (_ for _ in ()).throw(ValueError('config drift')))
    with pytest.raises(ValueError,match='config drift'): m.preflight(Path('bad'),out)
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_accounts']==0 and state['outputs']

def test_run_drift_stops_before_source_or_accounts(monkeypatch,tmp_path):
    from cvar_portfolio.etf.artifacts import atomic_json,fingerprint,read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'load_config',lambda p:{'execution_slots':{'T0':'M0','T1':'M1'}})
    monkeypatch.setattr(m,'identity',lambda *a:{'config':'drifted'})
    monkeypatch.setattr(m,'verify_sources',lambda *a: pytest.fail('source reached'))
    freeze=tmp_path/'freeze.json'; atomic_json(freeze,{'status':'preflight_passed','identity':{},'identity_sha256':fingerprint({})})
    out=tmp_path/'artifacts/etf-industry-rotation/run'
    with pytest.raises(ValueError,match='freeze_identity_changed'): m.run(Path('cfg'),out,freeze)
    assert read_json(out/'manifest.json')['completed_accounts']==0

def test_audit_cli_only_writes_stdout(monkeypatch,tmp_path,capsys):
    from scripts import audit_etf_rotation_trend_ml as cli
    monkeypatch.setattr(cli,'audit_completed',lambda p:{'status':'passed'})
    assert cli.main(['--run',str(tmp_path)])=={'status':'passed'}
    assert not list(tmp_path.iterdir())
    assert 'passed' in capsys.readouterr().out

def test_incomplete_seal_rejected(tmp_path):
    with pytest.raises(ValueError,match='required_account_outputs'): m.required_outputs(tmp_path)

def test_completed_audit_rejects_changed_outputs(tmp_path):
    from cvar_portfolio.etf.artifacts import atomic_json
    atomic_json(tmp_path/'manifest.json',dict(status='completed',completed_accounts=2,completed_fits=3,outputs={'missing':'abc'}))
    with pytest.raises(ValueError,match='outputs_changed'): m.audit_completed(tmp_path)

def test_config_identity_uses_canonical_settings_not_location(tmp_path,monkeypatch):
    from cvar_portfolio.etf.artifacts import atomic_json
    # Only identity (no source loading, account execution, or preflight output).
    cfg=m.load_config(Path('configs/etf-rotation-trend-ml.json'))
    copy=tmp_path/'config.json'; atomic_json(copy,cfg)
    assert m.identity(copy,cfg)==m.identity(Path('configs/etf-rotation-trend-ml.json'),cfg)
    altered=dict(cfg,version='changed')
    assert m.identity(copy,altered)!=m.identity(copy,cfg)

def test_outside_root_and_parent_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    for out in [tmp_path/'elsewhere',tmp_path/'artifacts/etf-industry-rotation']:
        with pytest.raises(ValueError,match='new_isolated_output'): m._new_output(out)
        assert not out.exists()



@pytest.fixture
def entry_case(tmp_path,monkeypatch):
    from test_etf_trend_accounts import make_case
    from test_etf_trend_ml_audit import samples
    from cvar_portfolio.etf_rotation.trend_accounts import run_accounts
    from cvar_portfolio.etf.artifacts import atomic_json,fingerprint
    import json
    import polars as pl
    cfg=json.loads(__import__('cvar_portfolio.etf_rotation.trend_ml',fromlist=[''])._FIXED_JSON)
    account_cfg,base,history,frozen=make_case()
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'load_config',lambda p:cfg)
    monkeypatch.setattr(m,'identity',lambda *a:{})
    counts={'source':6,'scores':6,'risk':10,'b4':2,'b6':2}
    monkeypatch.setattr(m,'verify_sources',lambda *a:{k:{'completed_accounts':n,'outputs':{}} for k,n in counts.items()})
    table=samples()
    data=dict(samples=table, frozen=frozen, returns=pl.DataFrame(),calendar=pl.DataFrame({'trade_date':[]}),base_scores=pl.DataFrame(),eligible=pl.DataFrame(),schedule=pl.DataFrame(),reference_scores=pl.DataFrame(),prices=pl.DataFrame(),treasury='bond',budgets={2020:.1},roots={})
    monkeypatch.setattr(m,'load_data',lambda *a:data)
    monkeypatch.setattr(m,'production_counts',lambda *a:{'status':'passed'})
    monkeypatch.setattr(m,'build_trend_features',lambda *a:table)
    monkeypatch.setattr(m,'augment_samples',lambda *a:table)
    monkeypatch.setattr(m,'quote_coverage',lambda *a:{'status':'passed'})
    monkeypatch.setattr(m,'score_table',lambda *a:pl.DataFrame())
    monkeypatch.setattr(m,'PriceHistory',lambda *a:history)
    monkeypatch.setattr(m,'build_reference_targets',lambda *a:(base,base,pl.DataFrame(),{}))
    monkeypatch.setattr(m,'report',lambda *a:None)
    monkeypatch.setattr(m,'required_outputs',lambda *a:None)
    from cvar_portfolio.etf_rotation.trend_ml_audit import audit_training
    monkeypatch.setattr(m,'audit_ml_run',lambda out,*a:dict(status='passed',restored_rows=audit_training(out,cfg,table).height))
    freeze=tmp_path/'freeze.json';atomic_json(freeze,dict(status='preflight_passed',identity={},identity_sha256=fingerprint({})))
    return tmp_path/'artifacts/etf-industry-rotation/run',freeze


def test_three_real_synthetic_fits_two_real_synthetic_accounts(entry_case):
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=entry_case
    state=m.run(Path('synthetic-config'),out,freeze)
    assert state['status']=='completed' and state['completed_fits']==3 and state['completed_accounts']==2
    assert state['execution_slots']=={'T0':'M0','T1':'M1'}
    assert len(list((out/'training').glob('*.joblib')))==3
    for arm in ['T0','T1']:
        a=read_json(out/f'{arm}__cost_0.0005/account.json')
        assert a['ledger'] and a['failure'] is None
    assert read_json(out/'independent-audit.json')['restored_rows']==3


def test_failure_preserves_models_and_completed_first_account(entry_case,monkeypatch):
    from cvar_portfolio.etf_rotation import trend_accounts
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=entry_case
    monkeypatch.setattr(trend_accounts,'make_t1_targets',lambda *a:(_ for _ in ()).throw(ValueError('injected risk failure')))
    with pytest.raises(ValueError,match='injected'): m.run(Path('cfg'),out,freeze)
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_fits']==3 and state['completed_accounts']==1
    assert read_json(out/'T0__cost_0.0005/status.json')['status']=='completed'
    assert state['outputs']['training/lightgbm-2021.joblib']


def test_partial_training_failure_preserves_completed_fold(entry_case,monkeypatch):
    from lightgbm import LGBMRegressor
    from cvar_portfolio.etf.artifacts import read_json
    original=LGBMRegressor.fit; calls=[]
    def fail_second(self,*args,**kwargs):
        calls.append(1)
        if len(calls)==2: raise RuntimeError('second annual fit fails')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(LGBMRegressor,'fit',fail_second)
    out,freeze=entry_case
    with pytest.raises(RuntimeError,match='second annual'): m.run(Path('cfg'),out,freeze)
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_fits']==1 and state['completed_accounts']==0
    assert state['outputs']['training/lightgbm-2021.joblib']
    assert not (out/'T0__cost_0.0005').exists()


@pytest.mark.parametrize('fault',['hash','seal'])
def test_seal_failure_keeps_three_fits_and_two_accounts(entry_case,monkeypatch,fault):
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=entry_case; original_sha=m.sha256; original_write=m.atomic_json
    def fail_hash(path):
        if fault=='hash' and path.name=='independent-audit.json': raise OSError('injected hash')
        return original_sha(path)
    def fail_write(path,value):
        if fault=='seal' and path.name=='manifest.json' and value.get('status')=='completed': raise OSError('injected seal')
        return original_write(path,value)
    monkeypatch.setattr(m,'sha256',fail_hash);monkeypatch.setattr(m,'atomic_json',fail_write)
    with pytest.raises(OSError,match='injected'): m.run(Path('cfg'),out,freeze)
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_fits']==3 and state['completed_accounts']==2
    assert state['outputs']['training/lightgbm-2021.joblib']
