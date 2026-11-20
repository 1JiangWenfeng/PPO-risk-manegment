import pytest
from pathlib import Path
from cvar_portfolio.etf_rotation import trend_run as m

def test_existing_output_never_overwritten(tmp_path):
    out=tmp_path/'existing'; out.mkdir(); (out/'keep').write_text('keep')
    with pytest.raises(ValueError,match='new_isolated_output'): m.preflight(Path('configs/etf-rotation-rule-trend.json'),out)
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
    from scripts import run_etf_rotation_rule_trend as cli
    called=[]
    monkeypatch.setattr(cli,'preflight',lambda *a: called.append('preflight') or {'status':'preflight_passed'})
    monkeypatch.setattr(cli,'run',lambda *a: pytest.fail('execute called'))
    cli.main(['--out',str(tmp_path/'out')]); assert called==['preflight']
    with pytest.raises(SystemExit): cli.main(['--out',str(tmp_path/'out'),'--execute'])

def test_failed_preflight_preserves_manifest(monkeypatch,tmp_path):
    from cvar_portfolio.etf.artifacts import read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    out=tmp_path/'artifacts/etf-industry-rotation/new'
    monkeypatch.setattr(m,'load_config',lambda p: (_ for _ in ()).throw(ValueError('config drift')))
    with pytest.raises(ValueError,match='config drift'): m.preflight(Path('bad'),out)
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and state['completed_accounts']==0 and state['outputs']

def test_policy_persistence_error_never_completes_t1(tmp_path,monkeypatch):
    from test_etf_trend_accounts import make_case
    from cvar_portfolio.etf_rotation import trend_accounts as a
    from cvar_portfolio.etf.artifacts import read_json
    cfg,base,history,frozen=make_case(); original=a._save_policy
    def fail(dest,policy):
        if dest.name.startswith('T1'): raise OSError('injected disk persistence failure')
        return original(dest,policy)
    monkeypatch.setattr(a,'_save_policy',fail)
    seen=[]
    with pytest.raises(OSError,match='injected'):
        a.run_accounts(tmp_path,cfg,base,history,'bond',{2020:.1},frozen,progress=lambda *x: seen.append(x))
    assert read_json(tmp_path/'T0__cost_0.0005/status.json')['status']=='completed'
    assert read_json(tmp_path/'T1__cost_0.0005/status.json')['status']=='failed'
    assert seen[-1]==('accounts','T1',1)

def test_source_count_failure_is_durable(monkeypatch,tmp_path):
    from cvar_portfolio.etf.artifacts import read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'load_config',lambda p:{})
    monkeypatch.setattr(m,'identity',lambda *a:{})
    monkeypatch.setattr(m,'verify_sources',lambda *a:{k:{'completed_accounts':0,'outputs':{}} for k in ['source','scores','risk','b4','b6']})
    out=tmp_path/'artifacts/etf-industry-rotation/new'
    with pytest.raises(ValueError,match='source_account_counts'): m.preflight(Path('cfg'),out)
    assert read_json(out/'manifest.json')['status']=='failed'

def test_run_drift_stops_before_source_or_accounts(monkeypatch,tmp_path):
    from cvar_portfolio.etf.artifacts import atomic_json,fingerprint,read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'load_config',lambda p:{})
    monkeypatch.setattr(m,'identity',lambda *a:{'config':'drifted'})
    monkeypatch.setattr(m,'verify_sources',lambda *a: pytest.fail('source reached'))
    freeze=tmp_path/'freeze.json'; atomic_json(freeze,{'status':'preflight_passed','identity':{},'identity_sha256':fingerprint({})})
    out=tmp_path/'artifacts/etf-industry-rotation/run'
    with pytest.raises(ValueError,match='freeze_identity_changed'): m.run(Path('cfg'),out,freeze)
    assert read_json(out/'manifest.json')['completed_accounts']==0

def test_audit_cli_only_writes_stdout(monkeypatch,tmp_path,capsys):
    from scripts import audit_etf_rotation_rule_trend as cli
    monkeypatch.setattr(cli,'audit_completed',lambda p:{'status':'passed'})
    assert cli.main(['--run',str(tmp_path)])=={'status':'passed'}
    assert not list(tmp_path.iterdir())
    assert 'passed' in capsys.readouterr().out

def test_incomplete_seal_rejected(tmp_path):
    with pytest.raises(ValueError,match='required_account_outputs'): m.required_outputs(tmp_path)

def test_completed_audit_rejects_changed_outputs(tmp_path):
    from cvar_portfolio.etf.artifacts import atomic_json
    atomic_json(tmp_path/'manifest.json',dict(status='completed',completed_accounts=2,completed_fits=0,outputs={'missing':'abc'}))
    with pytest.raises(ValueError,match='outputs_changed'): m.audit_completed(tmp_path)

def test_config_identity_uses_canonical_settings_not_location(tmp_path,monkeypatch):
    from cvar_portfolio.etf.artifacts import atomic_json
    # Only identity (no source loading, account execution, or preflight output).
    cfg=m.load_config(Path('configs/etf-rotation-rule-trend.json'))
    copy=tmp_path/'config.json'; atomic_json(copy,cfg)
    assert m.identity(copy,cfg)==m.identity(Path('configs/etf-rotation-rule-trend.json'),cfg)
    altered=dict(cfg,version='changed')
    assert m.identity(copy,altered)!=m.identity(copy,cfg)

def test_outside_root_and_parent_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    for out in [tmp_path/'elsewhere',tmp_path/'artifacts/etf-industry-rotation']:
        with pytest.raises(ValueError,match='new_isolated_output'): m._new_output(out)
        assert not out.exists()

def test_future_changes_preserve_scores_targets_and_account_prefix(tmp_path):
    import copy
    import polars as pl
    from polars.testing import assert_frame_equal
    from test_etf_trend_accounts import make_case
    from cvar_portfolio.etf_rotation.trend_accounts import decode_frozen,run_accounts
    from cvar_portfolio.etf_rotation.trend_scores import build_trend_scores
    from cvar_portfolio.etf_rotation.trend_targets import build_reference_targets
    from cvar_portfolio.etf_rotation.signals import SCORE_SCHEMA
    from cvar_portfolio.etf_rotation.universe import SCHEMA
    from cvar_portfolio.etf.artifacts import read_json
    cfg,_,history,frozen=make_case(); cfg.update(vol_window=60,annual_vol_target=.1)
    schedule=decode_frozen(frozen)['schedule']; days=schedule['signal_date'].to_list(); cutoff=days[0]
    raw=pl.DataFrame([dict(date=d,group_id=c,order_raw=float(i),gap_raw=float(i),direction_raw=float(i),valid=True,reason='valid') for d in days for i,c in enumerate(['a','b'])])
    base=pl.DataFrame([dict(date=d,group_id=c,score=0.,return60=.1,vol60=.1,valid=True,reason='valid') for d in days for c in ['a','b']],schema=SCORE_SCHEMA)
    eligible=pl.DataFrame([dict(date=d,ts_code=c,group_id=c,asset_type='industry',history_count=290,amount20=100.,vol60=.1,member_eligible=True,proxy_eligible=True,reason='valid') for d in days for c in ['a','b']],schema=SCHEMA)
    altered=raw.with_columns(pl.when(pl.col('date')>cutoff).then(-pl.col('gap_raw')).otherwise(pl.col('gap_raw')).alias('gap_raw'))
    a=build_trend_scores(raw,base,eligible,schedule,base)[0]
    b=build_trend_scores(altered,base,eligible,schedule,base)[0]
    assert_frame_equal(a.filter(pl.col('date')<=cutoff),b.filter(pl.col('date')<=cutoff))
    changed_history=copy.deepcopy(history)
    for i,d in enumerate(history.dates):
        if d>cutoff: changed_history.returns[i,:]=.2
    ta=build_reference_targets(a,eligible,schedule,history,'bond',cfg)[1]
    tb=build_reference_targets(b,eligible,schedule,changed_history,'bond',cfg)[1]
    assert ta[cutoff]==tb[cutoff]
    changed=copy.deepcopy(frozen)
    for row in changed['market']:
        if row['date']>days[-1].isoformat(): row['quotes']['a']['price']='99'
    run_accounts(tmp_path/'original',cfg,ta,history,'bond',{2020:.1},frozen)
    run_accounts(tmp_path/'changed',cfg,tb,changed_history,'bond',{2020:.1},changed)
    for arm in ['T0','T1']:
        def prefix(folder):
            account=read_json(tmp_path/folder/(arm+'__cost_0.0005')/'account.json')
            return {k:[r for r in account[k] if r['date']<days[-1].isoformat()] for k in ['ledger','positions','fills']}
        assert prefix('original')['ledger']
        assert prefix('original')==prefix('changed')


@pytest.fixture
def sealing_entry(tmp_path,monkeypatch):
    """Exercise the real entry/seal with synthetic stage stubs, never source accounts."""
    import polars as pl
    from cvar_portfolio.etf.artifacts import atomic_json,fingerprint
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'load_config',lambda p:{})
    monkeypatch.setattr(m,'identity',lambda *a:{})
    counts={'source':6,'scores':6,'risk':10,'b4':2,'b6':2}
    monkeypatch.setattr(m,'verify_sources',lambda *a:{
        k:{'completed_accounts':n,'outputs':{}} for k,n in counts.items()})
    table=pl.DataFrame({'synthetic':[1]})
    data=dict(frozen={},returns=table,calendar=pl.DataFrame({'trade_date':[]}),
        base_scores=table,eligible=table,schedule=table,reference_scores=table,
        prices=table,treasury='bond',budgets={},roots={})
    monkeypatch.setattr(m,'load_inputs',lambda *a:data)
    monkeypatch.setattr(m,'production_counts',lambda *a:{'status':'passed'})
    monkeypatch.setattr(m,'build_trend_features',lambda *a:table)
    monkeypatch.setattr(m,'build_trend_scores',lambda *a:(table,table,{}))
    monkeypatch.setattr(m,'quote_coverage',lambda *a:{'status':'passed'})
    monkeypatch.setattr(m,'PriceHistory',lambda *a:None)
    monkeypatch.setattr(m,'build_reference_targets',lambda *a:({},{},table,{}))
    def accounts(out,*args,progress):
        (out/'account-evidence.txt').write_text('synthetic evidence',encoding='utf-8')
        progress('accounts','T1',2)
        return {'completed_accounts':2}
    monkeypatch.setattr(m,'run_accounts',accounts)
    monkeypatch.setattr(m,'audit_trend_run',lambda *a:{'status':'passed'})
    monkeypatch.setattr(m,'report',lambda out,*a:(out/'report.md').write_text('synthetic report',encoding='utf-8'))
    monkeypatch.setattr(m,'required_outputs',lambda *a:None)
    freeze=tmp_path/'freeze.json'
    atomic_json(freeze,dict(status='preflight_passed',identity={},identity_sha256=fingerprint({})))
    return tmp_path/'artifacts/etf-industry-rotation/seal-test',freeze


@pytest.mark.parametrize('fault',['hash','final_manifest'])
def test_sealing_failures_never_publish_completed(sealing_entry,monkeypatch,fault):
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=sealing_entry; original_sha=m.sha256; original_write=m.atomic_json
    failure=OSError('injected '+fault); published=[]
    def checked_hash(path):
        assert read_json(out/'manifest.json')['status']!='completed'
        if fault=='hash' and path.name=='report.md': raise failure
        return original_sha(path)
    def checked_write(path,payload):
        if path.name=='manifest.json' and payload['status']=='completed':
            assert read_json(path)['status']=='running'
            assert payload['outputs']['account-evidence.txt']==original_sha(out/'account-evidence.txt')
            if fault=='final_manifest': raise failure
        original_write(path,payload)
        if path.name=='manifest.json': published.append(payload['status'])
    monkeypatch.setattr(m,'sha256',checked_hash)
    monkeypatch.setattr(m,'atomic_json',checked_write)
    with pytest.raises(OSError) as caught: m.run(Path('synthetic-config'),out,freeze)
    assert caught.value is failure
    state=read_json(out/'manifest.json')
    assert state['status']=='failed' and 'completed' not in published
    assert state['error']==str(failure) and str(failure) in state['traceback']
    assert state['completed_accounts']==2 and state['completed_fits']==0
    assert state['outputs']['account-evidence.txt']==original_sha(out/'account-evidence.txt')
    if fault=='hash':
        assert 'report.md' not in state['outputs']
        assert any('report.md' in error for error in state['evidence_errors'])
    else:
        assert state['outputs']['report.md']==original_sha(out/'report.md')


def test_secondary_failure_does_not_mask_original_and_saves_fallback(sealing_entry,monkeypatch):
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=sealing_entry; original=m.atomic_json
    failure=OSError('original seal failure')
    def fail(path,payload):
        if path.name=='manifest.json':
            if payload['status']=='completed': raise failure
            if payload['status']=='failed': raise OSError('secondary manifest failure')
        original(path,payload)
    monkeypatch.setattr(m,'atomic_json',fail)
    with pytest.raises(OSError) as caught: m.run(Path('synthetic-config'),out,freeze)
    assert caught.value is failure
    assert read_json(out/'manifest.json')['status']=='running'
    state=read_json(out/'failure.json')
    assert state['status']=='failed' and state['error']==str(failure)
    assert state['outputs']['account-evidence.txt']
    assert any('secondary manifest failure' in e for e in state['evidence_errors'])
    assert any('secondary manifest failure' in e for e in failure.__notes__)


def test_success_publishes_completed_only_with_complete_hash_map(sealing_entry,monkeypatch):
    from cvar_portfolio.etf.artifacts import read_json
    out,freeze=sealing_entry; original=m.atomic_json; published=[]
    def checked_write(path,payload):
        if path.name=='manifest.json' and payload['status']=='completed':
            assert read_json(path)['status']=='running'
            assert payload['outputs']==m._outputs(out)
        original(path,payload)
        if path.name=='manifest.json': published.append(payload['status'])
    monkeypatch.setattr(m,'atomic_json',checked_write)
    result=m.run(Path('synthetic-config'),out,freeze)
    assert result==read_json(out/'manifest.json')
    assert result['status']=='completed' and result['outputs']==m._outputs(out)
    assert published[-1]=='completed' and set(published[:-1])=={'running'}
