import pytest
from cvar_portfolio.etf_rotation.trend_report import classify_delta

def test_tradeoff_is_not_joint_improvement():
    assert classify_delta(.1,.001,'score') == 'tradeoff'
    assert classify_delta(-.1,-.001,'risk') == 'tradeoff'
    assert classify_delta(.1,0.,'score') == 'point_improvement'
    assert classify_delta(0.,-.001,'risk') == 'point_improvement'
import numpy as np
import polars as pl
from cvar_portfolio.etf.artifacts import atomic_json, sha256
from cvar_portfolio.etf_rotation.evaluation import evaluate_account
from cvar_portfolio.etf_rotation.trend_report import report


@pytest.fixture
def sample(tmp_path):
    out=tmp_path/'new'; out.mkdir()
    roots={k:tmp_path/k for k in ['b4','b6']}
    cfg=dict(arms=['T0','T1'],costs=['0.0005'],expected_days=4,expected_signals=1,start='2021-01-04',end='2021-01-07',sources={},bootstrap=dict(seed=20261119,block=20,replicates=1000))
    days=['2021-01-04','2021-01-05','2021-01-06','2021-01-07']
    frozen=dict(days=days,schedule=[dict(signal_date='2020-12-31',execute_date=days[0])],cost='0.0005',initial_cash='1000000',unit_step='0.00000001')
    paths={}
    for arm,rets in [('T0',[.01,-.01,.02,-.005]),('T1',[.005,-.005,.01,-.002]),('B4',[-.01,.01,-.02,.005]),('B6',[.004,-.006,.009,-.003])]:
        root=roots.get(arm.lower(),out); root.mkdir(exist_ok=True)
        p=root/(arm+'__cost_0.0005'); p.mkdir(); paths[arm]=p
        nav=1e6*np.cumprod(1+np.array(rets))
        ledger=[dict(date=d,nav=str(v),actual_equity='.4',actual_treasury='.6',actual_cash='0',target_weights={'X':'.4','511010.SH':'.6'}) for d,v in zip(days,nav)]
        fills=[dict(date=days[0],status='filled',fee='10',notional='20000')]
        atomic_json(p/'account.json',dict(ledger=ledger,fills=fills,positions=[],diagnostics=[],failure=None))
        atomic_json(p/'audit-inputs.json',frozen)
        frame=pl.DataFrame(ledger).with_columns(pl.col('date').str.to_date())
        fs=pl.DataFrame(fills).with_columns(pl.col('date').str.to_date())
        evaluate_account(frame,1e6,fills=fs).write_parquet(p/'metrics.parquet')
        if arm.startswith('T'):
            atomic_json(p/'status.json',dict(status='completed',account_id=p.name,arm=arm))
        else:
            outputs={p.name+'/'+n:sha256(p/n) for n in ['account.json','audit-inputs.json','metrics.parquet']}
            atomic_json(root/'manifest.json',dict(status='completed',outputs=outputs))
            cfg['sources'][arm.lower()]=dict(manifest_sha256=sha256(root/'manifest.json'))
    atomic_json(paths['T1']/'decisions.json',[dict(signal_date='2020-12-31',scale=.8)])
    atomic_json(paths['T1']/'risk-audit.json',[dict(signal_date='2020-12-31',budget=.02,target_cvar=.019,actual_cvar=.021,target_violation=False,actual_violation=True)])
    return out,cfg,roots,paths


def test_report_synthetic_accounts(sample):
    out,cfg,roots,paths=sample
    result=report(out,cfg,roots)
    assert [(r['new'],r['reference']) for r in result['comparisons']]==[('T0','B4'),('T1','T0'),('T1','B6')]
    assert result['comparisons'][0]['classification']=='point_improvement'
    expected_sharpe=lambda x:np.mean(x)/np.std(x,ddof=1)*np.sqrt(252)
    assert result['comparisons'][0]['delta_sharpe']==pytest.approx(expected_sharpe([.01,-.01,.02,-.005])-expected_sharpe([-.01,.01,-.02,.005]))
    assert result['comparisons'][0]['delta_cvar']==pytest.approx(-.01)
    assert all(r['finite_sharpe_replicates']==1000 for r in result['comparisons'])
    full=pl.read_parquet(out/'metrics.parquet')
    assert full.height==8
    r=full.filter((pl.col('account')=='T0__cost_0.0005')&(pl.col('period')=='all')).to_dicts()[0]
    assert r['total_return']==pytest.approx(1.01*.99*1.02*.995-1)
    assert r['mean_equity_exposure']==pytest.approx(.4)
    assert r['fees']==10
    assert result['risk']['triggers']==1 and result['risk']['actual_violations']==1
    assert result['fees']['T0']['sum_daily_fee_drag']==pytest.approx(.00001)
    assert result['promotion_allowed'] is False
    text=(out/'report.md').read_text(encoding='utf-8')
    assert '百分点' in text and '不是独立零成本可交易路径' in text
    for name in ['metrics.parquet','comparison.csv','paired-bootstrap.json','summary.json','report.md']+[n+'.'+e for n in ['comparison','exposure','risk'] for e in ['png','svg']]:
        assert (out/name).stat().st_size>0


@pytest.mark.parametrize('mutation',['day','cost','initial','status','legacy','schedule','hash'])
def test_rejects_identity_mismatches(sample,mutation):
    from cvar_portfolio.etf.artifacts import read_json
    out,cfg,roots,paths=sample
    if mutation=='legacy':
        f=roots['b4']/'manifest.json'; value=read_json(f); value['status']='failed'
    elif mutation=='hash':
        f=paths['B4']/'account.json'; value=read_json(f); value['ledger'][0]['nav']='999999'
    elif mutation=='status':
        f=paths['T1']/'status.json'; value=read_json(f); value['status']='running'
    elif mutation=='day':
        f=paths['T1']/'account.json'; value=read_json(f); value['ledger'].pop()
    else:
        f=paths['T1']/'audit-inputs.json'; value=read_json(f)
        if mutation=='cost': value['cost']='0.001'
        if mutation=='initial': value['initial_cash']='2000000'
        if mutation=='schedule': value['schedule']=[]
    atomic_json(f,value)
    with pytest.raises(ValueError): report(out,cfg,roots)
    assert not (out/'report.md').exists()


def test_undefined_sharpe_is_preserved(sample):
    from cvar_portfolio.etf.artifacts import read_json
    out,cfg,roots,paths=sample
    for arm in ['T0','T1']:
        f=paths[arm]/'account.json'; a=read_json(f)
        for row in a['ledger']: row['nav']='1000000'
        atomic_json(f,a)
        frame=pl.DataFrame(a['ledger']).with_columns(pl.col('date').str.to_date())
        fs=pl.DataFrame(a['fills']).with_columns(pl.col('date').str.to_date())
        evaluate_account(frame,1e6,fills=fs).write_parquet(paths[arm]/'metrics.parquet')
    result=report(out,cfg,roots)
    pair=result['comparisons'][1]
    assert pair['classification']=='undefined'
    assert pair['delta_sharpe'] is None and pair['sharpe_ci95']==[None,None]
    assert pair['finite_sharpe_replicates']==0


def test_rejects_missing_risk_record(sample):
    out,cfg,roots,paths=sample
    atomic_json(paths['T1']/'risk-audit.json',[])
    with pytest.raises(ValueError,match='incomplete_risk_decisions'):
        report(out,cfg,roots)


def test_direction_and_undefined():
    assert classify_delta(-.1,.001,'score')=='not_joint_improvement'
    assert classify_delta(float('inf'),-.001,'risk')=='undefined'
    with pytest.raises(ValueError,match='unknown_comparison'):
        classify_delta(.1,-.001,'other')


def test_rejects_short_legacy_reference_even_with_matching_manifest(sample):
    from cvar_portfolio.etf.artifacts import read_json
    out,cfg,roots,paths=sample
    p=paths['B4']; a=read_json(p/'account.json'); a['ledger'].pop()
    atomic_json(p/'account.json',a)
    manifest=read_json(roots['b4']/'manifest.json')
    manifest['outputs'][p.name+'/account.json']=sha256(p/'account.json')
    atomic_json(roots['b4']/'manifest.json',manifest)
    cfg['sources']['b4']['manifest_sha256']=sha256(roots['b4']/'manifest.json')
    with pytest.raises(ValueError,match='account_dates'): report(out,cfg,roots)


def _windows_reference(sample, arm):
    from cvar_portfolio.etf.artifacts import read_json
    out,cfg,roots,paths=sample
    root=roots[arm.lower()]
    manifest=read_json(root/'manifest.json')
    manifest['outputs']={k.replace('/','\\'):v for k,v in manifest['outputs'].items()}
    atomic_json(root/'manifest.json',manifest)
    cfg['sources'][arm.lower()]['manifest_sha256']=sha256(root/'manifest.json')
    return root,manifest


@pytest.mark.parametrize('arm',['B4','B6'])
def test_windows_manifest_output_keys_load(sample,arm):
    from cvar_portfolio.etf_rotation.trend_report import _load
    out,cfg,roots,paths=sample
    root,_=_windows_reference(sample,arm)
    account,frozen,metrics=_load(root,arm,cfg,True)
    assert len(account['ledger'])==4 and frozen['days'][0]==cfg['start']
    assert metrics.height==2


@pytest.mark.parametrize('arm',['B4','B6'])
@pytest.mark.parametrize('name',['account.json','metrics.parquet','audit-inputs.json'])
def test_windows_manifest_still_rejects_changed_output(sample,arm,name):
    from cvar_portfolio.etf_rotation.trend_report import _load
    out,cfg,roots,paths=sample
    root,_=_windows_reference(sample,arm)
    target=paths[arm]/name
    target.write_bytes(target.read_bytes()+b' ')
    with pytest.raises(ValueError,match='reference_output_changed'):
        _load(root,arm,cfg,True)


def test_mixed_separator_manifest_conflict_is_rejected(sample):
    from cvar_portfolio.etf_rotation.trend_report import _load
    out,cfg,roots,paths=sample
    root,manifest=_windows_reference(sample,'B4')
    key=paths['B4'].name+'/account.json'
    manifest['outputs'][key]=sha256(paths['B4']/'account.json')
    atomic_json(root/'manifest.json',manifest)
    cfg['sources']['b4']['manifest_sha256']=sha256(root/'manifest.json')
    with pytest.raises(ValueError,match='reference_output_duplicate'):
        _load(root,'B4',cfg,True)


@pytest.mark.parametrize('key',['','.',r'..\outside',r'C:\outside',r'C:outside',r'\outside','/outside'])
def test_illegal_reference_output_key_is_rejected(sample,key):
    from cvar_portfolio.etf_rotation.trend_report import _load
    from cvar_portfolio.etf.artifacts import read_json
    out,cfg,roots,paths=sample
    root=roots['b4']; manifest=read_json(root/'manifest.json')
    manifest['outputs'][key]='0'*64
    atomic_json(root/'manifest.json',manifest)
    cfg['sources']['b4']['manifest_sha256']=sha256(root/'manifest.json')
    with pytest.raises(ValueError,match='reference_output_key'):
        _load(root,'B4',cfg,True)
