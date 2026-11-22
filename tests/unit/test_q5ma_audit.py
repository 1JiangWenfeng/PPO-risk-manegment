"""Persisted semantic audits reject tampering even with updated outer hashes."""
import ast
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.audit_inputs import audit_inputs
from cvar_portfolio.q5_multiasset.audit_accounts import audit_account
from cvar_portfolio.q5_multiasset.audit_risk import audit_risk, independent_tail
from cvar_portfolio.q5_multiasset.certificate_storage import CertificateReader, write_certificate


def logical_certificate(path):
    account=path.parent.parent
    journal=[json.loads(s) for s in (account/'solver.jsonl').read_text(encoding='utf-8').splitlines()]
    row=next(r for r in journal if r['certificate_ref']==path.relative_to(account).as_posix())
    return CertificateReader(account).read(row['certificate_ref'],row)


def replace_certificate(path,value):
    # These are disposable test accounts, never sealed production evidence.
    path.unlink();path.with_suffix('.bin').unlink()
    digest=write_certificate(path,value)
    journal=path.parent.parent/'solver.jsonl'
    rows=[json.loads(s) for s in journal.read_text(encoding='utf-8').splitlines()]
    for row in rows:
        if row['certificate_ref']==path.relative_to(path.parent.parent).as_posix():
            row['certificate_sha256']=digest
    journal.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')


def test_fractional_tail_reference():
    assert independent_tail([.2, .1, 0], [.02, .04, .94]) == pytest.approx(.14)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seal(root, scope='sealed', pending=()):
    write_json(root/'manifest.json', dict(schema_version=1, scope=scope, pending_outputs=list(pending),
        files={p.relative_to(root).as_posix(): digest(p) for p in root.rglob('*')
               if p.is_file() and p.name != 'manifest.json' and p.relative_to(root).as_posix() not in pending}))


@pytest.fixture(scope='module')
def good_run(tmp_path_factory):
    # Producers only create synthetic files; auditors never call them.
    from cvar_portfolio.q5_multiasset.contracts import MarketPanel
    from cvar_portfolio.q5_multiasset.sources import load_reference
    from cvar_portfolio.q5_multiasset.regime import build_states
    from cvar_portfolio.q5_multiasset.signals import build_signals
    from cvar_portfolio.q5_multiasset.calibration import calibrate
    from cvar_portfolio.q5_multiasset.accounts import run_account
    root = tmp_path_factory.mktemp('audit-original')
    inp = root/'inputs'; inp.mkdir()
    ref = load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))
    cfg = json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    ds = pd.bdate_range('2019-01-01', '2024-01-05').strftime('%Y%m%d').astype(int).to_numpy()
    rng = np.random.default_rng(938)
    codes = ('000001.SZ','000002.SZ','510300.SH','511010.SH','518880.SH','CBA00621')
    classes = ('stock','stock','calibration','treasury','gold','treasury')
    ret = rng.normal(0,[.015,.018,.013,.003,.009,.002],(len(ds),6))
    prices = 100*np.cumprod(1+ret,axis=0)
    prices[ds < 20220104,2:5] = np.nan
    flags = np.isfinite(prices)
    panel = MarketPanel(ds,codes,classes,prices,flags,flags,{})
    forward=np.full((len(ds),2),np.nan)
    forward[:-1]=prices[1:,:2]/prices[:-1,:2]-1
    original = dict(dates=ds,returns=forward,eligible=np.ones((len(ds),2),bool),returns_alignment='start')
    states,fits = build_states(ref,original)
    states.to_parquet(inp/'states.parquet',index=False)
    write_json(root/'hmm_fits.json',fits.to_dict('records'))
    pd.DataFrame(dict(date=ds[1:],market_return=forward[:-1].mean(axis=1),
        breadth=(forward[:-1]<0).mean(axis=1),valid_stocks=2)).to_csv(inp/'market_features.csv',index=False)
    budget,points = calibrate(panel,states,cfg,ref)
    (root/'calibration/scenarios').mkdir(parents=True)
    for name,data in points.attrs['scenarios'].items():
        np.savez_compressed(root/name,**data)
    write_json(root/'calibration/budget.json',points.attrs['budget_evidence'])
    points.to_csv(root/'calibration/points.csv',index=False)
    risk_ok = np.zeros(prices.shape,bool)
    for i in range(252,len(ds)):
        risk_ok[i] = np.isfinite(prices[i-252:i+1]).all(axis=0)
    rows = np.arange(240,len(ds))
    model = np.full((len(rows),2),.25,np.float32)
    ready = risk_ok[rows,:2].any(axis=1)&risk_ok[rows,3:5].all(axis=1)
    sig = build_signals(ref,model.astype(float),rows,ds,codes[:2],risk_ok[rows,:2],membership_ready=ready)
    score_rows=[]
    for i,d in enumerate(sig.dates):
        for j,c in enumerate(sig.codes):
            score_rows.append(dict(date=int(d),code=c,observation_row=int(rows[i]),LightGBM=float(model[i,j]),
                XGBoost=float(model[i,j]),MLP=float(model[i,j]),raw_score=float(sig.raw_scores[i,j]),
                ema_score=float(sig.ema_scores[i,j]),original_eligible=True,risk_eligible=bool(risk_ok[rows[i],j]),
                exclusion_reason='complete_history' if risk_ok[rows[i],j] else 'incomplete_contiguous_history',
                rank=float(sig.ranks[i,j]),q5_weight=float(sig.q5[i,j]),warmup_only=not ready[i]))
    pd.DataFrame(score_rows).to_parquet(inp/'scores.parquet',index=False)
    records=[];quotes=[]
    for i,d in enumerate(ds):
        for j,c in enumerate(codes):
            records.append(dict(date=int(d),code=c,**{'class':classes[j]},research_price=prices[i,j],
                available_at=f'{str(d)[:4]}-{str(d)[4:6]}-{str(d)[6:]}T18:00:00+08:00',
                price_basis='synthetic',source_sha256='synthetic'))
            quotes.append(dict(date=int(d),code=c,can_buy=bool(flags[i,j]),can_sell=bool(flags[i,j]),verified=False,
                reason='synthetic',open=prices[i,j],high=prices[i,j]*1.01,low=prices[i,j]*.99,
                close=prices[i,j],volume=100.,amt=1000.,pct_chg=1.,direction=1.,reason_bits=0,
                tradable=bool(flags[i,j]),volume_lots=100.,amount_cny=1000.))
    pd.DataFrame(records).to_parquet(inp/'prices.parquet',index=False)
    pd.DataFrame(quotes).to_parquet(inp/'quote_status.parquet',index=False)
    weeks=pd.to_datetime(ds.astype(str)).isocalendar();pairs=list(zip(weeks.year,weeks.week))
    pd.DataFrame(dict(date=ds,is_weekly_signal=[i==len(ds)-1 or pairs[i]!=pairs[i+1] for i in range(len(ds))],
        execution_date=[*map(int,ds[1:]),None],information_time=cfg['available_time'],calendar_basis='synthetic')).to_csv(inp/'calendar.csv',index=False)
    write_json(inp/'schema.json',dict(schema_version=1,evidence_kind='synthetic_engineering',dates=ds.tolist(),codes=list(codes),stock_codes=list(codes[:2]),
        model_order=['LightGBM','XGBoost','MLP'],sort_keys={'prices.parquet':['date','code'],
        'quote_status.parquet':['date','code'],'scores.parquet':['date','code'],'states.parquet':['date'],
        'calendar.csv':['date'],'market_features.csv':['date']}))
    write_json(inp/'calendar_audit.json',dict(schema_version='1.0',matched=True,deleted_observations=0,
        stock_observations=len(ds),stock_history_start=int(ds[0]),end=int(ds[-1])))
    for arm in ('R0','R2','T'):
        result=run_account(arm,panel,sig,states,budget,cfg,root/'accounts'/arm,reference=ref)
        assert result['status']=='completed',result
    source=root.parent/'synthetic-source.bin';source.write_bytes(b'synthetic-original')
    cfg['sources']={'fixture':dict(path=str(source),sha256=digest(source))}
    price_table=pd.read_parquet(inp/'prices.parquet')
    price_table['source_sha256']=digest(source)
    price_table.to_parquet(inp/'prices.parquet',index=False)
    write_json(root/'config.json',cfg)
    canonical=json.dumps(cfg,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    code_files={p.as_posix():digest(p) for p in Path('src/cvar_portfolio/q5_multiasset').rglob('*.py')}
    from cvar_portfolio.q5_multiasset.audit_inputs import REQUIRED_RUNTIME_FILES
    code_files.update({name:digest(Path(name)) for name in REQUIRED_RUNTIME_FILES})
    write_json(root/'source_manifest.json',dict(schema_version='1.0',config_sha256=hashlib.sha256(canonical).hexdigest(),
        sources={'fixture':dict(path=str(source),sha256=digest(source),expected_sha256=digest(source))},
        bundle={'path':str(source.parent),'files':{source.name:digest(source)}},
        code={'git_head':'synthetic','git_status':'','files':code_files}))
    write_json(root/'environment.json',{'synthetic':True})
    evidence=json.loads((root/'calibration/budget.json').read_text(encoding='utf-8'))
    evidence['source_sha256']={'fixture':digest(source)}
    write_json(root/'calibration/budget.json',evidence)
    seal(root)
    return root


@pytest.fixture
def case(good_run,tmp_path):
    root=tmp_path/'run';shutil.copytree(good_run,root)
    return root,json.loads((root/'config.json').read_text(encoding='utf-8'))


def test_actual_persisted_accounts_pass(case):
    root,cfg=case
    assert audit_inputs(root)['passed']
    for arm in ('R0','R2','T'):
        result=audit_account(root/'accounts'/arm,root/'inputs',cfg)
        assert result['passed'],(arm,result.get('errors'))
        result=audit_risk(root/'accounts'/arm,root/'inputs',cfg)
        assert result['passed'],(arm,result.get('errors'))


@pytest.mark.parametrize('damage',['fee','units','date','price','order','last_state'])
def test_internal_account_tampering(case,damage):
    root,cfg=case;a=root/'accounts/R0'
    if damage in ('fee','date'):
        p=a/'ledger.csv';x=pd.read_csv(p);x.loc[1,'fees' if damage=='fee' else 'date']+=1;x.to_csv(p,index=False)
    elif damage in ('units','price'):
        p=a/'positions.parquet';x=pd.read_parquet(p);x.loc[0,'units' if damage=='units' else 'price']+=1;x.to_parquet(p,index=False)
    elif damage=='last_state':
        p=a/'last_state.json';x=json.loads(p.read_text(encoding='utf-8'));x['cash']+=1;write_json(p,x)
    else:
        p=a/'orders.csv';x=pd.read_csv(p);x.loc[0,'requested_delta']+=1;x.to_csv(p,index=False)
    seal(root)
    assert not audit_account(a,root/'inputs',cfg)['passed']


@pytest.mark.parametrize('damage',['probability','budget','score','ema','q','fit','calendar','manifest'])
def test_input_semantic_tampering(case,damage):
    root,cfg=case
    if damage=='budget':
        p=root/'calibration/budget.json';x=json.loads(p.read_text(encoding='utf-8'));x['budget']*=1.2;write_json(p,x)
    elif damage=='fit':
        p=root/'hmm_fits.json';x=json.loads(p.read_text(encoding='utf-8'));x[-1]['active_cutoff']=x[-1]['refit_date'];write_json(p,x)
    elif damage=='calendar':
        p=root/'inputs/calendar.csv';x=pd.read_csv(p);x.loc[len(x)-2,'execution_date']+=1;x.to_csv(p,index=False)
    elif damage=='manifest':
        (root/'accounts/R0/extra-decision.json').write_text('{}')
        assert not audit_inputs(root)['passed'];return
    else:
        p=root/'inputs'/('states.parquet' if damage=='probability' else 'scores.parquet')
        x=pd.read_parquet(p);key={'probability':'p_low','score':'raw_score','ema':'ema_score','q':'q5_weight'}[damage]
        x.loc[len(x)-1,key]+=.01;x.to_parquet(p,index=False)
    seal(root)
    assert not audit_inputs(root)['passed']


@pytest.mark.parametrize('damage',['scenario','probability','budget','target_q','base','mapping','certificate','event'])
def test_risk_tampering(case,damage):
    root,cfg=case;a=root/'accounts/R2'
    if damage in ('scenario','probability','budget'):
        p=a/'monitor-risk/20240103.npz'
        with np.load(p) as f:x={k:f[k] for k in f.files}
        if damage=='scenario':x['returns'][0,0]+=.1
        elif damage=='probability':x['probabilities'][0]+=.001;x['probabilities'][1]-=.001
        else:x['budget']*=2
        np.savez_compressed(p,**x)
    elif damage in ('target_q','base'):
        p=a/'targets.jsonl';x=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
        if damage=='target_q':x[0]['q']['000001.SZ']+=.1
        else:x[0]['base'][0]+=.01
        p.write_text('\n'.join(json.dumps(v) for v in x)+'\n')
    elif damage in ('mapping','certificate'):
        p=a/('problems/20240102.json' if damage=='mapping' else 'certificates/20240102.json')
        x=json.loads(p.read_text(encoding='utf-8')) if damage=='mapping' else logical_certificate(p)
        if damage=='mapping':x['problem']['mapping'][0][0]+=.01
        else:x['solves'][0]['model']['q'][0]+=.01
        if damage=='certificate':replace_certificate(p,x)
        else:write_json(p,x)
    else:
        p=a/'monitor.csv';x=pd.read_csv(p);x.loc[0,'active']=not bool(x.loc[0,'active']);x.to_csv(p,index=False)
    seal(root)
    assert not audit_risk(a,root/'inputs',cfg)['passed']


def test_risk_snapshot_and_target_use_verified_persisted_q_identity(case):
    root,cfg=case;a=root/'accounts/R0'
    # These adjacent floats still sum to one and satisfy the independent
    # equal-rank mathematics. Only persisted evidence defines numeric identity.
    q={'000001.SZ':np.nextafter(.5,1.),'000002.SZ':np.nextafter(.5,0.)}
    p=root/'inputs/scores.parquet';frame=pd.read_parquet(p)
    for code,weight in q.items():
        frame.loc[(frame.code==code)&~frame.warmup_only,'q5_weight']=weight
    frame.to_parquet(p,index=False)
    for p in (a/'problems').glob('*.json'):
        record=json.loads(p.read_text(encoding='utf-8'));record['snapshot']['q']=q;write_json(p,record)
    p=a/'targets.jsonl';targets=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
    for target in targets:target['q']=q
    p.write_text(''.join(json.dumps(v)+'\n' for v in targets),encoding='utf-8')
    seal(root)
    result=audit_risk(a,root/'inputs',cfg)
    assert result['passed'],result.get('errors')


@pytest.mark.parametrize('damage',['snapshot_ulp','snapshot_member','snapshot_date',
    'snapshot_categories','target_ulp','target_member','target_categories'])
def test_risk_exact_snapshot_and_target_identity_rejects_tamper(case,damage):
    root,cfg=case;a=root/'accounts/R0'
    if damage.startswith('snapshot'):
        p=a/'problems/20240102.json';record=json.loads(p.read_text(encoding='utf-8'));value=record['snapshot']
    else:
        p=a/'targets.jsonl';record=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()];value=record[0]
    if damage.endswith('ulp'):value['q']['000001.SZ']=float(np.nextafter(value['q']['000001.SZ'],1.))
    elif damage.endswith('member'):value['q']['wrong-member']=value['q'].pop('000001.SZ')
    elif damage.endswith('date'):value['date']=20240103
    else:value['active_categories']=[False,True,True]
    if isinstance(record,list):p.write_text(''.join(json.dumps(v)+'\n' for v in record),encoding='utf-8')
    else:write_json(p,record)
    seal(root)
    result=audit_risk(a,root/'inputs',cfg)
    assert not result['passed']
    assert 'deterministic q/' in result['errors'][0],result


def test_manifest_pending_scope(case):
    root,_=case
    write_json(root/'audits/inputs.json',{'pending':True})
    seal(root,'audit_pending',['audits/inputs.json'])
    assert audit_inputs(root)['passed']
    seal(root)
    write_json(root/'audits/inputs.json',{'tampered':True})
    assert not audit_inputs(root)['passed']


def test_auditors_do_not_import_production_calculators():
    for name in ('audit_inputs','audit_accounts','audit_risk'):
        tree=ast.parse((Path('src/cvar_portfolio/q5_multiasset')/(name+'.py')).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom):
                assert (node.module or '').split('.')[-1] not in {'allocation','solver','execution','risk','monitor','signals','regime','calibration'}


def test_original_source_tamper_is_not_reblessed(case,tmp_path):
    root,cfg=case
    original=Path(cfg['sources']['fixture']['path'])
    source=tmp_path/'source.bin';source.write_bytes(original.read_bytes())
    cfg['sources']['fixture']['path']=str(source)
    write_json(root/'config.json',cfg)
    binding=json.loads((root/'source_manifest.json').read_text(encoding='utf-8'))
    binding['config_sha256']=hashlib.sha256(json.dumps(cfg,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    binding['sources']['fixture']['path']=str(source)
    write_json(root/'source_manifest.json',binding)
    source.write_bytes(b'changed original source')
    seal(root)
    result=audit_inputs(root)
    assert not result['passed'] and 'original source changed' in result['errors'][0]


@pytest.mark.parametrize('damage',['quote_flag','raw_quote','synthetic_protocol','synthetic_promotion','pending_escape','signal_date'])
def test_extra_contract_tampering(case,damage):
    root,cfg=case
    if damage in ('quote_flag','raw_quote'):
        p=root/'inputs/quote_status.parquet';f=pd.read_parquet(p)
        f.loc[len(f)-6,'can_buy' if damage=='quote_flag' else 'close']=False if damage=='quote_flag' else 1.
        f.to_parquet(p,index=False)
    elif damage=='synthetic_protocol':
        cfg['cost_per_side']=.01;write_json(root/'config.json',cfg)
        p=root/'source_manifest.json';binding=json.loads(p.read_text(encoding='utf-8'))
        binding['config_sha256']=hashlib.sha256(json.dumps(cfg,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        write_json(p,binding)
    elif damage=='synthetic_promotion':
        p=root/'inputs/schema.json';f=json.loads(p.read_text(encoding='utf-8'))
        f['evidence_kind']='bound_research';write_json(p,f)
    elif damage=='pending_escape':
        seal(root,'audit_pending',['accounts/R0/ledger.csv'])
        assert not audit_inputs(root)['passed'];return
    else:
        p=root/'accounts/R0/targets.jsonl';f=[json.loads(v) for v in p.read_text(encoding='utf-8').splitlines()]
        f[0]['signal_date']+=1
        p.write_text('\n'.join(json.dumps(v) for v in f)+'\n',encoding='utf-8')
        seal(root)
        assert not audit_account(root/'accounts/R0',root/'inputs',cfg)['passed'];return
    seal(root)
    result=audit_inputs(root)
    assert not result['passed']
    if damage=='synthetic_protocol':
        assert 'cost_per_side: frozen protocol value changed' in result['errors'][0]


def shock_run(case,tmp_path,arm):
    from cvar_portfolio.q5_multiasset.contracts import MarketPanel,SignalPanel
    from cvar_portfolio.q5_multiasset.accounts import run_account
    from cvar_portfolio.q5_multiasset.sources import load_reference
    original,cfg=case;root=tmp_path/'shock'
    shutil.copytree(original,root,ignore=shutil.ignore_patterns('accounts','manifest.json'))
    p=root/'inputs/prices.parquet';price=pd.read_parquet(p)
    price.loc[(price.date>=20240104)&price.code.isin(['510300.SH','511010.SH','518880.SH','CBA00621']),'research_price']*=.1
    price.to_parquet(p,index=False)
    p=root/'inputs/quote_status.parquet';quote=pd.read_parquet(p)
    for key in ('open','high','low','close'):
        quote.loc[(quote.date>=20240104)&quote.code.isin(['510300.SH','511010.SH','518880.SH','CBA00621']),key]*=.1
    quote.to_parquet(p,index=False)
    ds=price.date.unique();codes=tuple(price.code.unique());shape=(len(ds),len(codes))
    panel=MarketPanel(ds,codes,tuple(price.groupby('code',sort=False)['class'].first()),
        price.research_price.to_numpy().reshape(shape),quote.can_buy.to_numpy().reshape(shape),
        quote.can_sell.to_numpy().reshape(shape),{})
    s=pd.read_parquet(root/'inputs/scores.parquet');stock=tuple(s.code.unique());sh=(len(s.date.unique()),len(stock))
    sig=SignalPanel(s.date.unique(),stock,*[s[k].to_numpy().reshape(sh) for k in
        ('raw_score','ema_score','risk_eligible','rank','q5_weight')])
    states=pd.read_parquet(root/'inputs/states.parquet')
    budget=json.loads((root/'calibration/budget.json').read_text(encoding='utf-8'))['budget']
    production_cfg=json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    ref=load_reference(Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'))
    status=run_account(arm,panel,sig,states,budget,production_cfg,root/'accounts'/arm,reference=ref)
    seal(root)
    return root,cfg,status


@pytest.mark.parametrize('arm',['T','R2'])
def test_actual_cvar_breach_is_diagnostic_not_audit_failure(case,tmp_path,arm):
    root,cfg,status=shock_run(case,tmp_path,arm)
    assert status['status']=='completed',status
    result=audit_risk(root/'accounts'/arm,root/'inputs',cfg)
    assert result['passed'],result.get('errors')
    assert result['evidence_kind']=='synthetic_engineering'
    assert result['current_cvar_breaches']>0
    assert not result['financial_constraints_always_satisfied']
    if arm=='R2':
        decisions=[json.loads(v) for v in (root/'accounts/R2/targets.jsonl').read_text(encoding='utf-8').splitlines()]
        assert any(d['reason']=='risk' for d in decisions)
        p=root/'accounts/R2/certificates/20240104.json'
        certificate=logical_certificate(p)
        assert [s['phase'] for s in certificate['solves']]==['full','min_cash','deviation']
        assert certificate['solves'][0]['status']=='PrimalInfeasible'
        changed=json.loads(json.dumps(certificate))
        changed['solves'][2]['cash_bound']+=.01
        journal=root/'accounts/R2/solver.jsonl'
        original_journal=journal.read_text(encoding='utf-8')
        replace_certificate(p,changed)
        seal(root)
        assert not audit_risk(root/'accounts'/arm,root/'inputs',cfg)['passed']
        replace_certificate(p,certificate);journal.write_text(original_journal,encoding='utf-8');seal(root)
    events=pd.read_csv(root/'accounts'/arm/'events.csv')
    events.loc[0,'duration_days']+=1
    events.to_csv(root/'accounts'/arm/'events.csv',index=False)
    seal(root)
    assert not audit_risk(root/'accounts'/arm,root/'inputs',cfg)['passed']


@pytest.fixture
def identity_case(tmp_path,monkeypatch):
    from cvar_portfolio.q5_multiasset import audit_inputs as module
    repo=tmp_path/'repo';bundle=repo/'bundle'
    write_json(bundle/'configs/strategy.json',{'weights':'synthetic'})
    (bundle/'models').mkdir();(bundle/'models/model.bin').write_bytes(b'frozen-model')
    (bundle/'q5risk').mkdir();(bundle/'q5risk/predict.py').write_text('pass\n',encoding='utf-8')
    registered={p.relative_to(bundle).as_posix():digest(p) for p in bundle.rglob('*') if p.is_file()}
    manifest=bundle/'configs/files.sha256.json';write_json(manifest,registered)
    package=repo/'src/cvar_portfolio/q5_multiasset';package.mkdir(parents=True)
    for name in ('__init__.py','audit_inputs.py','execution.py'):
        (package/name).write_text('pass\n',encoding='utf-8')
    for name in module.REQUIRED_RUNTIME_FILES:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('pass\n',encoding='utf-8')
    (repo/'irrelevant.py').write_text('pass\n',encoding='utf-8')
    cfg={'sources':{'q5_manifest':{'path':'bundle/configs/files.sha256.json','sha256':digest(manifest)}}}
    bound={'bundle':{'path':str(bundle),'files':registered},
           'code':{'git_head':'historical-head','files':{p.relative_to(repo).as_posix():digest(p) for p in package.glob('*.py')}}}
    bound['code']['files'].update({name:digest(repo/name) for name in module.REQUIRED_RUNTIME_FILES})
    monkeypatch.setattr(module,'REPO',repo)
    return module,repo,bundle,cfg,bound


@pytest.mark.parametrize('damage',['none','omit_model','move_bundle','rebless_model','shrink_code','manifest_changed'])
def test_bound_inventory_uses_registered_manifest_and_complete_code(identity_case,damage):
    module,repo,bundle,cfg,bound=identity_case
    if damage=='omit_model':bound['bundle']['files'].pop('models/model.bin')
    elif damage=='move_bundle':
        moved=repo/'other-bundle';shutil.copytree(bundle,moved);bound['bundle']['path']=str(moved)
    elif damage=='rebless_model':
        (bundle/'models/model.bin').write_bytes(b'tampered-model')
        # Preserve the frozen manifest; forge the self-reported inventory only.
        bound['bundle']['files']=dict(bound['bundle']['files'])
        bound['bundle']['files']['models/model.bin']=digest(bundle/'models/model.bin')
    elif damage=='shrink_code':bound['code']['files']={'irrelevant.py':digest(repo/'irrelevant.py')}
    elif damage=='manifest_changed':
        write_json(bundle/'configs/files.sha256.json',{'models/model.bin':digest(bundle/'models/model.bin')})
    if damage=='none':
        module._bound_inventory(bound,cfg)
    else:
        with pytest.raises(ValueError):
            module._bound_inventory(bound,cfg)


def test_failed_status_cannot_hide_last_booked_day_risk(case):
    root,cfg=case;a=root/'accounts/R0'
    before=audit_risk(a,root/'inputs',cfg)
    assert before['passed'] and before['actual_cap_breaches']==3
    status=json.loads((a/'status.json').read_text(encoding='utf-8'))
    status.update(status='failed',last_monitor_date=20240104,failed_date=20240105,
                  reason='synthetic claimed monitor failure',error_code='RISK_HISTORY')
    write_json(a/'status.json',status)
    for name in ('monitor','events'):
        p=a/(name+'.csv');frame=pd.read_csv(p);frame=frame[frame.date<20240105]
        frame.to_csv(p,index=False)
    for name,key in (('targets','signal_date'),('solver','date')):
        p=a/(name+'.jsonl');rows=[json.loads(v) for v in p.read_text(encoding='utf-8').splitlines()]
        p.write_text('\n'.join(json.dumps(v) for v in rows if v[key]<20240105)+'\n',encoding='utf-8')
    for folder,suffix in (('monitor-risk','.npz'),('risk','.npz'),('posttrade-risk','.npz'),
                          ('problems','.json'),('certificates','.json')):
        p=a/folder/('20240105'+suffix)
        if p.exists():p.unlink()
    seal(root)
    assert pd.read_csv(a/'ledger.csv').date.iloc[-1]==20240105
    result=audit_risk(a,root/'inputs',cfg)
    assert not result['passed'],result
    assert result['financial_constraints_always_satisfied'] is None
    assert not result['risk_coverage_complete']
    assert 'monitor calendar coverage' in result['errors'][0]


def test_complete_monitor_with_backend_failure_keeps_engineering_audit(case,tmp_path,monkeypatch):
    from cvar_portfolio.q5_multiasset import solver
    def backend_failure(*args,**kwargs):
        raise RuntimeError('synthetic backend unavailable')
    monkeypatch.setattr(solver.clarabel,'DefaultSolver',backend_failure)
    root,cfg,status=shock_run(case,tmp_path,'R2')
    assert status['status']=='failed' and status['error_code']=='NUMERICAL_FAILURE'
    assert status['last_ledger_date']==status['last_monitor_date']==20240102
    result=audit_risk(root/'accounts/R2',root/'inputs',cfg)
    assert result['passed'],result.get('errors')
    assert not result['execution_completed'] and result['risk_coverage_complete']
