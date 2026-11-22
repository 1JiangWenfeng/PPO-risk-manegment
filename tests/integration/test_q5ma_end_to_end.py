"""长历史合成工程验收；不读取真实行情或运行冻结模型推理。"""
from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset import pipeline as p
from cvar_portfolio.q5_multiasset.regime import build_states
from cvar_portfolio.q5_multiasset.signals import build_signals
from cvar_portfolio.q5_multiasset.calibration import calibrate
from cvar_portfolio.q5_multiasset.certificate_storage import CertificateReader, write_certificate


def logical_certificate(path):
    account=path.parent.parent
    rows=[json.loads(s) for s in (account/'solver.jsonl').read_text(encoding='utf-8').splitlines()]
    row=next(r for r in rows if r['certificate_ref']==path.relative_to(account).as_posix())
    return CertificateReader(account).read(row['certificate_ref'],row)


@pytest.fixture(scope='session')
def synthetic_run(tmp_path_factory):
    if not hasattr(tmp_path_factory, '_t11_run'):
        root=make_run(tmp_path_factory.mktemp('t11-eight'))
        checks=p._audit_all(root,p.read_json(root/'config.json'),persist=True)
        assert checks['inputs']['passed'],checks['inputs']
        for kind in ('accounts','risk'):
            for arm,result in checks[kind].items():
                assert result['passed'],(kind,arm,result)
        report=p._atomic_report(root,root)
        assert set(report['complete_accounts'])==set(p.ARMS),report
        assert set(report['outputs'])==p.REPORT_FILES
        tmp_path_factory._t11_run=root
    return tmp_path_factory._t11_run


def test_eight_accounts_disk_audits_and_report(synthetic_run):
    root=synthetic_run
    assert p.read_json(root/'metrics.json')['evidence_kind']=='synthetic_engineering'
    assert all((root/name).is_file() for name in p.REPORT_FILES)
    for arm in p.ARMS:
        assert p.read_json(root/'audits/accounts'/f'{arm}.json')['execution_completed']
        assert p.read_json(root/'audits/risk'/f'{arm}.json')['risk_coverage_complete']
    checks=dict(inputs=p.read_json(root/'audits/inputs.json'))
    with pytest.raises(ValueError,match='bound research'):
        p._completion_checks(root,p.read_json(Path('configs/q5-stock-bond-gold.json')),checks)
    p.load_reference(BUNDLE)  # verifies the external bundle remains unchanged


BUNDLE = Path('artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble')
CUTOFF = 20240117
STOCKS = tuple(f'{i:06d}.SZ' for i in range(1, 21))
CODES = STOCKS + ('510300.SH', '511010.SH', '518880.SH', 'CBA00621')


def fixture_inputs(variant='original', end='2024-01-19', locked_until=20240109, shock='none'):
    """固定日历与确定性分数；只扰动截点后的价格/分数。"""
    ds = pd.bdate_range('2019-01-01', end).strftime('%Y%m%d').astype(int).to_numpy()
    rng = np.random.default_rng(71)
    returns = rng.normal(.0002, np.r_[np.full(20, .012), .01, .001, .013, .0012], (len(ds), 24))
    # Two distinct shocks: gold and treasury can both exceed the frozen budget.
    if shock != 'none':
        returns[ds == 20240110, 22] = -.18 if shock == 'severe' else -.09
        returns[ds == 20240111, 21] = -.22 if shock == 'severe' else -.12
    # A next-close jump tests frozen units, while a held old basket cannot sell.
    returns[ds == 20240108, 16:20] = .08
    returns[np.isin(ds, [20240105, 20240108, 20240109, 20240110, 20240111, 20240112]), :4] = -.01
    prices = 100*np.cumprod(1+returns, axis=0)
    prices[ds < 20220104, 20:23] = np.nan
    if variant == 'perturbed':
        future = np.flatnonzero(ds > CUTOFF)
        prices[future] *= np.exp(np.arange(1, len(future)+1)[:, None] * np.linspace(-.3, .3, 24))
    elif variant == 'truncated':
        prices[ds > CUTOFF] = np.nan
    elif variant != 'original':
        raise ValueError(variant)
    flags = np.isfinite(prices)
    buys, sells = flags.copy(), flags.copy()
    restricted = (ds >= 20240105) & (ds <= locked_until)
    sells[restricted, :4] = False
    close = prices[:, :20].copy()
    high, low = close*1.01, close*.99
    high[restricted, :4] = low[restricted, :4] = close[restricted, :4]
    change = returns[:, :20]*100
    raw = dict(open=close.copy(), high=high, low=low, close=close, volume=np.full(close.shape,100.),
               amt=np.full(close.shape,1000.), pct_chg=change, direction=change)
    bits = np.zeros(close.shape, int); bits[restricted, :4] = 4
    risk = np.zeros(prices.shape, bool)
    for i in range(252, len(ds)):
        risk[i] = np.isfinite(prices[i-252:i+1]).all(axis=0)
    visible = ds <= CUTOFF if variant == 'truncated' else np.ones(len(ds), bool)
    rows = np.flatnonzero((np.arange(len(ds)) >= 240) & visible)
    # Current-price information enters scores; there is no fitted alpha model.
    scores = (np.log(close[rows]) - np.log(close[rows-1])).astype(np.float32)
    scores[:, :4] += 1.
    switched = ds[rows] >= 20240104
    scores[switched, :4] -= 101.; scores[switched, 16:20] += 100.
    erows = np.flatnonzero(ds >= 20220104)
    meta = dict(risk_eligible=risk, exclusion_reason=np.where(~flags,1,np.where(risk,0,2)),
        exclusion_reason_labels={0:'complete_history',1:'missing_current_price',2:'incomplete_contiguous_history'},
        calendar_audit=dict(schema_version='1.0',matched=True,deleted_observations=0,stock_observations=len(ds),
                            stock_history_start=int(ds[0]),end=int(ds[-1]),calendar_basis='synthetic_known_schedule'),
        instruments={c:dict(price_basis='synthetic',source_sha256='synthetic') for c in CODES},
        stock_quote_status=dict(codes=STOCKS,reason=bits,reason_bits={'4':'one_price_down'},**raw),
        etf_quote_status=dict(codes=CODES[20:23],dates=ds[erows],source_sha256='synthetic',available_at=[],price_basis=[],
            tradable=flags[erows,20:23],volume_lots=np.full((len(erows),3),100.),amount_cny=np.full((len(erows),3),1000.)))
    panel = p.MarketPanel(ds,CODES,('stock',)*20+('calibration','treasury','gold','treasury'),prices,buys,sells,meta)
    # HMM sees only visible prices; start-aligned final return stays unknown.
    visible_ds = ds[visible]; visible_prices = close[visible]
    forward = np.full(visible_prices.shape,np.nan); forward[:-1] = visible_prices[1:]/visible_prices[:-1]-1
    original = dict(dates=visible_ds,returns=forward,eligible=np.isfinite(visible_prices),returns_alignment='start')
    return panel, original, rows, scores


def calculate(variant='original', **fixture_options):
    reference = p.load_reference(BUNDLE)
    cfg = p.read_json(Path('configs/q5-stock-bond-gold.json'))
    panel, original, rows, scores = fixture_inputs(variant, **fixture_options)
    states, fits = build_states(reference, original)
    eligible = panel.metadata['risk_eligible'][rows, :20]
    ready = eligible.any(axis=1) & panel.metadata['risk_eligible'][rows,21:23].all(axis=1)
    blend = sum(weight*scores.astype(np.float64) for weight in (.375,.375,.25))
    signals = build_signals(reference,blend,rows,panel.dates,STOCKS,eligible,membership_ready=ready)
    budget, points = calibrate(panel,states,cfg,reference)
    return reference,cfg,panel,original,rows,scores,states,fits,signals,budget,points


def make_run(root, *, arms=p.ARMS, allow_failed=False, **fixture_options):
    ref,cfg,panel,original,rows,scores,states,fits,signals,budget,points = calculate(**fixture_options)
    source=root/'synthetic-source.bin'; source.write_bytes(b'T11 deterministic synthetic fixture seed71')
    source_sha=p.sha256(source)
    # Source registration is test evidence, not a production configuration switch.
    registered=json.loads(json.dumps(cfg));registered['sources']={'fixture':dict(path=str(source),sha256=source_sha)}
    for descriptor in panel.metadata['instruments'].values():descriptor['source_sha256']=source_sha
    points.attrs['budget_evidence']['source_sha256']={'fixture':source_sha}
    cache=root/'alpha/frozen_alpha';cache.mkdir(parents=True)
    for name in ('LightGBM','XGBoost','MLP'):np.save(cache/(name+'.npy'),scores)
    p._atomic_json(cache/'manifest.json',dict(model_order=['LightGBM','XGBoost','MLP'],
                                          evidence_kind='deterministic_fixture_no_inference'))
    p._persist_shared(root,cfg,panel,original,signals,rows,states,fits,points,evidence_kind='synthetic_engineering')
    from cvar_portfolio.q5_multiasset.audit_inputs import REQUIRED_RUNTIME_FILES
    code={f.as_posix():p.sha256(f) for f in Path('src/cvar_portfolio/q5_multiasset').rglob('*.py')}
    code.update({name:p.sha256(Path(name)) for name in REQUIRED_RUNTIME_FILES})
    p._atomic_json(root/'config.json',registered)
    p._atomic_json(root/'source_manifest.json',dict(schema_version='1.0',config_sha256=p.fingerprint(registered),
        sources={'fixture':dict(path=str(source),sha256=source_sha,expected_sha256=source_sha)},
        bundle={'path':str(root),'files':{source.name:source_sha}},code=dict(git_head='synthetic',git_status='',files=code)))
    p._atomic_json(root/'environment.json',dict(synthetic=True,alpha='deterministic fixture',hmm='original real fit'))
    # Account producers consume the persisted contract, not the in-memory answers.
    panel,signals,states,budget=p._load_prepared(root)
    for arm in arms:
        result=p.run_account(arm,panel,signals,states,budget,cfg,root/'accounts'/arm,reference=ref)
        if not allow_failed:assert result['status']=='completed',(arm,result)
    p._snapshot(root,pending=True)
    return root



def test_scenarios_and_original_hmm_are_real(synthetic_run):
    root=synthetic_run
    schema=p.read_json(root/'inputs/schema.json')
    assert len(schema['dates']) >= 900
    assert tuple(schema['stock_codes']) == STOCKS and tuple(schema['codes']) == CODES
    fits=pd.DataFrame(p.read_json(root/'hmm_fits.json'))
    assert len(fits)>20 and (fits.status=='ok').any()
    scores=pd.read_parquet(root/'inputs/scores.parquet')
    a=scores.loc[(scores.date==20240102)&(scores.q5_weight>0),'code']
    b=scores.loc[(scores.date==20240105)&(scores.q5_weight>0),'code']
    assert set(a)!=set(b) and len(a)==len(b)==4
    # Frozen held stock quantities survive blocked sells; later quotes release them.
    positions=pd.read_parquet(root/'accounts/B1/positions.parquet')
    old=positions.loc[positions.code.isin(STOCKS[:4])]
    before=old.loc[old.date==20240104,['code','units']].reset_index(drop=True)
    blocked=old.loc[old.date==20240108,['code','units']].reset_index(drop=True)
    pd.testing.assert_frame_equal(before,blocked,check_exact=True)
    assert not old.loc[old.date==20240115].shape[0]
    targets=[json.loads(s) for s in (root/'accounts/R2/targets.jsonl').read_text().splitlines()]
    assert any(row['is_weekly_signal'] for row in targets)
    # Strategy stock caps apply even though q itself is normalized to one.
    first=next(json.loads(s) for s in (root/'accounts/R0/targets.jsonl').read_text().splitlines())
    assert sum(first['q'].values())==1.
    problem=p.read_json(root/'accounts/R0/problems/20240102.json')['problem']
    assert problem['single_cap'] <= .05
    assert sum(w for c,w in first['execution_asset_weights'].items() if c in STOCKS) <= 4*.05
    fills=pd.read_csv(root/'accounts/B0/fills.csv',float_precision='round_trip')
    jump=fills.loc[(fills.date==20240108)&fills.code.isin(STOCKS[16:])]
    assert len(jump)==4 and (jump.filled_delta>0).all()
    old_targets=[json.loads(v) for v in (root/'accounts/B0/targets.jsonl').read_text().splitlines()]
    decision=next(v for v in old_targets if v['signal_date']==20240105)
    for fill in jump.itertuples():
        assert fill.price/decision['signal_prices'][fill.code] == pytest.approx(1.08,abs=1e-14)
        assert fill.requested_delta == decision['frozen_order']['delta'][fill.code]
        assert 0 < fill.filled_delta < fill.requested_delta
        assert fill.reason=='cash_shortfall'


@pytest.mark.parametrize('damage',['quantity','missing_risk','failed_execution'])
def test_resealed_disk_damage_cannot_become_success(synthetic_run,tmp_path,damage):
    root=tmp_path/damage;shutil.copytree(synthetic_run,root)
    account=root/'accounts/R2'
    if damage=='quantity':
        path=account/'positions.parquet';frame=pd.read_parquet(path)
        frame.loc[0,'units']+=1.;frame.to_parquet(path,index=False)
    elif damage=='missing_risk':
        (account/'monitor-risk/20240110.npz').unlink()
    else:
        status=p.read_json(account/'status.json');status.update(status='failed',reason='deliberate failure fixture')
        p._atomic_json(account/'status.json',status)
    p._snapshot(root,pending=True)  # recompute envelope hashes, keep semantic damage
    cfg=p.read_json(root/'config.json')
    checks={'inputs':p.audit_inputs(root),'accounts':{'R2':p.audit_account(account,root/'inputs',cfg)},
            'risk':{'R2':p.audit_risk(account,root/'inputs',cfg)}}
    p._atomic_json(root/'audits/inputs.json',checks['inputs'])
    for kind in ('accounts','risk'):
        p._atomic_json(root/'audits'/kind/'R2.json',checks[kind]['R2'])
    if damage=='quantity':assert not checks['accounts']['R2']['passed']
    elif damage=='missing_risk':
        assert checks['risk']['R2'].get('risk_coverage_complete') is not True
    else:assert checks['accounts']['R2'].get('execution_completed') is not True
    from cvar_portfolio.q5_multiasset.report import build_report
    report=build_report(root,tmp_path/'report')
    assert 'R2' not in report['complete_accounts']
    metrics=p.read_json(tmp_path/'report/metrics.json')
    assert metrics['accounts']['R2']['comparison_eligible'] is False


@pytest.mark.parametrize('arm,options,error,date',[
    ('B1',{'locked_until':20240112,'shock':'severe'},'CASH_INFEASIBLE',20240112),
    ('R1',{'end':'2024-01-26','shock':'severe'},'NUMERICAL_FAILURE',20240126),
])
def test_pressure_paths_fail_safely_without_budget_relaxation(tmp_path,arm,options,error,date):
    root=tmp_path/'pressure';root.mkdir()
    make_run(root,arms=(arm,),allow_failed=True,**options)
    account=root/'accounts'/arm
    status=p.read_json(account/'status.json')
    assert status['status']=='failed' and status['error_code']==error and status['failed_date']==date
    if arm=='R1':assert status['reason']=='minimum cash not verified'
    from cvar_portfolio.q5_multiasset.audit_inputs import audit_inputs
    from cvar_portfolio.q5_multiasset.audit_accounts import audit_account
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    from cvar_portfolio.q5_multiasset.evaluation import paired_intervals
    cfg=p.read_json(root/'config.json')
    input_result=audit_inputs(root);assert input_result['passed'],input_result
    ledger_audit=audit_account(account,root/'inputs',cfg)
    assert ledger_audit['passed'],ledger_audit
    assert ledger_audit['execution_completed'] is False
    risk_audit=audit_risk(account,root/'inputs',cfg)
    assert risk_audit['passed'],risk_audit
    assert risk_audit['execution_completed'] is False
    certificate=logical_certificate(account/f'certificates/{date}.json')
    assert certificate['status']==error
    ledger=pd.read_csv(account/'ledger.csv',float_precision='round_trip')
    ledger.attrs=dict(status=status['status'],execution_completed=False,
        risk_coverage_complete=risk_audit['risk_coverage_complete'],audit_passed=True,
        expected_dates=ledger.date.tolist(),evidence_kind='synthetic_engineering')
    with pytest.raises(ValueError,match='complete'):
        paired_intervals(ledger,ledger,cfg)
    assert p.read_json(root/'calibration/budget.json')['multiplier']==1.
    assert cfg['risk_tolerance']==2e-6 and cfg['cash_tolerance']==1e-8
    if arm=='R1':
        # Even jointly resealed certificate/journal evidence must not be trusted.
        forged=tmp_path/'forged-residual';shutil.copytree(root,forged)
        certificate_path=forged/'accounts/R1/certificates/20240119.json'
        record=logical_certificate(certificate_path)
        solve=next(s for s in record['solves'] if s['phase']=='deviation')
        solve['attempts'][0]['validation']['stationarity']+=1e-7
        certificate_path.unlink();certificate_path.with_suffix('.bin').unlink()
        digest=write_certificate(certificate_path,record)
        journal=forged/'accounts/R1/solver.jsonl'
        records=[json.loads(s) for s in journal.read_text(encoding='utf-8').splitlines()]
        next(r for r in records if r['date']==20240119)['certificate_sha256']=digest
        journal.write_text('\n'.join(json.dumps(r) for r in records)+'\n',encoding='utf-8')
        p._snapshot(forged,pending=True)
        verdict=audit_risk(forged/'accounts/R1',forged/'inputs',cfg)
        assert not verdict['passed']
        assert any('independent KKT stationarity' in e for e in verdict['errors']),verdict



def test_large_etf_shocks_keep_breaches_and_rejected_daily_correction(tmp_path):
    root=tmp_path/'large-shocks';root.mkdir()
    make_run(root,arms=('T','G','R1','R2'),allow_failed=True,shock='large')
    from cvar_portfolio.q5_multiasset.audit_inputs import audit_inputs
    from cvar_portfolio.q5_multiasset.audit_accounts import audit_account
    from cvar_portfolio.q5_multiasset.audit_risk import audit_risk
    cfg=p.read_json(root/'config.json')
    budget=p.read_json(root/'calibration/budget.json')['budget']
    result=audit_inputs(root);assert result['passed'],result
    for arm in ('T','G','R1','R2'):
        account=root/'accounts'/arm
        for auditor in (audit_account,audit_risk):
            result=auditor(account,root/'inputs',cfg);assert result['passed'],(arm,result)
        monitor=pd.read_csv(account/'monitor.csv')
        assert monitor.current_cvar.max()>budget
        status=p.read_json(account/'status.json')
        if arm!='R2':assert status['status']=='completed'
        else:
            assert status['status']=='failed' and status['failed_date']==20240117
            assert status['reason']=='minimum cash not verified'
            assert (monitor.current_excess>cfg['risk_tolerance']).any()
            assert monitor.iloc[-1].outcome=='decision_failed'
            assert (account/'certificates/20240117.json').is_file()
            targets=[json.loads(s) for s in (account/'targets.jsonl').read_text().splitlines()]
            assert any(not t['is_weekly_signal'] and not t['is_initial_signal'] for t in targets)


def test_persisted_float32_scores_use_float64_blending(synthetic_run):
    scores=pd.read_parquet(synthetic_run/'inputs/scores.parquet')
    names=('LightGBM','XGBoost','MLP');weights=(.375,.375,.25)
    assert all(scores[n].dtype==np.dtype('float32') for n in names)
    raw=sum(w*scores[n].to_numpy(dtype=np.float64) for n,w in zip(names,weights))
    wrong=np.zeros(len(scores),dtype=np.float64)
    for n,w in zip(names,weights):wrong += w*scores[n].to_numpy()
    assert np.max(np.abs(wrong.astype(float)-raw))>1e-7
    np.testing.assert_array_equal(scores.raw_score.to_numpy(),raw)
    result=p.audit_inputs(synthetic_run)
    assert result['passed'],result
