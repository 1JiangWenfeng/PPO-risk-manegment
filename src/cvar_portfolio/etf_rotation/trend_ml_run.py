"""Frozen M0/M1 research entry; explicitly adapted T0/T1 execution slots."""
from pathlib import Path
import importlib.metadata
import platform
import polars as pl
import traceback
from decimal import Decimal
from ..etf.artifacts import atomic_json, read_json, sha256, fingerprint, contained
from . import trend_contract
from .trend_ml import load_config, load_data, augment_samples, fit_annual
from .multifactor_run import score_table
from .trend_features import build_trend_features
from .trend_targets import build_reference_targets
from .trend_accounts import run_accounts
from .trend_ml_audit import audit_ml_run
from .trend_ml_report import report
from .risk_policy import PriceHistory

ROOT = Path(__file__).resolve().parents[3]
DESIGN = 'docs/superpowers/specs/2026-11-20-etf-trend-ml-design.md'
SCRIPTS = ('scripts/run_etf_rotation_trend_ml.py','scripts/audit_etf_rotation_trend_ml.py')


def verify_sources(cfg, root):
    original=trend_contract.load_config(Path(root)/'configs/etf-rotation-rule-trend.json')
    if cfg['sources'] != original['sources']: raise ValueError('source_bindings_differ')
    return trend_contract.verify_sources(original, root)


def production_counts(frozen, cfg):
    days=frozen['days']; signals=frozen['schedule']
    if (len(days)!=cfg['expected_days'] or len(set(days))!=len(days)
        or len(signals)!=cfg['expected_signals'] or len({r['signal_date'] for r in signals})!=len(signals)):
        raise ValueError('production_counts: 727 days / 152 signals required')
    return dict(status='passed',days=len(days),signals=len(signals))


def quote_coverage(data, details):
    """Require every common candidate, and treasury, at signal and execution."""
    market={r['date']:r['quotes'] for r in data['frozen']['market']}
    checked=0
    for row in data['schedule'].to_dicts():
        day=row['signal_date']
        codes=set(details.filter((pl.col('date')==day)&pl.col('eligible'))['ts_code'])|{data['treasury']}
        for when in [day,row['execute_date']]:
            for code in codes:
                q=market.get(when.isoformat(),{}).get(code)
                if q is None or not Decimal(str(q['price'])).is_finite() or Decimal(str(q['price']))<=0:
                    raise ValueError(f'candidate_quote_coverage:{when}/{code}')
                checked+=1
    return dict(status='passed',quotes_checked=checked)


def identity(config_path,cfg):
    files=[p for folder in ['etf_rotation','etf'] for p in (ROOT/'src/cvar_portfolio'/folder).glob('*.py')]
    files += [ROOT/p for p in SCRIPTS]
    return dict(version=cfg['version'],config_sha256=fingerprint(cfg),design_sha256=sha256(ROOT/DESIGN),
        implementation={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)},
        sources={k:sha256(contained(ROOT,v['path'])/'manifest.json') for k,v in cfg['sources'].items()},
        environment=dict(python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ['numpy','polars','scipy','matplotlib','pandas','joblib','lightgbm']}))


def verify_freeze(frozen,current):
    if (frozen.get('status')!='preflight_passed' or frozen.get('identity_sha256')!=fingerprint(frozen.get('identity',{}))
        or frozen.get('identity')!=current):
        raise ValueError('freeze_identity_changed')


def _new_output(out):
    out=Path(out).resolve(); parent=(ROOT/'artifacts/etf-industry-rotation').resolve()
    if not parent.is_relative_to(ROOT.resolve()) or out==parent or not out.is_relative_to(parent) or out.exists():
        raise ValueError('new_isolated_output required')
    out.mkdir(parents=True)
    return out


def required_outputs(out):
    shared = ['config.json','progress.log','source-verification.json','trend-features.parquet',
        'samples-augmented.parquet','scores-ml.parquet','candidate-audit.json','allocation.parquet',
        'base-targets.json','vol-targets.json','vol-decisions.json','budgets.json','independent-audit.json',
        'metrics.parquet','comparison.csv','paired-bootstrap.json','summary.json','report.md']
    shared += [name+'.'+ext for name in ['comparison','exposure','risk'] for ext in ['png','svg']]
    for arm in ['T0','T1']:
        dest=out/(arm+'__cost_0.0005')
        names=['status.json','account.json','audit-inputs.json','targets.json','metrics.parquet','audit.json']
        if arm=='T1': names += ['decisions.json','states.json','risk-contracts.json','risk-audit.json']
        if any(not (dest/name).is_file() for name in names): raise ValueError('required_account_outputs:'+arm)
        if read_json(dest/'status.json').get('status')!='completed': raise ValueError('account_not_completed:'+arm)
        if arm=='T1' and not list(dest.glob('risk-*.npz')): raise ValueError('missing_risk_scenarios')
    training = out/'training'
    names = ['fits.json','forward-predictions.parquet'] + [f'{kind}-{year}.{ext}' for year in [2021,2022,2023] for kind,ext in [('lightgbm','joblib'),('train','parquet'),('predict','parquet'),('weights','parquet')]]
    if any(not (training/name).is_file() for name in names): raise ValueError('required_training_outputs')
    if any(not (out/name).is_file() for name in shared): raise ValueError('required_outputs_missing')


def _outputs(out):
    return {p.relative_to(out).as_posix():sha256(p) for p in sorted(out.rglob('*')) if p.is_file() and p!=out/'manifest.json'}


def _save_failure(out, state, original):
    """Keep the initiating error and every readable hash despite secondary failures."""
    errors=[]; hashes={}
    try:
        for p in sorted(out.rglob('*')):
            if p==out/'manifest.json': continue
            try:
                if p.is_file(): hashes[p.relative_to(out).as_posix()]=sha256(p)
            except Exception as exc:
                errors.append(f'hash {p.relative_to(out).as_posix()}: {exc}')
    except Exception as exc:
        errors.append(f'output enumeration: {exc}')
    state.update(outputs=hashes, evidence_errors=errors)
    try:
        atomic_json(out/'manifest.json',state)
    except Exception as exc:
        errors.append(f'failed manifest persistence: {exc}')
        # A separately named failure record can survive a manifest-specific error.
        try:
            atomic_json(out/'failure.json',state)
        except Exception as fallback:
            errors.append(f'failure record persistence: {fallback}')
    for error in errors: original.add_note(error)


def _entry(config_path,out,freeze_path=None):
    out=_new_output(out)
    state=dict(status='running',stage='initializing',arm=None,mode='local_research_unverified',data_certified=False,promotion_allowed=False,completed_accounts=0,completed_fits=0)
    def progress(stage,arm=None,completed_accounts=None):
        state.update(stage=stage,arm=arm)
        if completed_accounts is not None: state['completed_accounts']=completed_accounts
        with (out/'progress.log').open('a',encoding='utf-8') as stream:
            stream.write(f'{stage} arm={arm} completed_accounts={state["completed_accounts"]} completed_fits={state["completed_fits"]}\n')
        atomic_json(out/'manifest.json',state)
    try:
        atomic_json(out/'manifest.json',state)
        progress('config')
        cfg=load_config(Path(config_path)); atomic_json(out/'config.json',cfg)
        current=identity(Path(config_path),cfg)
        state.update(identity=current,identity_sha256=fingerprint(current),execution_slots=cfg['execution_slots'])
        if freeze_path is not None: verify_freeze(read_json(freeze_path),current)
        progress('source_verification')
        sources=verify_sources(cfg,ROOT)
        source_counts={k:dict(completed_accounts=v.get('completed_accounts'),outputs=len(v['outputs'])) for k,v in sources.items()}
        expected={'source':6,'scores':6,'risk':10,'b4':2,'b6':2}
        if any(source_counts[k]['completed_accounts']!=n for k,n in expected.items()): raise ValueError('source_account_counts')
        atomic_json(out/'source-verification.json',dict(status='passed',sources=source_counts))
        data=load_data(cfg,ROOT); counts=production_counts(data['frozen'],cfg)
        progress('features_candidates')
        features=build_trend_features(data['returns'],data['calendar'])
        samples=augment_samples(data['samples'],features)
        details=samples.filter(pl.col('execute_date').dt.year().is_in(cfg['prediction_years'])).select(pl.col('signal_date').alias('date'),'ts_code').with_columns(pl.lit(True).alias('eligible'))
        candidates=dict(original_rows=data['samples'].height,augmented_rows=samples.height,original_columns_unchanged=samples.select(data['samples'].columns).equals(data['samples']))
        coverage=quote_coverage(data,details)
        account_cfg=dict(cfg,arms=['T0','T1'])
        if freeze_path is None:
            snapshot=dict(status='preflight_passed',identity=current,identity_sha256=fingerprint(current))
            atomic_json(out/'freeze.json',snapshot)
            atomic_json(out/'preflight.json',dict(snapshot,production_counts=counts,quote_coverage=coverage,candidate_audit=candidates))
            final_status='preflight_passed'
        else:
            progress('training')
            predictions,fits=fit_annual(samples,cfg,out/'training')
            state['completed_fits']=len(fits)
            if len(fits)!=3: raise ValueError('three_fits_required')
            scores=score_table(data['base_scores'],predictions,'lightgbm')
            progress('targets')
            history=PriceHistory(data['prices'],data['calendar']['trade_date'].sort().to_list())
            raw,sized,allocation,vol=build_reference_targets(scores,data['eligible'],data['schedule'],history,data['treasury'],account_cfg)
            for name,table in [('trend-features',features),('samples-augmented',samples),('scores-ml',scores),('allocation',allocation)]: table.write_parquet(out/(name+'.parquet'))
            for name,targets in [('base-targets',raw),('vol-targets',sized)]: atomic_json(out/(name+'.json'),[dict(signal_date=d,weights=w) for d,w in sorted(targets.items())])
            atomic_json(out/'candidate-audit.json',candidates); atomic_json(out/'vol-decisions.json',vol)
            atomic_json(out/'budgets.json',data['budgets'])
            accounts=run_accounts(out,account_cfg,sized,history,data['treasury'],data['budgets'],data['frozen'],progress=progress)
            if accounts['completed_accounts']!=2: raise ValueError('incomplete_accounts')
            progress('independent_audit',completed_accounts=2)
            audit=audit_ml_run(out,cfg,ROOT); audit['production_counts']=counts
            if audit['status']!='passed': raise ValueError('independent_audit_failed')
            atomic_json(out/'independent-audit.json',audit)
            progress('report'); report(out,cfg,data['roots'])
            required_outputs(out)
            final_status='completed'
        # No completed state is visible until both hashing and the atomic seal pass.
        progress('sealing')
        sealed=dict(state,status=final_status,stage=final_status,outputs=_outputs(out))
        atomic_json(out/'manifest.json',sealed)
        state=sealed
    except Exception as exc:
        state['completed_fits']=sum(all((out/'training'/f'{kind}-{year}.{ext}').is_file() for kind,ext in [('lightgbm','joblib'),('train','parquet'),('predict','parquet'),('weights','parquet')]) for year in [2021,2022,2023])
        state.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        _save_failure(out,state,exc)
        raise
    return state


def preflight(config_path: Path,out: Path)->dict:
    return _entry(config_path,out)


def run(config_path: Path,out: Path,freeze_path: Path)->dict:
    if freeze_path is None: raise ValueError('freeze required')
    return _entry(config_path,out,freeze_path)


def audit_completed(out: Path)->dict:
    """Read-only post-seal validation; never rewrite the completed directory."""
    out=Path(out).resolve(); manifest=read_json(out/'manifest.json')
    if manifest.get('status')!='completed' or manifest.get('completed_accounts')!=2 or manifest.get('completed_fits')!=3:
        raise ValueError('completed_manifest_required')
    if manifest.get('outputs')!=_outputs(out): raise ValueError('outputs_changed')
    required_outputs(out)
    cfg=load_config(out/'config.json'); current=identity(out/'config.json',cfg)
    if manifest.get('execution_slots')!=cfg['execution_slots']: raise ValueError('execution_mapping_changed')
    if current!=manifest['identity'] or fingerprint(current)!=manifest['identity_sha256']: raise ValueError('identity_changed')
    counts=production_counts(read_json(out/'T0__cost_0.0005/audit-inputs.json'),cfg)
    production_counts(read_json(out/'T1__cost_0.0005/audit-inputs.json'),cfg)
    result=audit_ml_run(out,cfg,ROOT); result['production_counts']=counts
    return result
