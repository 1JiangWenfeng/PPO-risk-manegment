"""Frozen C1 entry; original scores, zero fits, two explicit G execution slots."""
from pathlib import Path
from datetime import date
import ast
import importlib.metadata
import platform
import polars as pl
import traceback
from ..etf.artifacts import atomic_json, read_json, sha256, fingerprint, contained
from .cluster import load_config, load_inputs, build_cluster_selection
from .trend_ml_run import verify_sources, production_counts, quote_coverage
from .trend_run import verify_freeze, _outputs, _save_failure
from .trend_targets import build_reference_targets
from .trend_accounts import run_accounts
from .cluster_audit import audit_cluster_run
from .cluster_report import report
from .risk_policy import PriceHistory

ROOT = Path(__file__).resolve().parents[3]
DESIGN = 'docs/superpowers/specs/2026-11-20-etf-cluster-design.md'
SCRIPTS = ('scripts/run_etf_rotation_cluster.py','scripts/audit_etf_rotation_cluster.py')


DEPENDENCIES = (
    'src/cvar_portfolio/etf_rotation/cluster.py',
    'src/cvar_portfolio/etf_rotation/cluster_run.py',
    'src/cvar_portfolio/etf_rotation/cluster_audit.py',
    'src/cvar_portfolio/etf_rotation/cluster_report.py',
    'src/cvar_portfolio/etf_rotation/trend_contract.py',
    'src/cvar_portfolio/etf_rotation/trend_run.py',
    'src/cvar_portfolio/etf_rotation/trend_ml_run.py',
    'src/cvar_portfolio/etf_rotation/trend_targets.py',
    'src/cvar_portfolio/etf_rotation/trend_accounts.py',
    'src/cvar_portfolio/etf_rotation/trend_audit.py',
    'src/cvar_portfolio/etf_rotation/trend_report.py',
    'scripts/run_etf_rotation_cluster.py', 'scripts/audit_etf_rotation_cluster.py',
)

def identity(config_path,cfg):
    # Concrete source manifest dependencies plus explicit new imports; no future globs.
    paths=set(DEPENDENCIES)
    for spec in cfg['sources'].values():
        source=read_json(contained(ROOT,spec['path'])/'manifest.json')
        paths.update(source.get('implementation',source.get('identity',{}).get('implementation',{})))
    files=set(contained(ROOT,name) for name in paths)
    # Resolve only concrete local imports, including transitive pure utilities.
    pending=list(files)
    while pending:
        path=pending.pop()
        if path.suffix!='.py': continue
        relative=path.relative_to(ROOT).parts
        package=list(relative[1:-1]) if relative[0]=='src' else []
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            modules=[]
            if isinstance(node,ast.ImportFrom):
                base=package[:len(package)-node.level+1] if node.level else []
                parts=base+(node.module.split('.') if node.module else [])
                modules=[parts]+[parts+[item.name] for item in node.names]
            elif isinstance(node,ast.Import): modules=[item.name.split('.') for item in node.names]
            for parts in modules:
                if not parts or parts[0]!='cvar_portfolio': continue
                candidates=[ROOT/'src'/Path(*parts).with_suffix('.py'),ROOT/'src'/Path(*parts)/'__init__.py']
                candidates += [ROOT/'src'/Path(*parts[:i])/'__init__.py' for i in range(1,len(parts))]
                for candidate in candidates:
                    if candidate.is_file() and candidate not in files: files.add(candidate); pending.append(candidate)
    return dict(version=cfg['version'],config_sha256=fingerprint(cfg),design_sha256=sha256(ROOT/DESIGN),
        implementation={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(files)},
        sources={k:sha256(contained(ROOT,v['path'])/'manifest.json') for k,v in cfg['sources'].items()},
        environment=dict(python=platform.python_version(),packages={p:importlib.metadata.version(p) for p in ['numpy','polars','scipy','matplotlib','pandas','joblib','lightgbm']}))


def _new_output(out):
    out=Path(out).resolve(); parent=(ROOT/'artifacts/etf-industry-rotation').resolve()
    if not parent.is_relative_to(ROOT.resolve()) or out==parent or not out.is_relative_to(parent) or out.exists():
        raise ValueError('new_isolated_output required')
    out.mkdir(parents=True)
    return out


def required_outputs(out):
    shared = ['config.json','progress.log','source-verification.json','scores-cluster.parquet',
        'cluster-evidence.json','allocation.parquet',
        'base-targets.json','vol-targets.json','vol-decisions.json','budgets.json','independent-audit.json',
        'metrics.parquet','comparison.csv','paired-bootstrap.json','summary.json','report.md']
    shared += [name+'.'+ext for name in ['comparison','exposure','risk'] for ext in ['png','svg']]
    for arm in ['T0','T1']:
        dest=out/(arm+'__cost_0.0005')
        names=['status.json','account.json','audit-inputs.json','targets.json','metrics.parquet','audit.json']
        if arm=='T1': names += ['decisions.json','states.json','risk-contracts.json','risk-audit.json']
        if any(not (dest/name).is_file() for name in names): raise ValueError('required_account_outputs:'+arm)
        status=read_json(dest/'status.json')
        if status.get('status')!='completed' or status.get('arm')!=arm or status.get('account_id')!=dest.name: raise ValueError('account_not_completed_or_identity:'+arm)
        if arm=='T1' and not list(dest.glob('risk-*.npz')): raise ValueError('missing_risk_scenarios')
    if any(not (out/name).is_file() for name in shared): raise ValueError('required_outputs_missing')


def _entry(config_path,out,freeze_path=None):
    out=_new_output(out)
    state=dict(status='running',stage='initializing',arm=None,mode='local_research_unverified',data_certified=False,promotion_allowed=False,completed_accounts=0,completed_fits=0)
    def progress(stage,arm=None,completed_accounts=None):
        state.update(stage=stage,arm=arm)
        if completed_accounts is not None: state['completed_accounts']=completed_accounts
        with (out/'progress.log').open('a',encoding='utf-8') as stream:
            stream.write(f'{stage} arm={arm} completed_accounts={state["completed_accounts"]} completed_fits=0\n')
        atomic_json(out/'manifest.json',state)
    try:
        atomic_json(out/'manifest.json',state)
        progress('config')
        cfg=load_config(Path(config_path)); atomic_json(out/'config.json',cfg)
        current=identity(Path(config_path),cfg)
        state.update(identity=current,identity_sha256=fingerprint(current),execution_slots=cfg['internal_arms'])
        if freeze_path is not None: verify_freeze(read_json(freeze_path),current)
        progress('source_verification')
        sources=verify_sources(cfg,ROOT)
        source_counts={k:dict(completed_accounts=v.get('completed_accounts'),outputs=len(v['outputs'])) for k,v in sources.items()}
        expected={'source':6,'scores':6,'risk':10,'b4':2,'b6':2}
        if any(source_counts[k]['completed_accounts']!=n for k,n in expected.items()): raise ValueError('source_account_counts')
        atomic_json(out/'source-verification.json',dict(status='passed',sources=source_counts))
        data=load_inputs(cfg,ROOT); counts=production_counts(data['frozen'],cfg)
        progress('cluster_selection')
        scores,evidence=build_cluster_selection(data,cfg)
        details=pl.DataFrame([dict(date=date.fromisoformat(s['signal_date']),ts_code=c['ts_code'],eligible=True) for s in evidence['signals'] for c in s['candidates']],schema={'date':pl.Date,'ts_code':pl.String,'eligible':pl.Boolean})
        coverage=quote_coverage(data,details)
        account_cfg=dict(cfg,arms=['T0','T1'])
        if freeze_path is None:
            snapshot=dict(status='preflight_passed',identity=current,identity_sha256=fingerprint(current))
            atomic_json(out/'freeze.json',snapshot)
            atomic_json(out/'preflight.json',dict(snapshot,production_counts=counts,quote_coverage=coverage,cluster_signals=len(evidence["signals"])))
            final_status='preflight_passed'
        else:
            progress('targets')
            history=PriceHistory(data['prices'],data['calendar']['trade_date'].sort().to_list())
            raw,sized,allocation,vol=build_reference_targets(scores,data['eligible'],data['schedule'],history,data['treasury'],account_cfg)
            scores.write_parquet(out/'scores-cluster.parquet'); allocation.write_parquet(out/'allocation.parquet')
            for name,targets in [('base-targets',raw),('vol-targets',sized)]: atomic_json(out/(name+'.json'),[dict(signal_date=d,weights=w) for d,w in sorted(targets.items())])
            atomic_json(out/'cluster-evidence.json',evidence); atomic_json(out/'vol-decisions.json',vol)
            atomic_json(out/'budgets.json',data['budgets'])
            accounts=run_accounts(out,account_cfg,sized,history,data['treasury'],data['budgets'],data['frozen'],progress=progress)
            if accounts['completed_accounts']!=2: raise ValueError('incomplete_accounts')
            progress('independent_audit',completed_accounts=2)
            audit=audit_cluster_run(out,cfg,ROOT); audit['production_counts']=counts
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
    if (manifest.get('status')!='completed' or type(manifest.get('completed_accounts')) is not int
        or manifest.get('completed_accounts')!=2 or type(manifest.get('completed_fits')) is not int or manifest.get('completed_fits')!=0):
        raise ValueError('completed_manifest_required')
    if manifest.get('execution_slots')!={'T0':'G0','T1':'G1'}: raise ValueError('execution_mapping_changed')
    if manifest.get('outputs')!=_outputs(out): raise ValueError('outputs_changed')
    required_outputs(out)
    cfg=load_config(out/'config.json'); current=identity(out/'config.json',cfg)
    if current!=manifest['identity'] or fingerprint(current)!=manifest['identity_sha256']: raise ValueError('identity_changed')
    counts=production_counts(read_json(out/'T0__cost_0.0005/audit-inputs.json'),cfg)
    production_counts(read_json(out/'T1__cost_0.0005/audit-inputs.json'),cfg)
    result=audit_cluster_run(out,cfg,ROOT); result['production_counts']=counts
    return result
