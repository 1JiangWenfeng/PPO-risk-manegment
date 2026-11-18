"""Frozen, content-bound stage orchestration. Synthetic outputs are demonstrations.

Every attempt is retained. Only verified completed attempts can be resumed;
failed accounts retain their partial ledger and never become metric caches.
"""
from datetime import date
from decimal import Decimal, ROUND_DOWN
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import polars as pl
from ..etf.artifacts import atomic_json, contained, fingerprint, sha256, validate_manifest
from . import data
from .account import simulate_rotation
from .allocation import build_targets
from .audit import audit_run
from .evidence import check_admission, day, time, evidence_at, payload
from .evaluation import evaluate_account
from .protocol import load_protocol, validate_protocol
from .schedule import weekly_schedule, scope_dates, select_treasury, _versions, EvidenceMissing
from .signals import industry_returns, score_industries
from .synthetic import synthetic_inputs
from .universe import eligibility

ROOT=Path(__file__).resolve().parents[3]
STAGES=('admit','signals','backtest','audit','freeze','report')
DESIGN=ROOT/'docs/superpowers/specs/2026-11-18-etf-industry-rotation-design.md'


def protocol_hash(config):
    # Must match T02 validate_read_freeze, including default ASCII escaping.
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def implementation_hashes():
    files=list((ROOT/'src/cvar_portfolio/etf_rotation').glob('*.py'))
    files += list((ROOT/'src/cvar_portfolio/etf').glob('*.py'))
    files += [ROOT/'scripts/run_etf_industry_rotation.py', ROOT/'scripts/report_etf_industry_rotation.py',DESIGN]
    return {str(p.relative_to(ROOT)):sha256(p) for p in sorted(files) if p.is_file()}


def dependency_versions():
    return dict(python=platform.python_version(),**{k:importlib.metadata.version(k) for k in ('numpy','polars','matplotlib')})


def stage_identity(stage,mode,config_hash,input_hashes,implementation):
    return fingerprint(dict(stage=stage,mode=mode,config=config_hash,inputs=input_hashes,implementation=implementation))


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _calendar(rows):
    extra={k:pl.String if k=='revision_id' else pl.Date for k in ('revision_id','coverage_start','coverage_end') if rows and k in rows[0]}
    schema=dict(data.CALENDAR_SCHEMA,**extra)
    return pl.DataFrame([{k:time(r[k]) if k=='known_at' else day(r[k]) if dtype==pl.Date else r[k] for k,dtype in schema.items()} for r in rows],schema=schema)


def causal_calendar(calendar, end=None):
    """Daily open sequence selected at each day's cutoff, retaining full snapshots elsewhere."""
    _,versions=_versions(calendar)
    if not versions: return pl.DataFrame(schema=data.CALENDAR_SCHEMA)
    lo=min(v[1] for v in versions); hi=max(v[2] for v in versions)
    if end is not None: hi=min(hi,end)
    days=scope_dates(calendar,'development',{'development':[str(lo),str(hi)]})
    rows=[]
    for d in days:
        cutoff=time(f'{d}T18:00:00+08:00')
        available=[v for v in versions if v[0] is None or v[0]<=cutoff]
        chosen=max(available,key=lambda v:v[0]) if versions[0][0] is not None else available[0]
        rows.append(next({k:r[k] for k in data.CALENDAR_SCHEMA} for r in chosen[3] if r['trade_date']==d))
    return pl.DataFrame(rows,schema=data.CALENDAR_SCHEMA)


def _market(panel,evidence=None,days=None):
    """Accounting vocabulary boundary: industry -> equity, preserving point-time group."""
    market={}
    for r in panel.to_dicts():
        p=r['unit_price']; valid=p is not None and p>0
        market.setdefault(r['trade_date'],{})[r['ts_code']]=dict(price=Decimal(str(p)) if p is not None else None,
            observed=r['observed'],valid=valid,tradable=r['tradable'],
            asset_type='equity' if r['asset_type']=='industry' else r['asset_type'],group_id=r['group_id'])
    # Classification and termination can become known on a missing-quote day.
    # Preserve that metadata without inventing an observed price or tradability.
    if evidence is not None:
        codes=sorted({r['ts_code'] for r in evidence if r['kind']=='identity' and r['ts_code']!='*'})
        for d in days or sorted(market):
            cutoff=time(f'{d}T18:00:00+08:00')
            for code in codes:
                identity=evidence_at(evidence,code,'identity',cutoff)
                group=evidence_at(evidence,code,'industry',cutoff)
                if identity is None: continue
                asset=payload(identity).get('asset_type')
                row=market.setdefault(d,{}).setdefault(code,dict(price=None,observed=False,valid=False,tradable=False))
                row.update(asset_type='equity' if asset=='industry' else asset,
                    group_id=payload(group).get('group_id') if group else None)
                terminated=evidence_at(evidence,code,'termination',cutoff)
                if terminated and payload(terminated).get('terminated') is True:
                    row.update(terminated_unsettled=True,tradable=False)
    return market


def _load(config,inputs,mode):
    if mode=='synthetic':
        result=synthetic_inputs(config)
        if inputs: raise ValueError('synthetic inputs cannot bind real external sources')
        return result
    evidence_path=inputs.get('evidence',ROOT/'configs/etf-industry-rotation.evidence.json')
    index=_json(evidence_path)
    if index.get('synthetic') or any(r.get('synthetic') for r in index.get('records',[])):
        raise ValueError('synthetic evidence forbidden in real mode')
    calendar=_calendar(index.get('calendar',[]))
    records=index.get('records',[])
    if not records or not calendar.height:
        return dict(blocked=True,gaps=index.get('gaps',[]))
    phase=mode; daily=causal_calendar(calendar,day(config[phase][1]))
    if sha256(ROOT/config['source_manifest'])!=config['source_manifest_sha256']:
        raise ValueError('source manifest hash mismatch')
    # Admission metadata must be present before any raw price parser is called.
    required=set(data.REQUIREMENTS)|{'calendar'}
    if not required <= {r['kind'] for r in records if r['status']=='verified'}:
        return dict(blocked=True,gaps=['incomplete evidence kinds'])
    quotes=data.read_quotes(Path(config['source_root']),ROOT/config['source_manifest'],day(config['warmup_start']),day(config[phase][1]))
    panel,exclusions=data.admit_panel(quotes,records,daily,config)
    full_daily=causal_calendar(calendar)
    days=full_daily['trade_date'].to_list()
    return dict(panel=panel,evidence=records,calendar=calendar,market=_market(panel),
        next_date=dict(zip(days[:-1],days[1:])),exclusions=exclusions,synthetic=False)


def _binding_inputs(config,inputs,mode):
    paths={k:Path(v).resolve() for k,v in inputs.items()}
    for path in paths.values():
        if not path.is_file(): raise ValueError('bound input missing: '+str(path))
    if mode!='synthetic':
        paths.setdefault('evidence',ROOT/'configs/etf-industry-rotation.evidence.json')
        paths['source_manifest']=ROOT/config['source_manifest']
    return {k:dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),sha256=sha256(p) if p.is_file() else None) for k,p in sorted(paths.items())}


def verify_freeze(freeze: dict,config: dict,inputs: dict[str,Path]) -> None:
    validate_protocol(config)
    if freeze.get('status')!='frozen' or freeze.get('development_completed') is not True:
        raise ValueError('valid freeze required')
    if freeze.get('mode')!='development': raise ValueError('synthetic freeze forbidden')
    if freeze.get('versions')!=dependency_versions(): raise ValueError('freeze dependency versions mismatch')
    if freeze.get('method_selected_on_evaluation') is not False: raise ValueError('freeze selection disclosure missing')
    if freeze.get('protocol_sha256')!=protocol_hash(config): raise ValueError('freeze protocol mismatch')
    if freeze.get('implementation')!=implementation_hashes(): raise ValueError('freeze implementation mismatch')
    bindings=_binding_inputs(config,{k:v for k,v in inputs.items() if k!='freeze'},'development')
    if freeze.get('inputs')!=bindings: raise ValueError('freeze input mismatch')
    if freeze.get('evidence_sha256')!=bindings['evidence']['sha256']: raise ValueError('freeze evidence mismatch')
    if freeze.get('final_is_blind') is not False or freeze.get('promotion_allowed') is not False:
        raise ValueError('freeze disclosure mismatch')
    with (ROOT/config['source_manifest']).open(encoding='utf-8-sig',newline='') as stream:
        inventory={r['path']:r['sha256'] for r in csv.DictReader(stream)}
    if inventory!=freeze.get('source_files'): raise ValueError('freeze source inventory mismatch')
    for name,digest in freeze.get('source_files',{}).items():
        p=contained(Path(config['source_root']),name)
        if sha256(p)!=digest: raise ValueError('freeze source bytes changed')
    if not freeze.get('source_files'): raise ValueError('freeze source files missing')
    for name,digest in freeze.get('files',{}).items():
        p=contained(ROOT/Path(freeze['artifact_root']),name)
        if sha256(p)!=digest: raise ValueError('freeze artifact mismatch')
    if not freeze.get('files') or not freeze.get('treasury',{}).get('code'):
        raise ValueError('freeze artifacts or treasury missing')
    treasury_files=[name for name in freeze['files'] if Path(name).name=='treasury.json']
    if len(treasury_files)!=1 or _json(contained(ROOT/Path(freeze['artifact_root']),treasury_files[0]))!=freeze['treasury']:
        raise ValueError('freeze treasury mismatch')


def _completed(root,stage):
    base=root/stage
    if not base.exists(): return None
    manifests=sorted(base.glob('attempt-*/manifest.json'))
    for p in reversed(manifests):
        value=_json(p)
        if value['status']=='completed':
            validate_manifest(root,value)
            return p,value
    return None


def _save_frame(path,frame):
    frame.write_parquet(path)


def run_stage(stage: str,config_path: Path,inputs: dict[str,Path],out: Path,mode: str) -> dict:
    if stage not in STAGES or mode not in ('synthetic','development','evaluation'):
        raise ValueError('unknown stage or mode')
    config=load_protocol(Path(config_path)); inputs={k:Path(v) for k,v in inputs.items()}
    if not set(inputs)<= {'evidence','freeze'}: raise ValueError('unknown input binding')
    if mode=='synthetic' and inputs: raise ValueError('synthetic inputs cannot bind real sources')
    freeze=None
    # This gate precedes output validation, creation, admission and all prices.
    if mode=='evaluation':
        if 'freeze' not in inputs: raise ValueError('freeze required before evaluation read')
        freeze=_json(inputs['freeze']); verify_freeze(freeze,config,inputs)
    out=Path(out).resolve()
    if mode!='synthetic' and not out.is_relative_to((ROOT/'artifacts/etf-industry-rotation').resolve()):
        raise ValueError('real output escapes artifact root')
    bindings=_binding_inputs(config,inputs,mode)
    implementation=implementation_hashes()
    versions=dependency_versions()
    identity=stage_identity(stage,mode,protocol_hash(config),bindings,implementation)
    run_identity=fingerprint(dict(mode=mode,protocol=protocol_hash(config),inputs=bindings,implementation=implementation,versions=versions))
    marker=out/'run.json'
    if out.exists():
        if not marker.is_file() or _json(marker).get('identity')!=run_identity:
            raise ValueError('existing run identity mismatch or unowned output')
    else:
        out.mkdir(parents=True)
        atomic_json(marker,dict(identity=run_identity,mode=mode,versions=versions,synthetic=mode=='synthetic'))
    cached=_completed(out,stage)
    if cached:
        if cached[1]['identity']!=identity: raise ValueError('stage identity changed')
        return dict(cached[1],manifest_path=str(cached[0]),resumed=True)
    if stage=='freeze': return freeze_run(out,Path(config_path),out/'freeze.json')
    previous={'signals':'admit','backtest':'signals','audit':'backtest','report':'audit'}.get(stage)
    deps={}
    if previous:
        prior_failures={p for s in ('admit','signals','backtest','audit') for p in (out/s).glob('attempt-*/manifest.json')
                        if _json(p).get('status')=='failed'}
        try:
            upstream=run_stage(previous,config_path,inputs,out,mode)
        except Exception:
            # Report a persisted computation failure without inventing metrics.
            # Admission/identity validation errors without an attempt still raise.
            candidates=[p for s in ('admit','signals','backtest','audit') for p in (out/s).glob('attempt-*/manifest.json')
                        if p not in prior_failures and _json(p).get('status')=='failed']
            if stage!='report' or not candidates: raise
            failed=max(candidates,key=lambda p:p.stat().st_mtime_ns)
            upstream=dict(_json(failed),manifest_path=str(failed))
        if upstream['status']!='completed' and stage!='report': return upstream
        deps[str(Path(upstream['manifest_path']).relative_to(out))]=sha256(upstream['manifest_path'])
    base=out/stage; base.mkdir(exist_ok=True)
    attempt=base/f'attempt-{len(list(base.glob("attempt-*")))+1:04d}'
    attempt.mkdir()
    manifest=dict(stage=stage,mode=mode,identity=identity,status='running',inputs=bindings,
        implementation=implementation,versions=versions,dependencies=deps,outputs={},
        synthetic=mode=='synthetic',final_is_blind=False,promotion_allowed=False)
    mp=attempt/'manifest.json'; atomic_json(mp,manifest)
    try:
        if stage=='report':
            from .report import build_report
            audits=_json(Path(upstream['manifest_path']).parent/'audits.json') if upstream['status']=='completed' else {}
            build_report(out,audits)
            if upstream['status']!='completed': manifest['status']=upstream['status']
        elif stage=='audit':
            upstream_dir=Path(upstream['manifest_path']).parent
            accounts=_json(upstream_dir/'accounts.json')
            audits={name:audit_run(upstream_dir/name) for name in accounts}
            if any(a.get('metrics_audit')!='passed' or a.get('audit_scope')!='full_persisted_metrics' for a in audits.values()):
                raise ValueError('full persisted metrics audit required')
            atomic_json(attempt/'audits.json',audits)
        elif stage=='admit':
            loaded=_load(config,inputs,mode)
            if loaded.get('blocked'):
                manifest.update(status='blocked_evidence',gaps=loaded.get('gaps',[]))
            else:
                check=check_admission(loaded['panel'],loaded['exclusions'],loaded['evidence'],'development' if mode=='synthetic' else mode)
                atomic_json(attempt/'admission.json',check)
                if check['blocked']: manifest.update(status='blocked_evidence')
                else:
                    _save_frame(attempt/'panel.parquet',loaded['panel'])
                    _save_frame(attempt/'calendar.parquet',loaded['calendar'])
                    atomic_json(attempt/'context.json',dict(demonstration_scope=loaded.get('demonstration_scope'),
                        synthetic=loaded['synthetic'],evidence=loaded['evidence']))
        else:
            admission=_completed(out,'admit'); ad=admission[0].parent
            panel=pl.read_parquet(ad/'panel.parquet'); calendar=pl.read_parquet(ad/'calendar.parquet')
            context=_json(ad/'context.json'); daily=causal_calendar(calendar,panel['trade_date'].max())
            scope=context['demonstration_scope'] if mode=='synthetic' else config[mode]
            days=scope_dates(calendar,'development',{'development':scope})
            if not days: raise ValueError('empty account scope')
            full_days=causal_calendar(calendar)['trade_date'].to_list()
            next_date=dict(zip(full_days[:-1],full_days[1:]))
            if stage=='signals':
                eligible=eligibility(panel,daily,config)
                returns,members=industry_returns(panel,eligible,daily)
                scores=score_industries(returns,daily)
                schedule=weekly_schedule(calendar,days[0],days[-1])
                before=max(d for d in full_days if d<days[0])
                treasury=freeze['treasury'] if freeze is not None else select_treasury(eligible,before)
                for name,frame in dict(eligible=eligible,returns=returns,members=members,scores=scores,schedule=schedule).items():
                    _save_frame(attempt/f'{name}.parquet',frame)
                atomic_json(attempt/'treasury.json',treasury)
                for arm in config['accounts']:
                    targets,diagnostics=build_targets(scores,eligible,schedule,treasury['code'],arm)
                    _save_frame(attempt/f'targets-{arm}.parquet',targets)
                    _save_frame(attempt/f'allocation-{arm}.parquet',diagnostics)
                manifest['scope']=scope
            else:
                sig=Path(upstream['manifest_path']).parent
                schedule=pl.read_parquet(sig/'schedule.parquet'); market=_market(panel,context['evidence'],daily['trade_date'].to_list())
                accounts=[]
                for arm in config['accounts']:
                    frame=pl.read_parquet(sig/f'targets-{arm}.parquet')
                    targets={}
                    for r in frame.to_dicts():
                        targets.setdefault(r['signal_date'],{})[r['ts_code']]=Decimal(str(r['weight'])).quantize(Decimal('0.000000000000001'),rounding=ROUND_DOWN)
                    # Float water filling may sum a few ulps above one.
                    # Remove only that numerical excess, never rescale budgets.
                    for weights in targets.values():
                        excess=sum(weights.values())-1
                        if excess>Decimal('1e-12'): raise ValueError('target budget exceeded')
                        if excess>0:
                            code=max(weights,key=weights.get); weights[code]-=excess
                    for cost in config['costs']:
                        name=f'{arm}__cost_{cost}'; accounts.append(name); dest=attempt/name; dest.mkdir()
                        result=simulate_rotation(days,schedule,market,targets,Decimal(config['initial_cash']),Decimal(cost),Decimal(config['unit_step']),next_date,arm=arm,account_id=f'{mode}:{name}')
                        atomic_json(dest/'account.json',result)
                        atomic_json(dest/'audit-inputs.json',dict(initial_cash=config['initial_cash'],cost=cost,unit_step=config['unit_step'],days=days,schedule=schedule.to_dicts(),
                            market=[dict(date=d,quotes=quotes) for d,quotes in sorted(market.items())],
                            next_date=[dict(date=d,next_date=n) for d,n in sorted(next_date.items())]))
                        if result['failure']:
                            manifest['last_successful_date']=result['ledger'][-1]['date'] if result['ledger'] else None
                            raise ValueError('incomplete account: '+str(result['failure']))
                        typed=[]
                        for r in result['ledger']: typed.append(dict(r,date=day(r['date'])))
                        metrics=evaluate_account(pl.DataFrame(typed),float(config['initial_cash']),
                            fills=pl.DataFrame([dict(r,date=day(r['date'])) for r in result['fills']]),
                            positions=pl.DataFrame([dict(r,date=day(r['date']),price_as_of=day(r['price_as_of'])) for r in result['positions']]),
                            diagnostics=pl.DataFrame([dict(r,date=day(r['date'])) for r in result['diagnostics']]))
                        _save_frame(dest/'metrics.parquet',metrics)
                atomic_json(attempt/'accounts.json',accounts)
        if manifest['status']=='running': manifest['status']='completed'
    except EvidenceMissing as exc:
        # Calendar/treasury admission gaps are domain outcomes, not crashes.
        manifest.update(status='blocked_evidence',diagnostics=dict(exc.diagnostics))
        atomic_json(attempt/'evidence-diagnostics.json',exc.diagnostics)
    except Exception as exc:
        manifest.update(status='failed',error_type=type(exc).__name__,error=str(exc))
        raise
    finally:
        manifest['outputs']={str(p.relative_to(out)):sha256(p) for p in sorted(attempt.rglob('*')) if p.is_file() and p!=mp}
        atomic_json(mp,manifest)
    return dict(manifest,manifest_path=str(mp),resumed=False)


def freeze_run(development_root: Path,config_path: Path,output: Path) -> dict:
    root=Path(development_root).resolve(); output=Path(output).resolve()
    if not output.is_relative_to(root): raise ValueError('freeze output escapes root')
    if output.exists(): raise ValueError('freeze exists; refusing overwrite')
    config=load_protocol(Path(config_path)); marker=_json(root/'run.json')
    if marker['mode']!='development': raise ValueError('synthetic run cannot freeze for evaluation')
    audit=_completed(root,'audit'); backtest=_completed(root,'backtest'); admit=_completed(root,'admit'); signals=_completed(root,'signals')
    if not all((audit,backtest,admit,signals)): raise ValueError('freeze requires completed audited development')
    if audit[1]['implementation']!=implementation_hashes() or audit[1]['identity']!=stage_identity('audit','development',protocol_hash(config),audit[1]['inputs'],implementation_hashes()): raise ValueError('freeze code changed since development')
    for binding in admit[1]['inputs'].values():
        bound=ROOT/Path(binding['path'])
        if not bound.is_file() or sha256(bound)!=binding['sha256']: raise ValueError('freeze bound input changed')
    if audit[1]['versions']!=dependency_versions(): raise ValueError('freeze dependency versions changed')
    accounts=_json(backtest[0].parent/'accounts.json'); audits=_json(audit[0].parent/'audits.json')
    expected={f'{a}__cost_{c}' for a in config['accounts'] for c in config['costs']}
    if set(accounts)!=expected or set(audits)!=expected or any(v['status']!='passed' or v.get('metrics_audit')!='passed' or v.get('audit_scope')!='full_persisted_metrics' for v in audits.values()):
        raise ValueError('freeze requires all six audited accounts')
    admission=_json(admit[0].parent/'admission.json')
    if admission['blocked']: raise ValueError('freeze blocked evidence')
    # Byte hashing only; this does not parse evaluation prices or certify evidence.
    source_files={}
    with (ROOT/config['source_manifest']).open(encoding='utf-8-sig',newline='') as stream:
        for record in csv.DictReader(stream):
            p=contained(Path(config['source_root']),record['path'])
            digest=sha256(p)
            if digest!=record['sha256']: raise ValueError('source bytes mismatch')
            source_files[record['path']]=digest
    if not source_files: raise ValueError('freeze source inventory empty')
    evidence_binding=admit[1]['inputs']['evidence']
    manifest=dict(status='frozen',mode='development',development_completed=True,versions=dependency_versions(),
        protocol_sha256=protocol_hash(config),evidence_sha256=evidence_binding['sha256'],
        implementation=implementation_hashes(),inputs=admit[1]['inputs'],source_files=source_files,
        treasury=_json(signals[0].parent/'treasury.json'),artifact_root=str(root.relative_to(ROOT)) if root.is_relative_to(ROOT) else str(root),
        files={str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()},
        final_is_blind=False,promotion_allowed=False,method_selected_on_evaluation=False)
    atomic_json(output,manifest)
    return manifest
