"""Two-account B4 experiment, retaining all previously bound artifacts."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import time
import traceback
import numpy as np
import polars as pl
from ..etf.artifacts import read_json, atomic_json, sha256, fingerprint, contained
from .local_research import ROOT, MODE, decimal_targets, _typed
from .multifactor_run import verify_source
from .risk_run import verify_scores
from .risk_policy import PriceHistory
from .account import simulate_rotation
from .audit import audit_run
from .evaluation import evaluate_account
from .vol_only import build_vol_targets


def verify_comparison(root):
    m=read_json(root/'manifest.json')
    if m['status']!='completed' or m['completed_accounts']!=10:
        raise ValueError('completed B0-B3 source required')
    for rel,digest in m['outputs'].items():
        if sha256(contained(root,rel))!=digest: raise ValueError('comparison changed: '+rel)
    for rel,digest in m['identity']['implementation'].items():
        if sha256(contained(ROOT,rel))!=digest: raise ValueError('original implementation changed: '+rel)
    return m


def audit_targets(base, targets, history, treasury, details):
    checked=0
    for detail in details:
        day=detail['signal_date'];codes=detail['codes'];original=base[day];out=targets[day]
        E=sum(float(w) for c,w in original.items() if c!=treasury)
        assert set(c for c,w in out.items() if c!=treasury and w>0)<=set(c for c,w in original.items() if c!=treasury and w>0)
        scale=0.;sigma=None
        if E:
            raw=history.window(codes,day,60)
            if raw.shape[0]==60 and np.isfinite(raw).all():
                q=np.array([float(original[c])/E for c in codes]);r=raw@q
                sigma=float(np.sqrt(np.sum((r-r.mean())**2)/59*252))
                scale=min(1.,.10/(E*sigma)) if sigma else 1.
        assert abs(detail['scale']-scale)<1e-12
        if sigma is not None: assert abs(sigma-detail['basket_vol'])<1e-12
        for c in codes:
            assert abs(float(out[c])-float(original[c])*scale)<1e-12
        assert abs(float(out[treasury])-(1-E*scale))<1e-12
        assert sum(out.values(),Decimal(0))<=1
        checked+=1
    return dict(status='passed',signals=checked,independent_scaling_formula=True)


def run(config_path,out):
    config_path=Path(config_path).resolve();cfg=read_json(config_path)
    if (cfg['arm']!='B4' or cfg['costs']!=['0.0005','0.001']
        or any(cfg[k] is not False for k in ['search','retrain','buffer','cvar_layer','data_certified','promotion_allowed'])):
        raise ValueError('fixed two-account nonbuffer experiment required')
    source=contained(ROOT,cfg['source_run']);score=contained(ROOT,cfg['score_run']);comparison=contained(ROOT,cfg['comparison_run'])
    original=verify_source(source);model=verify_scores(score);previous=verify_comparison(comparison)
    if (model['identity']['source_manifest_sha256']!=sha256(source/'manifest.json')
        or previous['identity']['source_sha256']!=sha256(source/'manifest.json')
        or previous['identity']['scores_sha256']!=sha256(score/'manifest.json')):
        raise ValueError('source identities differ')
    oldcfg=read_json(comparison/'config.json')
    if any(cfg[k]!=oldcfg[k] for k in ['vol_window','annual_vol_target','bootstrap','costs']):
        raise ValueError('B2 settings drift')
    out=Path(out).resolve();parent=ROOT/'artifacts/etf-industry-rotation'
    if not out.is_relative_to(parent) or out==parent or out.exists():raise ValueError('new isolated output required')
    out.mkdir(parents=True);started=time.perf_counter()
    implementation={str(p.relative_to(ROOT)):sha256(p) for folder in ['etf_rotation','etf']
                    for p in (ROOT/'src/cvar_portfolio'/folder).glob('*.py')}
    implementation['scripts/run_etf_rotation_vol_only.py']=sha256(ROOT/'scripts/run_etf_rotation_vol_only.py')
    identity=dict(config_sha256=sha256(config_path),source_sha256=sha256(source/'manifest.json'),
        scores_sha256=sha256(score/'manifest.json'),comparison_sha256=sha256(comparison/'manifest.json'),implementation=implementation)
    status=dict(status='running',mode=MODE,completed_accounts=0,completed_fits=0,
        data_certified=False,promotion_allowed=False,identity=identity,identity_sha256=fingerprint(identity))
    atomic_json(out/'config.json',cfg);atomic_json(out/'manifest.json',status)
    def log(message):
        print(message,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as f:f.write(f'{time.perf_counter()-started:.1f}s {message}\n')
    try:
        log('all original data/score/comparison hashes verified')
        prices=pl.read_parquet(source/'prices.parquet')
        if prices['trade_date'].max()>date(2023,12,31):raise ValueError('future evaluation data forbidden')
        dates=pl.read_parquet(source/'calendar.parquet')['trade_date'].sort().to_list()
        history=PriceHistory(prices,dates);treasury=read_json(source/'treasury.json')['code']
        base=decimal_targets(pl.read_parquet(score/'targets-lightgbm.parquet'))
        targets,details=build_vol_targets(base,history,treasury,cfg)
        atomic_json(out/'targets.json',[dict(signal_date=d,weights=w) for d,w in sorted(targets.items())])
        atomic_json(out/'decisions.json',details)
        target_audit=audit_targets(base,targets,history,treasury,details)
        atomic_json(out/'target-audit.json',target_audit)
        metrics=[];audits={}
        for cost in cfg['costs']:
            name='B4__cost_'+cost;dest=out/name;dest.mkdir();log('start '+name)
            frozen=read_json(comparison/f'B0__cost_{cost}'/'audit-inputs.json')
            if frozen['cost']!=cost:raise ValueError('cost source mismatch')
            days=[date.fromisoformat(d) for d in frozen['days']]
            schedule=pl.DataFrame([{k:date.fromisoformat(v) for k,v in r.items()} for r in frozen['schedule']])
            market={date.fromisoformat(r['date']):{c:dict(q,price=Decimal(q['price'])) for c,q in r['quotes'].items()} for r in frozen['market']}
            if max(days)>date(2023,12,31) or max(market)>date(2023,12,31):raise ValueError('future quotes forbidden')
            if set(targets)!=set(schedule['signal_date']):raise ValueError('schedule differs')
            nxt={date.fromisoformat(r['date']):date.fromisoformat(r['next_date']) for r in frozen['next_date']}
            result=simulate_rotation(days,schedule,market,targets,Decimal(frozen['initial_cash']),
                Decimal(cost),Decimal(frozen['unit_step']),nxt,account_id=name)
            atomic_json(dest/'account.json',result);atomic_json(dest/'audit-inputs.json',frozen)
            if result['failure']:raise ValueError(str(result['failure']))
            measured=evaluate_account(_typed(result['ledger']),float(frozen['initial_cash']),
                fills=_typed(result['fills']),positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
            measured.write_parquet(dest/'metrics.parquet');audit=audit_run(dest)
            if audit.get('metrics_audit')!='passed':raise ValueError('persisted audit failed')
            atomic_json(dest/'audit.json',audit);audits[name]=audit
            metrics.append(measured.with_columns(pl.lit(name).alias('account')))
            status['completed_accounts']+=1;atomic_json(out/'manifest.json',status);log('completed '+name)
        fresh=pl.concat(metrics);fresh.write_parquet(out/'metrics.parquet');fresh.write_csv(out/'metrics.csv')
        baseline=pl.read_csv(comparison/'comparison.csv',try_parse_dates=True)
        combined=pl.concat([fresh,baseline],how='diagonal_relaxed');combined.write_csv(out/'comparison.csv')
        summary=dict(completed_accounts=2,completed_fits=0,data_certified=False,promotion_allowed=False,
            target_audit=target_audit,missing_window_signals=sum(r['vol_status']=='incomplete_60_day_window_defensive' for r in details),
            metrics=combined.filter(pl.col('period')=='all').to_dicts(),audits=audits)
        atomic_json(out/'summary.json',summary)
        from .vol_only_report import report
        report(out,comparison,source,summary,cfg)
        status.update(status='completed',elapsed_seconds=time.perf_counter()-started);log('completed both B4 accounts')
    except Exception as exc:
        status.update(status='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        status['outputs']={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
        atomic_json(out/'manifest.json',status)
    return status
