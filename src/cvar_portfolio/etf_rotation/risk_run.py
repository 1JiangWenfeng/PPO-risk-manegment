"""Finite B0/B1/B2/B3 ablation using bound scores and the original account engine."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import json
import time
import traceback
import importlib.metadata
import numpy as np
import polars as pl
from .local_research import ROOT, MODE, _typed, decimal_targets
from .multifactor_run import verify_source
from .account import simulate_rotation
from .audit import audit_run
from .evaluation import evaluate_account
from .protocol import load_protocol
from .schedule import weekly_schedule
from .risk_policy import PriceHistory, OnlineTargets, calibrate_budgets, decimal_weights
from .risk_overlay import tail_loss
from ..etf.artifacts import atomic_json, sha256, contained, fingerprint


def verify_scores(path):
    m=json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='completed' or m['completed_fits']!=6 or m['completed_accounts']!=6:
        raise ValueError('completed original multifactor source required')
    for rel,digest in m['outputs'].items():
        if sha256(contained(path,rel))!=digest: raise ValueError('score source changed: '+rel)
    for rel,digest in m['identity']['implementation'].items():
        if sha256(contained(ROOT,rel))!=digest: raise ValueError('original implementation changed: '+rel)
    return m


def verify_states(result,targets):
    rows={r['date']:r for r in result['ledger']}
    count=0
    for day,state in targets.states.items():
        if day not in rows: continue
        if Decimal(rows[day]['nav'])!=Decimal(state['nav']):
            raise ValueError('prefix state differs from final account')
        positions={p['ts_code']:float(p['value'])/float(rows[day]['nav'])
                   for p in result['positions'] if p['date']==day}
        positions['__cash__']=float(rows[day]['actual_cash'])
        for c in set(positions)|set(state['weights']):
            if abs(positions.get(c,0)-state['weights'].get(c,0))>1e-12:
                raise ValueError('prefix holdings differ from actual account')
        count+=1
    return count


def audit_risk(result,targets,dest,cfg):
    """Evaluate saved target constraints and post-fill exposure in signal scenarios."""
    ledger={r['date']:r for r in result['ledger']}; records=[]
    for signal,r in targets.risks.items():
        execution=targets.execution[signal]; row=ledger[execution]
        actual={p['ts_code']:float(p['value'])/float(row['nav']) for p in result['positions'] if p['date']==execution}
        actual['__cash__']=float(row['actual_cash'])
        if set(actual)-set(r['codes']): raise ValueError('unmodeled executed holding')
        w=np.array([actual.get(c,0) for c in r['codes']]); t=r['target']; R=r['returns']
        target_cvar=tail_loss(-R@t,cfg['alpha']); realized_weights_cvar=tail_loss(-R@w,cfg['alpha'])
        residual=max(abs(t.sum()-1),float(np.max(r['lower']-t)),float(np.max(t-r['upper'])),
                     float(np.asarray(r['equity_mask'])@t-r['equity_cap']),target_cvar-r['budget'],
                     max((float(t[indices].sum()-.5) for indices in r['groups'].values()),default=0))
        if residual>cfg['tolerance'] or max(r['dates'])>signal:
            raise ValueError('persisted target risk contract failed')
        np.savez_compressed(dest/f'risk-{signal}.npz',returns=R,target=t,actual=w,
                            lower=r['lower'],upper=r['upper'],codes=np.array(r['codes']),
                            dates=np.array([d.isoformat() for d in r['dates']]))
        records.append(dict(signal_date=signal,execute_date=execution,budget=r['budget'],
            target_cvar=target_cvar,actual_cvar=realized_weights_cvar,target_residual=residual,
            target_violation=target_cvar>r['budget']+cfg['tolerance'],
            actual_violation=realized_weights_cvar>r['budget']+cfg['tolerance'],
            scenarios=len(R),latest_scenario=max(r['dates']),codes=r['codes']))
    atomic_json(dest/'risk-audit.json',records)
    return records


def run(config_path,out):
    config_path=Path(config_path).resolve(); cfg=json.loads(config_path.read_text(encoding='utf-8'))
    if (cfg['arms']!=['B0','B1','B2','B3','fixed_60_40'] or cfg['costs']!=['0.0005','0.001']
        or any(cfg[k] is not False for k in ['search','retrain','data_certified','promotion_allowed'])):
        raise ValueError('finite unverified ablation required')
    source=contained(ROOT,cfg['source_run']); scores=contained(ROOT,cfg['score_run'])
    original=verify_source(source); model_source=verify_scores(scores)
    if model_source['identity']['source_manifest_sha256']!=sha256(source/'manifest.json'):
        raise ValueError('score/source identity mismatch')
    out=Path(out).resolve(); parent=ROOT/'artifacts/etf-industry-rotation'
    if not out.is_relative_to(parent) or out==parent or out.exists(): raise ValueError('new isolated output required')
    out.mkdir(parents=True); start=time.perf_counter()
    implementation={str(p.relative_to(ROOT)):sha256(p) for folder in ['etf_rotation','etf']
                    for p in (ROOT/'src/cvar_portfolio'/folder).glob('*.py')}
    implementation['scripts/run_etf_rotation_risk.py']=sha256(ROOT/'scripts/run_etf_rotation_risk.py')
    identity=dict(config_sha256=sha256(config_path),source_sha256=sha256(source/'manifest.json'),
        scores_sha256=sha256(scores/'manifest.json'),implementation=implementation,
        versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','polars']})
    status=dict(status='running',mode=MODE,data_certified=False,promotion_allowed=False,
                completed_accounts=0,completed_fits=0,identity=identity,identity_sha256=fingerprint(identity))
    atomic_json(out/'config.json',cfg);atomic_json(out/'manifest.json',status)
    def log(message):
        print(message,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as stream:
            stream.write(f'{time.perf_counter()-start:.1f}s {message}\n')
    try:
        log('bound score/source verification passed; no training or raw-price read')
        protocol=load_protocol(ROOT/'configs/etf-industry-rotation.json')
        if sha256(ROOT/'configs/etf-industry-rotation.json')!=original['identity']['protocol_sha256']:
            raise ValueError('original protocol changed')
        prices=pl.read_parquet(source/'prices.parquet')
        if prices['trade_date'].max()>date(2023,12,31): raise ValueError('evaluation prices forbidden')
        calendar=pl.read_parquet(source/'calendar.parquet');dates=calendar['trade_date'].sort().to_list()
        schedule=pl.read_parquet(source/'schedule.parquet');days=[d for d in dates if date(2021,1,1)<=d<=date(2023,12,31)]
        eligible=pl.read_parquet(source/'eligible.parquet')
        score_table=pl.read_parquet(scores/'scores-lightgbm.parquet')
        treasury=json.loads((source/'treasury.json').read_text(encoding='utf-8'))['code']
        history=PriceHistory(prices,dates)
        budgets,calibration=calibrate_budgets(history,pl.read_parquet(source/'returns.parquet'),schedule,
            weekly_schedule(calendar,date(2017,1,1),date(2023,12,29)),treasury,cfg)
        atomic_json(out/'budgets.json',dict(budgets=budgets,calibration=calibration))
        log('training-only annual budgets frozen: '+str(budgets))
        next_date=dict(zip(dates[:-1],dates[1:])); market={}
        tradable_codes=set(eligible['ts_code'].to_list())|{treasury}
        for r in prices.filter((pl.col('trade_date')>=schedule['signal_date'].min())&pl.col('ts_code').is_in(tradable_codes)).iter_rows(named=True):
            market.setdefault(r['trade_date'],{})[r['ts_code']]=dict(price=Decimal(str(r['unit_price'])),
                observed=True,valid=True,tradable=r['tradable'],asset_type='equity' if r['asset_type']=='industry' else r['asset_type'],group_id=r['group_id'])
        frozen=dict(initial_cash=protocol['initial_cash'],unit_step=protocol['unit_step'],days=days,
            schedule=schedule.to_dicts(),market=[dict(date=d,quotes=q) for d,q in sorted(market.items())],
            next_date=[dict(date=d,next_date=n) for d,n in sorted(next_date.items())],mode=MODE,data_certified=False)
        base_targets=decimal_targets(pl.read_parquet(scores/'targets-lightgbm.parquet'))
        eq_targets=decimal_targets(pl.read_parquet(source/'targets-all_industries.parquet'))
        static={d:decimal_weights({**{c:float(w)*cfg['reference_equity'] for c,w in ws.items() if c!=treasury},
                treasury:1-cfg['reference_equity']*sum(float(w) for c,w in ws.items() if c!=treasury)}) for d,ws in eq_targets.items()}
        metrics=[]; risks={}; audits={}
        for arm in cfg['arms']:
            for cost in cfg['costs']:
                name=f'{arm}__cost_{cost}'; dest=out/name;dest.mkdir();log('start '+name)
                targets=base_targets if arm=='B0' else static if arm=='fixed_60_40' else OnlineTargets(
                    arm,cfg,score_table,eligible,history,treasury,budgets,days,schedule,market,
                    Decimal(protocol['initial_cash']),Decimal(cost),Decimal(protocol['unit_step']),next_date,name)
                result=simulate_rotation(days,schedule,market,targets,Decimal(protocol['initial_cash']),
                    Decimal(cost),Decimal(protocol['unit_step']),next_date,account_id=name)
                atomic_json(dest/'account.json',result);atomic_json(dest/'audit-inputs.json',dict(frozen,cost=cost))
                atomic_json(dest/'targets.json',[dict(signal_date=d,weights=w) for d,w in sorted(targets.items())])
                if isinstance(targets,OnlineTargets):
                    atomic_json(dest/'decisions.json',targets.decisions)
                    atomic_json(dest/'states.json',[dict(signal_date=d,**s) for d,s in targets.states.items()])
                if result['failure']: raise ValueError(str(result['failure']))
                if arm=='B0':
                    baseline=json.loads((scores/f'lightgbm__cost_{cost}'/'account.json').read_text(encoding='utf-8'))
                    if [r['nav'] for r in result['ledger']]!=[r['nav'] for r in baseline['ledger']]:
                        raise ValueError('B0 does not reproduce original NAV exactly')
                states=verify_states(result,targets) if isinstance(targets,OnlineTargets) else 0
                if arm=='B3': risks[name]=audit_risk(result,targets,dest,cfg)
                measured=evaluate_account(_typed(result['ledger']),float(protocol['initial_cash']),
                    fills=_typed(result['fills']),positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
                measured.write_parquet(dest/'metrics.parquet');audit=audit_run(dest)
                if audit.get('metrics_audit')!='passed': raise ValueError('persisted metrics audit failed')
                audit['prefix_states_verified']=states
                atomic_json(dest/'audit.json',audit);audits[name]=audit
                metrics.append(measured.with_columns(pl.lit(name).alias('account')))
                status['completed_accounts']+=1;atomic_json(out/'manifest.json',status)
                log('completed '+name)
        fresh=pl.concat(metrics);fresh.write_csv(out/'metrics.csv');fresh.write_parquet(out/'metrics.parquet')
        combined=pl.concat([fresh,pl.read_parquet(source/'metrics.parquet')],how='diagonal')
        combined.write_csv(out/'comparison.csv');atomic_json(out/'audits.json',audits)
        summary=dict(mode=MODE,data_certified=False,promotion_allowed=False,completed_accounts=10,
                     completed_fits=0,budgets=budgets,metrics=combined.filter(pl.col('period')=='all').to_dicts(),
                     risks={n:dict(signals=len(rs),target_violations=sum(r['target_violation'] for r in rs),
                         actual_violations=sum(r['actual_violation'] for r in rs),
                         max_target_residual=max(r['target_residual'] for r in rs)) for n,rs in risks.items()})
        atomic_json(out/'summary.json',summary)
        from .risk_report import report
        report(out,source,summary,cfg)
        status.update(status='completed',elapsed_seconds=time.perf_counter()-start);log('all ten accounts completed')
    except Exception as exc:
        status.update(status='failed',error=str(exc),traceback=traceback.format_exc());raise
    finally:
        status['outputs']={str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
        atomic_json(out/'manifest.json',status)
    return status
