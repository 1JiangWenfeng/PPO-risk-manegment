"""Finite B6 comparison against immutable B4 research accounts."""
from datetime import date
from decimal import Decimal
from pathlib import Path
import importlib.metadata
import time
import traceback
import polars as pl
from ..etf.artifacts import read_json, atomic_json, sha256, fingerprint, contained
from .local_research import ROOT, MODE, _typed
from .multifactor_run import verify_source
from .risk_run import verify_scores, verify_states, audit_risk
from .vol_only_run import verify_comparison
from .risk_policy import PriceHistory
from .radial_cvar import RadialTargets
from .account import simulate_rotation
from .audit import audit_run
from .evaluation import evaluate_account


def verify_b4(root):
    m = read_json(root/'manifest.json')
    if m['status'] != 'completed' or m['completed_accounts'] != 2 or m['completed_fits'] != 0:
        raise ValueError('completed B4 source required')
    if read_json(root/'config.json')['arm'] != 'B4':
        raise ValueError('B4 identity required')
    for rel, digest in m['outputs'].items():
        if sha256(contained(root,rel)) != digest:
            raise ValueError('B4 output changed: '+rel)
    for rel, digest in m['identity']['implementation'].items():
        if sha256(contained(ROOT,rel)) != digest:
            raise ValueError('B4 implementation changed: '+rel)
    return m


def run(config_path, out):
    config_path = Path(config_path).resolve(); cfg = read_json(config_path)
    if (cfg['arm'] != 'B6' or cfg['costs'] != ['0.0005','0.001'] or cfg['turnover_penalty'] != 0
        or any(cfg[k] is not False for k in ['search','retrain','buffer','data_certified','promotion_allowed'])):
        raise ValueError('fixed two-account buffer-free B6 required')
    source, score, comparison, base = [contained(ROOT,cfg[k]) for k in ['source_run','score_run','comparison_run','base_run']]
    verify_source(source); model = verify_scores(score); previous = verify_comparison(comparison); original = verify_b4(base)
    if (model['identity']['source_manifest_sha256'] != sha256(source/'manifest.json')
        or previous['identity']['source_sha256'] != sha256(source/'manifest.json')
        or previous['identity']['scores_sha256'] != sha256(score/'manifest.json')
        or original['identity']['source_sha256'] != sha256(source/'manifest.json')
        or original['identity']['scores_sha256'] != sha256(score/'manifest.json')
        or original['identity']['comparison_sha256'] != sha256(comparison/'manifest.json')):
        raise ValueError('source chains differ')
    b5 = contained(ROOT,cfg['b5_run']); b5m = read_json(b5/'manifest.json')
    if (b5m['status']!='completed' or b5m['completed_accounts']!=2 or b5m['completed_fits']!=0
        or read_json(b5/'config.json')['arm']!='B5'):
        raise ValueError('completed B5 comparison required')
    for rel,digest in b5m['outputs'].items():
        if sha256(contained(b5,rel))!=digest: raise ValueError('B5 output changed: '+rel)
    for rel,digest in b5m['identity']['implementation'].items():
        if sha256(contained(ROOT,rel))!=digest: raise ValueError('B5 implementation changed: '+rel)
    for path,key in [(source,'source_sha256'),(score,'scores_sha256'),(comparison,'comparison_sha256'),(base,'base_sha256')]:
        if sha256(path/'manifest.json')!=b5m['identity'][key]: raise ValueError('B5 source chain differs')
    oldcfg = read_json(comparison/'config.json'); basecfg = read_json(base/'config.json')
    for k in ['risk_window','min_joint_scenarios','alpha','group_cap','tolerance','bootstrap','costs']:
        if cfg[k] != oldcfg[k]: raise ValueError('risk settings drift: '+k)
    for k in ['vol_window','annual_vol_target','bootstrap','costs']:
        if cfg[k] != basecfg[k]: raise ValueError('B4 settings drift: '+k)
    out = Path(out).resolve(); parent = ROOT/'artifacts/etf-industry-rotation'
    if not out.is_relative_to(parent) or out == parent or out.exists():
        raise ValueError('new isolated output required')
    out.mkdir(parents=True); started = time.perf_counter()
    implementation = {str(p.relative_to(ROOT)):sha256(p) for folder in ['etf_rotation','etf']
                      for p in (ROOT/'src/cvar_portfolio'/folder).glob('*.py')}
    implementation['scripts/run_etf_rotation_radial_cvar.py'] = sha256(ROOT/'scripts/run_etf_rotation_radial_cvar.py')
    identity = dict(config_sha256=sha256(config_path), source_sha256=sha256(source/'manifest.json'),
        scores_sha256=sha256(score/'manifest.json'), comparison_sha256=sha256(comparison/'manifest.json'),
        base_sha256=sha256(base/'manifest.json'), b5_sha256=sha256(b5/'manifest.json'), implementation=implementation,
        versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','polars']})
    status = dict(status='running', mode=MODE, data_certified=False, promotion_allowed=False,
                  completed_accounts=0, completed_fits=0, identity=identity, identity_sha256=fingerprint(identity))
    atomic_json(out/'config.json',cfg); atomic_json(out/'manifest.json',status)
    def log(message):
        print(message,flush=True)
        with (out/'progress.log').open('a',encoding='utf-8') as f:
            f.write(f'{time.perf_counter()-started:.1f}s {message}\n')
    try:
        log('source, scores, B0-B3, B4 and B5 fully hash-verified')
        frozen_budgets = read_json(comparison/'budgets.json')
        budgets = {int(y):v for y,v in frozen_budgets['budgets'].items()}
        if any(r['signal_date'] >= r['fit_as_of'] for r in frozen_budgets['calibration']):
            raise ValueError('budget calibration endpoint leakage')
        atomic_json(out/'budgets.json',frozen_budgets)
        prices = pl.read_parquet(source/'prices.parquet')
        if prices['trade_date'].max() > date(2023,12,31): raise ValueError('future prices forbidden')
        dates = pl.read_parquet(source/'calendar.parquet')['trade_date'].sort().to_list()
        history = PriceHistory(prices,dates); treasury = read_json(source/'treasury.json')['code']
        base_targets = {date.fromisoformat(r['signal_date']):{c:Decimal(w) for c,w in r['weights'].items()}
                        for r in read_json(base/'targets.json')}
        metrics, audits, risks = [], {}, {}
        for cost in cfg['costs']:
            name = 'B6__cost_'+cost; dest = out/name; dest.mkdir(); log('start '+name)
            frozen = read_json(base/f'B4__cost_{cost}'/'audit-inputs.json')
            if frozen['cost'] != cost: raise ValueError('cost identity mismatch')
            days = [date.fromisoformat(d) for d in frozen['days']]
            schedule = pl.DataFrame([{k:date.fromisoformat(v) for k,v in r.items()} for r in frozen['schedule']])
            market = {date.fromisoformat(r['date']):{c:dict(q,price=Decimal(q['price'])) for c,q in r['quotes'].items()}
                      for r in frozen['market']}
            nxt = {date.fromisoformat(r['date']):date.fromisoformat(r['next_date']) for r in frozen['next_date']}
            if max(days) > date(2023,12,31) or max(market) > date(2023,12,31):
                raise ValueError('future account data forbidden')
            initial, step = Decimal(frozen['initial_cash']), Decimal(frozen['unit_step'])
            targets = RadialTargets(base_targets,cfg,history,treasury,budgets,days,schedule,market,
                                      initial,Decimal(cost),step,nxt,name)
            result = simulate_rotation(days,schedule,market,targets,initial,Decimal(cost),step,nxt,account_id=name)
            atomic_json(dest/'account.json',result); atomic_json(dest/'audit-inputs.json',frozen)
            atomic_json(dest/'targets.json',[dict(signal_date=d,weights=w) for d,w in sorted(targets.items())])
            atomic_json(dest/'decisions.json',targets.decisions)
            atomic_json(dest/'states.json',[dict(signal_date=d,**s) for d,s in targets.states.items()])
            if result['failure']: raise ValueError(str(result['failure']))
            states = verify_states(result,targets)
            risks[name] = audit_risk(result,targets,dest,cfg)
            atomic_json(dest/'risk-contracts.json',[dict(signal_date=d,codes=r['codes'],equity_mask=r['equity_mask'],
                equity_cap=r['equity_cap'],groups=r['groups']) for d,r in targets.risks.items()])
            for detail in targets.decisions:
                if detail['identity'] and targets[detail['signal_date']] != base_targets[detail['signal_date']]:
                    raise ValueError('feasible B4 target changed')
            measured = evaluate_account(_typed(result['ledger']),float(initial),fills=_typed(result['fills']),
                                        positions=_typed(result['positions']),diagnostics=_typed(result['diagnostics']))
            measured.write_parquet(dest/'metrics.parquet'); audit = audit_run(dest)
            if audit.get('metrics_audit') != 'passed': raise ValueError('persisted account audit failed')
            audit['prefix_states_verified'] = states
            audit['identity_targets'] = sum(d['identity'] for d in targets.decisions)
            audit['projected_targets'] = len(targets.decisions)-audit['identity_targets']
            atomic_json(dest/'audit.json',audit); audits[name] = audit
            metrics.append(measured.with_columns(pl.lit(name).alias('account')))
            status['completed_accounts'] += 1; atomic_json(out/'manifest.json',status); log('completed '+name)
        fresh = pl.concat(metrics); fresh.write_parquet(out/'metrics.parquet'); fresh.write_csv(out/'metrics.csv')
        combined = pl.concat([fresh,pl.read_csv(b5/'comparison.csv',try_parse_dates=True)],how='diagonal_relaxed')
        combined.write_csv(out/'comparison.csv')
        summary = dict(mode=MODE,completed_accounts=2,completed_fits=0,data_certified=False,promotion_allowed=False,
            budgets=budgets,audits=audits,metrics=combined.filter(pl.col('period')=='all').to_dicts(),
            risks={name:dict(signals=len(rows),target_violations=sum(r['target_violation'] for r in rows),
                actual_violations=sum(r['actual_violation'] for r in rows),
                max_actual_excess=max(0.,max(r['actual_cvar']-r['budget'] for r in rows)),
                max_target_residual=max(r['target_residual'] for r in rows)) for name,rows in risks.items()})
        atomic_json(out/'summary.json',summary)
        from .radial_cvar_report import report
        report(out,base,b5,comparison,source,summary,cfg)
        status.update(status='completed',elapsed_seconds=time.perf_counter()-started); log('completed both B6 accounts')
    except Exception as exc:
        status.update(status='failed',error=str(exc),traceback=traceback.format_exc()); raise
    finally:
        status['outputs'] = {str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name!='manifest.json'}
        atomic_json(out/'manifest.json',status)
    return status
