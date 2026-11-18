"""Uncertified ETF total-return-unit accounts; no training or label loading.

Separate from the certified ETF gate and the immutable training implementation.
Prices and trading flags are explicitly research assumptions, never evidence.
"""
from collections import defaultdict
from dataclasses import asdict
from datetime import date, datetime, time
from decimal import Decimal as D
import importlib.metadata
import json
from pathlib import Path
import platform
import time as clock

import numpy as np
import polars as pl
import yaml

from .etf.artifacts import atomic_json, sha256, fingerprint
from .etf.candidates import select_candidates
from .etf.data import read_quotes
from .etf.execution import plan_orders_with_diagnostics, execute_orders
from .etf.ledger import Book, apply_events, mark_nav, MARKET_TIMEZONE
from .etf.metrics import daily_net_returns, summarize_returns
from .etf.pipeline import build_accounts
from .etf.statistics import paired_intervals


def proxy_rules(day, settlement, rows, lot):
    """Research flags derived only from this day's rows, not certified rules."""
    at = datetime.combine(day, time(18), MARKET_TIMEZONE)
    return {c: dict(can_buy=r['tradable'], can_sell=r['tradable'], buy_lot=lot,
                   odd_lot_rule='allow', settlement_date=settlement, known_at=at,
                   signal_as_of=at, execution_as_of=at, evidence_status='assumed')
            for c, r in rows.items()}


def simulate(days, next_date, market, candidates, cost, initial_cash, lot, rebalance_days=5,
             missing_policy='stop account and preserve partial output'):
    """Keep fixed units across dates; audit self-financing independently of Book."""
    book = Book(days[0], initial_cash, {}, {}, {}, (), {}, ())
    pending = ()
    ledger, positions, orders, fills, diagnostics = [], [], [], [], []
    audit_cash, audit_units = initial_cash, defaultdict(lambda: D(0))
    max_error = D(0)
    failed = None
    carry = missing_policy == 'carry_last_observed_no_trading'
    if not carry and missing_policy != 'stop account and preserve partial output':
        raise ValueError('unknown missing valuation policy')
    last_quotes = {}
    stale_rows = []
    for i, day in enumerate(days):
        try:
            rows = dict(market[day])
            # Update only observed, valid quotes. Present-but-invalid rows are
            # still a hard failure; this opt-in applies only to absent rows.
            for c, r in rows.items():
                if r['valid']: last_quotes[c] = (r['price'], day, i)
            stale = {}
            if carry:
                for c, q in book.shares.items():
                    if c not in rows and q > 0 and c in last_quotes:
                        p, as_of, previous_i = last_quotes[c]
                        stale[c] = dict(price=p, price_as_of=as_of, stale_days=i-previous_i)
                        rows[c] = dict(price=p, valid=True, tradable=False)
            prices = {c: r['price'] for c, r in rows.items() if r['valid']}
            rules = proxy_rules(day, next_date[day], rows, lot)
            book = apply_events(book, [], day)
            # Strict mode or a present anomalous price still halts here.
            mark_nav(book, prices)
            book, traded = execute_orders(book, pending, prices, rules, cost, day)
            fills.extend(traded)
            pending = ()
            for f in traded:
                if f['status'] != 'filled':
                    assert f['fee'] == f['notional'] == 0
                    continue
                q, p = f['quantity'], prices[f['ts_code']]
                amount, fee = q*p, q*p*cost
                assert amount == f['notional'] and fee == f['fee']
                sign = D(1) if f['side'] == 'buy' else D(-1)
                audit_units[f['ts_code']] += sign*q
                audit_cash -= sign*amount + fee
            nav = mark_nav(book, prices)
            independent_nav = audit_cash + sum(q*prices[c] for c,q in audit_units.items() if q)
            error = max(abs(audit_cash-book.cash), abs(independent_nav-nav))
            max_error = max(max_error, error)
            assert error < D('0.000001')
            assert {c:q for c,q in audit_units.items() if q} == book.shares
            ledger.append(dict(date=day, nav=float(nav), cash=float(book.cash),
                               exposure=float((nav-book.cash)/nav),
                               fees=float(sum(f['fee'] for f in traded)),
                               traded_notional=float(sum(f['notional'] for f in traded)),
                               rejects=sum(f['status'] != 'filled' for f in traded),
                               holdings=len(book.shares), stale_positions=len(stale),
                               stale_weight=float(sum(book.shares[c]*v['price'] for c,v in stale.items())/nav),
                               max_stale_days=max((v['stale_days'] for v in stale.values()),default=0)))
            positions.extend(dict(date=day, ts_code=c, units=str(q),
                                  sellable=str(book.sellable.get(c,D(0))), price=str(prices[c]),
                                  price_as_of=stale[c]['price_as_of'] if c in stale else day,
                                  stale=c in stale)
                             for c,q in book.shares.items())
            stale_rows.extend(dict(date=day, ts_code=c, units=str(book.shares[c]),
                                   price=str(v['price']), price_as_of=v['price_as_of'],
                                   stale_days=v['stale_days'], weight=float(book.shares[c]*v['price']/nav))
                              for c,v in stale.items())
            if i % rebalance_days == 0 and i+1 < len(days):
                # Skip unavailable candidates causally, never remove the ETF
                # retroactively across history or discard its held units.
                selection = [c for c in candidates[day] if c in market[day] and market[day][c]['valid']]
                if not selection:
                    diagnostics.append(dict(date=day, reason='invalid_or_empty_candidates'))
                    continue
                planned = plan_orders_with_diagnostics(book, tuple(selection), prices, rules,
                                                       cost, day, days[i+1])
                pending = planned.orders
                orders.extend(asdict(o) for o in pending)
                diagnostics.extend(dict(x, date=day) for x in planned.diagnostics)
        except Exception as exc:
            failed = dict(date=day.isoformat(), type=type(exc).__name__, message=str(exc))
            break
    return dict(ledger=ledger, positions=positions, orders=orders, fills=fills,
                diagnostics=diagnostics, stale_valuations=stale_rows, failure=failed,
                max_reconciliation_error=str(max_error))


def _frame(records):
    # Persist exact Decimal values as strings for independent ledger replay.
    return pl.DataFrame([{k:str(v) if isinstance(v,D) else v for k,v in r.items()}
                         for r in records], infer_schema_length=None) if records else pl.DataFrame()


def prepare_candidates(training, days, receipt):
    def load(name):
        p=training/name
        if sha256(p) != receipt['files'][name]: raise ValueError('training artifact changed: '+name)
        return pl.read_parquet(p)
    features=load('features.parquet').filter(pl.col('signal_date').is_in(days))
    pools={key[0]:g.filter((pl.col('valid_count')>=22)&pl.col('ret_20').is_finite())
           for key,g in features.partition_by('signal_date', as_dict=True).items()}
    saved=load('forward-candidates.parquet')
    scores=pl.concat([load(f'version-{year}/forward-scores.parquet') for year in (2020,2021,2022)])
    if scores['signal_date'].unique().sort().to_list()!=days: raise ValueError('score calendar mismatch')
    lookup={(r['signal_date'],r['model_id'],r['rule']):r for r in saved.to_dicts()}
    result={s['strategy']:{} for s in build_accounts()}
    audit=[]
    for model in ('huber','mse','lambdarank'):
        groups={k[0]:g for k,g in scores.filter(pl.col('model_id')==model).partition_by('signal_date',as_dict=True).items()}
        prior={r:() for r in ('raw','buffered')}
        for day in days:
            pool=pools[day]
            g=groups[day].filter(pl.col('ts_code').is_in(pool['ts_code'].implode()))
            if set(g['ts_code']) != set(pool['ts_code']): raise ValueError('unequal common pool')
            if g['ts_code'].n_unique()!=g.height or set(g['model_version'])!={day.year-1}:
                raise ValueError('duplicate or nonforward scores')
            for rule in prior:
                chosen=select_candidates(list(g.select('ts_code','raw_score').iter_rows()),prior[rule],rule,10)
                old=lookup[(day,model,rule)]
                if list(chosen['selected'])!=old['selected'] or chosen['valid']!=old['valid']:
                    raise ValueError('saved candidate replay mismatch')
                if chosen['valid']: prior[rule]=chosen['selected']
                result[f'{model}_{rule}'][day]=list(chosen['selected']) if chosen['valid'] else []
                audit.append(dict(date=day,strategy=f'{model}_{rule}',selected=result[f'{model}_{rule}'][day],valid=chosen['valid']))
    for day in days:
        pool=pools[day]
        result['all_pool'][day]=sorted(pool['ts_code'].to_list()) if pool.height>=10 else []
        mom=select_candidates(list(pool.select('ts_code','ret_20').iter_rows()),(),'raw',10)
        result['momentum20'][day]=list(mom['selected']) if mom['valid'] else []
        for strategy in ('all_pool','momentum20'):
            audit.append(dict(date=day,strategy=strategy,selected=result[strategy][day],valid=bool(result[strategy][day])))
    return result, _frame(audit), load('universe-proxy.parquet')


def run(root: Path, config_path: Path, out: Path):
    spec=json.loads(config_path.read_text(encoding='utf-8'))
    if spec['data_certified'] or spec['final_evaluation'] or spec['promotion_allowed']:
        raise ValueError('only uncertified development research is allowed')
    if spec['start']!='2021-01-01' or spec['end']!='2023-12-31': raise ValueError('fixed development interval')
    if spec['costs']!=[.0005,.001] or spec['rebalance_days']!=5: raise ValueError('fixed account matrix')
    training=root/spec['training_run']
    receipt_path=training/'delivery-manifest.json'
    if sha256(receipt_path)!=spec['training_manifest_sha256']: raise ValueError('training receipt changed')
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    research=json.loads((root/'configs/etf-local-research.json').read_text(encoding='utf-8'))
    base_path=root/research['base_protocol']
    source_manifest=root/research['source_manifest']
    for p,h in ((base_path,research['base_protocol_sha256']),(source_manifest,research['source_manifest_sha256'])):
        if sha256(p)!=h: raise ValueError('frozen dependency changed')
    base=yaml.safe_load(base_path.read_text(encoding='utf-8'))
    files=[Path(__file__),root/'scripts/run_etf_research_backtest.py']+list((root/'src/cvar_portfolio/etf').glob('*.py'))
    identity=dict(spec=spec, config_sha256=sha256(config_path),training_manifest_sha256=sha256(receipt_path),
                  implementation={str(p.relative_to(root)):sha256(p) for p in files},
                  dependencies={n:importlib.metadata.version(n) for n in ('numpy','polars','PyYAML')},
                  python=platform.python_version(),data_certified=False)
    out=out.resolve()
    if not out.is_relative_to((root/'artifacts/etf-ranking').resolve()) or out.exists():
        raise ValueError('use a fresh run folder under artifacts/etf-ranking')
    out.mkdir(parents=True)
    atomic_json(out/'run.json',dict(identity,fingerprint=fingerprint(identity)))
    started=clock.perf_counter()
    atomic_json(out/'status.json',dict(status='preparing',data_certified=False))
    manifest=pl.read_csv(source_manifest)
    calendar=sorted({datetime.strptime(Path(str(s).replace('\\','/')).name[:8],'%Y%m%d').date() for s in manifest['path']})
    days=[d for d in calendar if date(2021,1,1)<=d<=date(2023,12,31)]
    next_date=dict(zip(calendar[:-1],calendar[1:]))
    candidates, candidate_audit, universe=prepare_candidates(training,days,receipt)
    candidate_audit.write_parquet(out/'candidates.parquet')
    print('Candidate replay passed; reading development prices only',flush=True)
    quotes=read_quotes(Path(base['source_root']),source_manifest,days[0],days[-1])
    quotes=quotes.join(universe.select('trade_date','ts_code','event_isolated'),on=['trade_date','ts_code'],how='left',validate='1:1')
    market={}
    for key,g in quotes.partition_by('trade_date',as_dict=True).items():
        market[key[0]]={}
        for r in g.iter_rows(named=True):
            valid=r['close'] is not None and r['adj_factor'] is not None and r['close']>0 and r['adj_factor']>0 and not r['event_isolated']
            price=D(str(r['close']))*D(str(r['adj_factor'])) if valid else D(0)
            market[key[0]][r['ts_code']]=dict(price=price,valid=bool(valid),tradable=bool(valid and r['volume_lots']>0 and r['amount_cny']>0))
    del quotes,universe
    metrics,completed,failures=[],[],[]
    aligned=pl.DataFrame({'date':days})
    for spec_account in build_accounts():
        aid=spec_account['account_id']; folder=out/aid; folder.mkdir()
        print('Account '+aid,flush=True)
        result=simulate(days,next_date,market,candidates[spec_account['strategy']],D(str(spec_account['cost'])),D(spec['initial_cash']),D(spec['unit_lot']),
                        missing_policy=spec['missing_held_valuation'])
        for key in ('ledger','positions','orders','fills','diagnostics','stale_valuations'): _frame(result[key]).write_parquet(folder/(key+'.parquet'))
        atomic_json(folder/'summary.json',dict(spec_account,failure=result['failure'],days=len(result['ledger']),
                    max_reconciliation_error=result['max_reconciliation_error'],data_certified=False))
        if result['failure']:
            failures.append(dict(account_id=aid,**result['failure'])); print(result['failure'],flush=True); continue
        completed.append(aid)
        ledger=_frame(result['ledger'])
        returns=daily_net_returns(spec['initial_cash'],ledger['nav'].to_numpy())
        ledger=ledger.with_columns(pl.Series('net_return',returns))
        ledger.write_parquet(folder/'ledger.parquet')
        aligned=aligned.with_columns(pl.Series(aid,returns))
        for period in ('development','2021','2022','2023'):
            frame=ledger if period=='development' else ledger.filter(pl.col('date').dt.year()==int(period))
            r=frame['net_return'].to_numpy()
            stats=summarize_returns(r,spec['initial_cash'])
            nav_before=frame['nav'].to_numpy()/(1+r)
            metrics.append(dict(account_id=aid,period=period,days=len(r),**stats,
                 annualized_volatility=float(np.std(r,ddof=1)*np.sqrt(252)),
                 total_return=float(np.expm1(np.log1p(r).sum())),mean_exposure=frame['exposure'].mean(),
                 fees=frame['fees'].sum(),rejects=frame['rejects'].sum(),
                 stale_valuation_days=frame.filter(pl.col('stale_positions')>0).height,
                 stale_position_days=frame['stale_positions'].sum(),
                 max_stale_days=frame['max_stale_days'].max(),max_stale_weight=frame['stale_weight'].max(),
                 annualized_gross_turnover=float(np.sum(frame['traded_notional'].to_numpy()/nav_before)*252/len(r)),
                 data_certified=False))
        atomic_json(out/'status.json',dict(status='accounts_running',completed=completed,failures=failures,data_certified=False))
    _frame(metrics).write_csv(out/'metrics.csv'); aligned.write_parquet(out/'aligned-returns.parquet')
    pairs=[]
    for cost in (5,10):
        for model in ('huber','mse','lambdarank'):
            for rule in ('raw','buffered'):
                for benchmark in ('all_pool','momentum20'):
                    pairs.append((f'{model}_{rule}_{cost}bp',f'{benchmark}_{cost}bp'))
            pairs.append((f'{model}_buffered_{cost}bp',f'{model}_raw_{cost}bp'))
    pairs=[p for p in pairs if all(a in completed for a in p)]
    if pairs:
        intervals=[]
        for period in ('development','2021','2022','2023'):
            print('Paired bootstrap '+period,flush=True)
            frame=aligned if period=='development' else aligned.filter(pl.col('date').dt.year()==int(period))
            cfg=dict(base,expected_dates=[d for d in days if period=='development' or d.year==int(period)],period=period)
            intervals.append(paired_intervals(frame,pairs,cfg).rename({'status':'statistical_sufficiency'}).with_columns(pl.lit(False).alias('data_certified')))
        pl.concat(intervals).write_csv(out/'paired-intervals.csv')
    summary=dict(status='completed' if not failures else 'incomplete',completed=completed,failures=failures,
                 first_date=days[0],last_date=days[-1],days=len(days),wall_seconds=clock.perf_counter()-started,
                 candidate_replay='exact',data_certified=False,final_prices_read=False,promotion=False)
    atomic_json(out/'summary.json',summary);atomic_json(out/'status.json',summary)
    atomic_json(out/'delivery-manifest.json',dict(data_certified=False,files={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}))
    print(json.dumps(summary,default=str,ensure_ascii=False),flush=True)
    return summary
