"""Independent fill/position replay and missing-price diagnosis (no imputation)."""
import argparse
from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal as D
import json
from pathlib import Path
import sys

import numpy as np
import polars as pl
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import atomic_json,sha256
from cvar_portfolio.etf.data import read_quotes


def audit(run):
    receipt=json.loads((run/'delivery-manifest.json').read_text(encoding='utf-8'))
    for name,digest in receipt['files'].items():
        assert sha256(run/name)==digest, name
    identity=json.loads((run/'run.json').read_text(encoding='utf-8'))
    for name,digest in identity['implementation'].items():
        assert sha256(ROOT/name)==digest,name
    carry=identity['spec']['missing_held_valuation']=='carry_last_observed_no_trading'
    config_name='etf-research-backtest-skip-missing.json' if carry else 'etf-research-backtest.json'
    assert sha256(ROOT/'configs'/config_name)==identity['config_sha256']
    summary=json.loads((run/'summary.json').read_text(encoding='utf-8'))
    cfg=json.loads((ROOT/'configs/etf-local-research.json').read_text(encoding='utf-8'))
    manifest=ROOT/cfg['source_manifest']
    assert sha256(manifest)==cfg['source_manifest_sha256']
    base=yaml.safe_load((ROOT/cfg['base_protocol']).read_text(encoding='utf-8'))
    calendar=sorted({datetime.strptime(Path(s.replace('\\','/')).name[:8],'%Y%m%d').date()
                     for s in pl.read_csv(manifest)['path']})
    next_date=dict(zip(calendar[:-1],calendar[1:]))
    calendar=[d for d in calendar if date(2021,1,1)<=d<=date(2023,12,31)]
    quote=read_quotes(Path(base['source_root']),manifest,calendar[0],calendar[-1])
    quote_by_key={(r['trade_date'],r['ts_code']):r for r in quote.iter_rows(named=True)}
    # A forward-only lookup; never use the first quote after a missing day.
    causal_asof={}
    for key,frame in quote.partition_by('ts_code',as_dict=True).items():
        observed=set(frame['trade_date']); previous=None
        for day in calendar:
            if day in observed: previous=day
            if previous is not None: causal_asof[(day,key[0])]=previous
    records=[]; maximum=0.; total_fills=0; total_orders=0
    for folder in sorted(run.iterdir()):
        if not folder.is_dir() or not (folder/'ledger.parquet').exists(): continue
        info=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        ledger=pl.read_parquet(folder/'ledger.parquet').to_dicts()
        positions=pl.read_parquet(folder/'positions.parquet').to_dicts()
        fills=pl.read_parquet(folder/'fills.parquet').to_dicts()
        orders=pl.read_parquet(folder/'orders.parquet').to_dicts()
        cash=D(1000000); held=defaultdict(lambda:D(0)); sellable=defaultdict(lambda:D(0))
        maturities=defaultdict(list)
        fills_by_day=defaultdict(list); positions_by_day=defaultdict(dict)
        for f in fills: fills_by_day[f['date']].append(f)
        for p in positions: positions_by_day[p['date']][p['ts_code']]=p
        order_by_id={o['order_id']:o for o in orders}
        assert len(order_by_id)==len(orders) and len({f['order_id'] for f in fills})==len(fills)
        assert [r['date'] for r in ledger]==calendar[:len(ledger)]
        prev=1000000.; ret=[]; fees=0.; turnover=0.; rejects=0
        for row in ledger:
            day=row['date']; dayfees=D(0); notional=D(0)
            for code,q in maturities[day]: sellable[code]+=q
            todays=fills_by_day[day]
            assert todays==sorted(todays,key=lambda f:(f['side']=='buy',f['ts_code'],f['order_id']))
            for f in todays:
                o=order_by_id[f['order_id']]
                assert all(f[k]==o[k] for k in ('signal_date','execute_date','ts_code','side','quantity'))
                assert next_date[f['signal_date']]==day
                if f['status']!='filled':
                    assert D(f['notional'])==D(f['fee'])==0; rejects+=1; continue
                code=f['ts_code']; q=D(f['quantity']); price=D(f['price'])
                raw=quote_by_key[(day,code)]
                assert price==D(str(raw['close']))*D(str(raw['adj_factor']))
                amount=q*price; fee=amount*D(str(info['cost']))
                assert amount==D(f['notional']) and fee==D(f['fee'])
                if f['side']=='buy':
                    assert amount+fee<=cash
                    cash-=amount+fee; held[code]+=q; maturities[next_date[day]].append((code,q))
                else:
                    assert q<=sellable[code] and q<=held[code]
                    cash+=amount-fee; held[code]-=q; sellable[code]-=q
                dayfees+=fee; notional+=amount
            recorded=positions_by_day[day]
            assert {c:q for c,q in held.items() if q}=={c:D(p['units']) for c,p in recorded.items()}
            nav=cash
            stale_value=D(0); stale_count=0
            for c,p in recorded.items():
                asof=p.get('price_as_of',day)
                assert asof<=day
                if asof!=day:
                    assert carry and (day,c) not in quote_by_key
                    assert causal_asof[(day,c)]==asof
                    assert p['stale'] is True
                    assert not any(f['ts_code']==c and f['status']=='filled' for f in todays)
                    stale_count+=1
                raw=quote_by_key[(asof,c)]; price=D(str(raw['close']))*D(str(raw['adj_factor']))
                assert price==D(p['price'])
                nav+=held[c]*price
                if asof!=day: stale_value+=held[c]*price
                assert sellable[c]==D(p['sellable'])
            if 'stale_positions' in row:
                assert row['stale_positions']==stale_count
                assert abs(row['stale_weight']-float(stale_value/nav))<1e-12
            error=max(abs(float(nav)-row['nav']),abs(float(cash)-row['cash']),abs(float(dayfees)-row['fees']))
            maximum=max(maximum,error); assert error<1e-6
            ret.append(float(nav)/prev-1); turnover+=float(notional)/prev
            prev=float(nav); fees+=float(dayfees)
        failure=info['failure']
        if failure:
            failed_date=date.fromisoformat(failure['date'])
            code=failure['message'].split(': ')[-1]
            assert held[code]>0
            # All first failures in v1 are genuinely absent source rows.
            assert (failed_date,code) not in quote_by_key
        records.append(dict(account_id=folder.name,complete=not bool(failure),days=len(ledger),
                            first_date=ledger[0]['date'],last_date=ledger[-1]['date'],
                            partial_total_return=prev/1000000-1,mean_exposure=float(np.mean([x['exposure'] for x in ledger])),
                            fees=fees,rejected_orders=rejects,orders=len(orders),fills=len(fills),
                            gross_turnover=turnover,failed_date=failure['date'] if failure else None,
                            failed_code=code if failure else None,data_certified=False))
        total_fills+=len(fills);total_orders+=len(orders)
    audit_dir=run/'audit'
    audit_dir.mkdir(exist_ok=False)
    pl.DataFrame(records).write_csv(audit_dir/'partial-accounts.csv')
    missing=[]
    unique={(r['failed_date'],r['failed_code']) for r in records if r['failed_date']}
    for daytext,code in sorted(unique):
        day=date.fromisoformat(daytext)
        frame=quote.filter(pl.col('ts_code')==code).sort('trade_date')
        before=frame.filter(pl.col('trade_date')<day).tail(1).to_dicts()[0]
        after=frame.filter(pl.col('trade_date')>day).head(1).to_dicts()[0]
        missing.append(dict(missing_date=day,ts_code=code,previous_date=before['trade_date'],
                            next_date=after['trade_date'],previous_close=before['close'],next_close=after['close'],
                            previous_factor=before['adj_factor'],next_factor=after['adj_factor'],
                            previous_proxy=before['close']*before['adj_factor'],next_proxy=after['close']*after['adj_factor'],
                            source_reason='row_absent; cause not certified',future_rows_used_only_for_diagnosis=True))
    pl.DataFrame(missing).write_csv(audit_dir/'first-missing-quotes.csv')
    candidates=pl.read_parquet(run/'candidates.parquet')
    codes=set(candidates['selected'].explode(empty_as_null=True).drop_nulls().to_list())
    gaps=[]
    for key,frame in quote.filter(pl.col('ts_code').is_in(sorted(codes))).partition_by('ts_code',as_dict=True).items():
        observed=set(frame['trade_date'].to_list()); first,last=min(observed),max(observed)
        absent=[d for d in calendar if first<d<last and d not in observed]
        if absent: gaps.append(dict(ts_code=key[0],first_observed=first,last_observed=last,missing_days=len(absent),dates=[str(d) for d in absent]))
    pl.DataFrame(gaps).write_parquet(audit_dir/'candidate-interior-gaps.parquet')
    metric_error=0.
    if summary['completed']:
        # Separate formulas, independent of production metrics helpers.
        metrics=pl.read_csv(run/'metrics.csv').to_dicts()
        for stated in metrics:
            frame=pl.read_parquet(run/stated['account_id']/'ledger.parquet')
            nav=frame['nav'].to_numpy(); returns=nav/np.r_[1000000.,nav[:-1]]-1
            if stated['period']!='development':
                returns=returns[np.array([d.year==int(stated['period']) for d in frame['date']])]
            n=len(returns); losses=np.sort(-returns)[::-1]; tail=.05*n
            weights=np.clip(tail-np.arange(n),0,1)/tail
            cvar=float(losses@weights)
            sharpe=float(returns.mean()/returns.std(ddof=1)*np.sqrt(252))
            path=np.r_[1.,np.cumprod(1+returns)]
            checks={'sharpe':sharpe,'cvar_loss':cvar,'total_return':path[-1]-1,
                    'annualized_return':path[-1]**(252/n)-1,
                    'annualized_volatility':returns.std(ddof=1)*np.sqrt(252),
                    'max_drawdown':min(path/np.maximum.accumulate(path)-1)}
            for k,value in checks.items():
                metric_error=max(metric_error,abs(value-stated[k]))
                assert abs(value-stated[k])<1e-10,(stated['account_id'],k)
        intervals=pl.read_csv(run/'paired-intervals.csv')
        assert intervals.height==720 and set(intervals['mean_block'])=={10.,20.,40.}
        assert intervals['valid_repeats'].min()>=950
    result=dict(status='passed',data_certified=False,backtest_status=summary['status'],
                audited_accounts=len(records),order_records=total_orders,fill_or_reject_records=total_fills,
                max_cash_nav_fee_error=maximum,distinct_first_failures=len(missing),
                candidate_codes=len(codes),candidate_codes_with_interior_gaps=len(gaps),
                candidate_interior_missing_rows=sum(r['missing_days'] for r in gaps),
                original_receipt_sha256=sha256(run/'delivery-manifest.json'),
                verifier_sha256=sha256(Path(__file__)), no_label_reads=True,no_imputation=not carry,
                missing_policy=identity['spec']['missing_held_valuation'],max_independent_metric_error=metric_error)
    atomic_json(audit_dir/'verification.json',result)
    atomic_json(audit_dir/'manifest.json',dict(files={str(p.relative_to(audit_dir)):sha256(p) for p in audit_dir.iterdir() if p.is_file()},data_certified=False))
    print(json.dumps(result,ensure_ascii=False));print(pl.DataFrame(records))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    p=(ROOT/parser.parse_args().run).resolve()
    if not p.is_relative_to((ROOT/'artifacts/etf-ranking').resolve()): raise ValueError('invalid run path')
    audit(p)
