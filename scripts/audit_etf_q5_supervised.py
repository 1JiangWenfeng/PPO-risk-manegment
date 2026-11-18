"""Saved-artifact verification and development-only paired comparisons."""
from pathlib import Path
from datetime import datetime,date
from decimal import Decimal as D
from collections import defaultdict
import sys,json,argparse
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import sha256,atomic_json
from cvar_portfolio.etf.data import read_quotes
from cvar_portfolio.etf.statistics import paired_intervals


def audit(run):
    receipt=json.loads((run/'delivery-manifest.json').read_text(encoding='utf-8'))
    for name,h in receipt['files'].items():assert sha256(run/name)==h,name
    identity=json.loads((run/'run.json').read_text(encoding='utf-8'));spec=identity['spec']
    for name,h in identity['implementation'].items():assert sha256(ROOT/name)==h,name
    assert sha256(ROOT/'configs/etf-q5-supervised.json')==identity['config_sha256']
    scores=pl.read_parquet(run/'forward-scores.parquet');keys=pl.read_parquet(run/'sample-keys.parquet')
    assert scores.filter(pl.col('signal_date').dt.year()!=pl.col('model_version')+1).is_empty()
    assert scores['signal_date'].max()<date(2024,1,1)
    assert not scores.select(pl.struct('signal_date','ts_code','model_id').is_duplicated().any()).item()
    pivot=scores.pivot(on='model_id',index=['signal_date','ts_code'],values='raw_score')
    assert np.allclose(pivot['ensemble'],.375*pivot['lgb']+.375*pivot['xgb']+.25*pivot['mlp'],rtol=0,atol=1e-15)
    baseline=ROOT/'artifacts/etf-ranking/research-backtest-skip-missing-20261118-v2'
    assert sha256(baseline/'delivery-manifest.json')=='7ef6f1321e6d68b7173b638fae6cce6aeb5e97badbfb34919917c30bec7315b9'
    old=json.loads((baseline/'delivery-manifest.json').read_text(encoding='utf-8'))
    for name in ('aligned-returns.parquet','metrics.csv'):assert sha256(baseline/name)==old['files'][name]
    source=ROOT/spec['source_manifest'];assert sha256(source)==spec['source_manifest_sha256']
    calendar=sorted({datetime.strptime(Path(s.replace('\\','/')).name[:8],'%Y%m%d').date() for s in pl.read_csv(source)['path']});next_day=dict(zip(calendar[:-1],calendar[1:]));days=[d for d in calendar if date(2021,1,1)<=d<=date(2023,12,31)]
    quotes=read_quotes(Path(spec['source_root']),source,days[0],days[-1]);lookup={(r['trade_date'],r['ts_code']):r for r in quotes.iter_rows(named=True)}
    causal={}
    for k,frame in quotes.partition_by('ts_code',as_dict=True).items():
        observed=set(frame['trade_date']);prior=None
        for d in days:
            if d in observed:prior=d
            if prior:causal[d,k[0]]=prior
    records=[];maximum=metric_error=0.;fills_total=stale_total=0
    metrics=pl.read_csv(run/'backtest-metrics.csv');saved_returns=pl.read_parquet(run/'daily-returns.parquet')
    for folder in sorted((run/'backtest').iterdir()):
        name=folder.name;cost=D(name.rsplit('_',1)[1][:-2])/10000
        ledger=pl.read_parquet(folder/'ledger.parquet');positions=pl.read_parquet(folder/'positions.parquet');fills=pl.read_parquet(folder/'fills.parquet');orders=pl.read_parquet(folder/'orders.parquet')
        assert ledger['date'].to_list()==days
        assert orders.filter(pl.col('execute_date')<=pl.col('signal_date')).is_empty()
        byday=defaultdict(list);pday=defaultdict(dict)
        for f in fills.iter_rows(named=True):byday[f['date']].append(f)
        for p in positions.iter_rows(named=True):pday[p['date']][p['ts_code']]=p
        held=defaultdict(lambda:D(0));sellable=defaultdict(lambda:D(0));mature=defaultdict(list);cash=D(spec['initial_cash']);previous=float(cash);rets=[];stale_count=0
        for row in ledger.iter_rows(named=True):
            day=row['date']
            for c,q in mature[day]:sellable[c]+=q
            fees=D(0)
            for f in byday[day]:
                c=f['ts_code'];assert f['execute_date']==day and next_day[f['signal_date']]==day
                if f['status']!='filled':assert D(f['fee'])==D(f['notional'])==0;continue
                q=D(f['quantity']);raw=lookup[day,c];p=D(str(raw['close']))*D(str(raw['adj_factor']));assert p==D(f['price']);amount=q*p;fee=amount*cost
                assert raw['volume_lots']>0 and raw['amount_cny']>0 and amount==D(f['notional']) and fee==D(f['fee'])
                if f['side']=='buy':
                    assert cash>=amount+fee;cash-=amount+fee;held[c]+=q;mature[next_day[day]].append((c,q))
                else:
                    assert q<=sellable[c] and q<=held[c];cash+=amount-fee;held[c]-=q;sellable[c]-=q
                fees+=fee
            recorded=pday[day];assert {c:q for c,q in held.items() if q}=={c:D(p['units']) for c,p in recorded.items()};nav=cash
            for c,p in recorded.items():
                asof=p['price_as_of'];assert asof<=day
                if p['stale']:
                    assert (day,c) not in lookup and asof==causal[day,c]
                    assert not any(f['ts_code']==c and f['status']=='filled' for f in byday[day]);stale_count+=1
                else:assert asof==day
                raw=lookup[asof,c];price=D(str(raw['close']))*D(str(raw['adj_factor']));assert price==D(p['price']);assert sellable[c]==D(p['sellable']);nav+=held[c]*price
            err=max(abs(float(nav)-row['nav']),abs(float(cash)-row['cash']),abs(float(fees)-row['fees']));maximum=max(maximum,err);assert err<1e-6
            rets.append(float(nav)/previous-1);previous=float(nav)
        r=np.array(rets);stored=saved_returns.filter(pl.col('account')==name).sort('date')['net_return'].to_numpy();assert np.array_equal(r,stored)
        for stated in metrics.filter(pl.col('account')==name).iter_rows(named=True):
            subset=r if stated['period']=='all' else r[np.array([d.year==int(stated['period']) for d in days])];n=len(subset);tail=.05*n;loss=np.sort(-subset)[::-1];path=np.r_[1.,np.cumprod(1+subset)]
            checks=dict(sharpe=float(subset.mean()/subset.std(ddof=1)*np.sqrt(252)),cvar_loss=float(loss@(np.clip(tail-np.arange(n),0,1)/tail)),annualized_return=float(path[-1]**(252/n)-1),max_drawdown=float(min(path/np.maximum.accumulate(path)-1)))
            for k,v in checks.items():metric_error=max(metric_error,abs(v-stated[k]));assert abs(v-stated[k])<1e-10
        fills_total+=fills.height;stale_total+=stale_count;records.append(dict(account=name,days=len(days),mean_exposure=ledger['exposure'].mean(),stale_position_days=stale_count,rejects=int(ledger['rejects'].sum()),fees=ledger['fees'].sum()))
    audit_dir=run/'audit';audit_dir.mkdir(exist_ok=False);pl.DataFrame(records).write_csv(audit_dir/'accounts.csv')
    # One predeclared comparison family: ensemble vs all-pool and both old models.
    current=saved_returns.pivot(on='account',index='date',values='net_return').sort('date');oldret=pl.read_parquet(baseline/'aligned-returns.parquet');oldret=oldret.rename({c:'old_'+c for c in oldret.columns if c!='date'});aligned=current.join(oldret,on='date',how='inner',validate='1:1')
    pairs=[(f'ensemble_{rule}_{cost}bp',f'old_{benchmark}_{cost}bp') for rule in ('raw','buffered') for cost in (5,10) for benchmark in ('all_pool','huber_buffered','lambdarank_buffered','momentum20')]
    intervals=paired_intervals(aligned,pairs,dict(expected_dates=days,period='development'));intervals.write_csv(audit_dir/'paired-intervals.csv')
    # Return labels are only used for descriptive score diagnostics, never for weights.
    label=keys.filter(pl.col('label_valid')==True).select('signal_date','ts_code','return_5d');joined=scores.join(label,on=['signal_date','ts_code'],how='inner');ic=[]
    from scipy.stats import spearmanr
    for group,g in joined.partition_by(['signal_date','model_id'],as_dict=True).items():
        if g.height>=10 and g['raw_score'].n_unique()>1 and g['return_5d'].n_unique()>1:ic.append(dict(date=group[0],model_id=group[1],rank_ic=float(spearmanr(g['raw_score'],g['return_5d']).statistic)))
    pl.DataFrame(ic).write_csv(audit_dir/'daily-rank-ic.csv')
    result=dict(status='passed',accounts=len(records),forward_score_rows=scores.height,fill_or_reject_records=fills_total,stale_position_days=stale_total,max_cash_nav_fee_error=maximum,max_metric_error=metric_error,paired_rows=intervals.height,data_certified=False,source_receipt_sha256=sha256(run/'delivery-manifest.json'),audit_implementation_sha256=sha256(Path(__file__)))
    atomic_json(audit_dir/'verification.json',result);atomic_json(audit_dir/'manifest.json',dict(files={p.name:sha256(p) for p in audit_dir.iterdir() if p.is_file()}));print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();audit(ROOT/a.run)
