"""Independent direction, cost decomposition and zero-fee metric checks."""
import json,math
from pathlib import Path
import numpy as np,polars as pl
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from cvar_portfolio.etf.artifacts import sha256,atomic_json
r=ROOT/'artifacts/etf-ranking/q5-supervised-20261118-v2';d=ROOT/'artifacts/etf-ranking/q5-loss-diagnosis-20261118-v1'
receipt=json.loads((d/'manifest.json').read_text())
for name,h in receipt['files'].items():assert sha256(d/name)==h
s=pl.read_parquet(r/'forward-scores.parquet');c=pl.read_parquet(r/'candidates.parquet').filter(pl.col('strategy').str.ends_with('_raw'));g={(k[0],k[1]):f for k,f in s.partition_by(['signal_date','model_id'],as_dict=True).items()};count=0
for row in c.iter_rows(named=True):
    f=g[row['date'],row['strategy'][:-4]];expected=f.sort(['raw_score','ts_code'],descending=[True,False]).head(math.ceil(.2*f.height))['ts_code'].to_list();assert row['selected']==expected;count+=1
ls={};maximum=0.;summary=pl.read_csv(d/'zero-cost-summary.csv')
for name,path in [('net',r/'backtest/ensemble_raw_5bp'),('zero',d/'zero-cost-ensemble_raw'),('pool',d/'zero-cost-all_pool')]:
    f=pl.read_parquet(path/'ledger.parquet');nav=f['nav'].to_numpy();ls[name]=nav/np.r_[1e6,nav[:-1]]-1
for strategy in ('ensemble_raw','ensemble_buffered','all_pool'):
    f=pl.read_parquet(d/('zero-cost-'+strategy)/'ledger.parquet');assert f['fees'].sum()==0.;nav=f['nav'].to_numpy();ret=nav/np.r_[1e6,nav[:-1]]-1
    for row in summary.filter(pl.col('account')==strategy).iter_rows(named=True):
        x=ret if row['period']=='all' else ret[np.array([t.year==int(row['period']) for t in f['date']])];n=len(x);wealth=np.r_[1.,np.cumprod(1+x)];loss=np.sort(-x)[::-1];tail=.05*n
        check=dict(annualized_return=wealth[-1]**(252/n)-1,total_return=wealth[-1]-1,sharpe=x.mean()/x.std(ddof=1)*np.sqrt(252),cvar_loss=loss@(np.clip(tail-np.arange(n),0,1)/tail),max_drawdown=min(wealth/np.maximum.accumulate(wealth)-1))
        for k,v in check.items():maximum=max(maximum,abs(v-row[k]));assert abs(v-row[k])<1e-10
x,y=ls['pool'],ls['zero'];beta=np.cov(x,y,ddof=1)[0,1]/np.var(x,ddof=1)
result=dict(status='passed',raw_q5_direction_checks=count,all_highest_scores_selected=True,zero_cost_metric_max_error=maximum,zero_cost_beta_to_same_pool=float(beta),zero_cost_daily_correlation_to_same_pool=float(np.corrcoef(x,y)[0,1]),annual_log_market=float(np.log1p(x).mean()*252),annual_log_relative_zero_cost=float((np.log1p(y)-np.log1p(x)).mean()*252),annual_log_fee_and_execution_effect=float((np.log1p(ls['net'])-np.log1p(y)).mean()*252),annual_log_net=float(np.log1p(ls['net']).mean()*252),implementation_sha256=sha256(Path(__file__)))
assert abs(result['annual_log_market']+result['annual_log_relative_zero_cost']+result['annual_log_fee_and_execution_effect']-result['annual_log_net'])<1e-14
atomic_json(d/'additional-checks.json',result);print(json.dumps(result,indent=2))
