"""Small independent post-listing benchmark; does not load stock training caches."""
import argparse
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from run_five_state_budget import equal_replay,joint,read,save_json,digest,ROOT
import run_equal25_a500_benchmark as equal
import compare_a500_five_methods as compare
from audit_causal_old_account import benchmark_audit
from audit_five_state_emergencies import audit_contract_cashflows
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.multiasset_ppo.joint_market import read_gold
from cvar_portfolio.treasury_top10.data import load_market


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    paths=[ROOT.parent/'数据'/n for n in ('02_国债资产.zip','03_黄金资产.zip','01_A500_Index_Daily.xlsx')]
    before={str(p):digest(p) for p in paths}
    bonds=load_market(paths[0]);dates=np.array([int(pd.Timestamp(d).strftime('%Y%m%d')) for d in bonds.dates])
    book=load_workbook(paths[2],read_only=True,data_only=True)
    index={int(r[0].strftime('%Y%m%d')):float(r[5]) for r in book['A500_Index_Daily'].values if isinstance(r[0],datetime)};book.close()
    prices=np.array([index.get(int(d),np.nan) for d in dates])
    gold=read_gold(paths[1],dates)
    m=SimpleNamespace(bonds=SimpleNamespace(market=bonds),dates=dates,spot=gold,ready=lambda d:True)
    joint.BEGIN=20241021;joint.END=20260930
    periods=np.flatnonzero((dates>=joint.BEGIN)&(dates<=joint.END))
    signals,_=calendar(dates,joint.BEGIN,joint.END,m.ready)
    assert dates[signals[0]-1]==20241017 and dates[signals[0]+1]==20241021
    equal.accounting_audit=lambda path:benchmark_audit(path,len(periods))
    report,nav=equal_replay(m,out,prices)
    report['decisions']=len(signals)
    ledger=[json.loads(s) for s in (out/'equal25/ledger.jsonl').open(encoding='utf-8')]
    bm=equal.BenchmarkMarket(bonds,dates,prices,gold)
    report['contract_cashflow_audit']=audit_contract_cashflows(ledger,bm)
    first=ledger[0]
    spread=sum(t['filled_delta']*(first['markets'][t['code']]-t['price']) for t in first['trades'])
    assert abs(first['return_net']-(spread-first['fee'])/1e8)<1e-10
    report['initial_trade_to_valuation_pnl']=spread
    steps=[json.loads(s) for s in (out/'equal25/decisions.jsonl').open(encoding='utf-8')]
    assert min(s['cutoff'] for s in steps)>=20241015
    assert all(s['account_cutoff']==s['cutoff'] for s in steps)
    save_json(out/'equal25/complete.json',report)
    p=prices[periods];a=compare.summary(compare.benchmark_rows(dates[periods],p/p[0]*1e8))
    for v in [a['full'],*a['annual'].values()]:v['risk_breach_days']=None
    save_json(out/'comparison.json',dict(equal25=report,a500=a))
    pd.DataFrame(dict(date=np.r_[dates[periods[0]-1],dates[periods]],equal25=np.r_[1.,nav],a500=np.r_[1.,p/p[0]])).to_csv(out/'normalized-nav.csv',index=False,encoding='utf-8-sig')
    save_json(out/'source.json',dict(inputs=before,listing_date=20241015,first_signal=20241018,cutoff=20241017,
        first_execution=20241021,listing_source='https://www.szse.cn/disclosure/notice/t20241010_609897.html',
        instrument='A500 price-index synthetic exposure, not ETF execution',independent_initial_cash=1e8,
        cost_per_side=.001,days=len(periods),decisions=len(signals),full_account_t_minus_1=True))
    assert all(digest(Path(p))==sha for p,sha in before.items())
    save_json(out/'complete.json',dict(status='completed_research_unverified',files={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}))
    print(json.dumps(dict(days=len(periods),decisions=len(signals),equal25=report['full'],a500=a['full']),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.output.resolve())
