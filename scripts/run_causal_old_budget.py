"""Repair original report timing, retrain identical PPO, and restart post-launch peers."""
import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import psutil
import torch
from openpyxl import load_workbook
from cvar_portfolio.multiasset_ppo import joint_run as joint, joint_market as jm
from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldMarket,CausalOldPPO,CausalOldHMM,CausalOldFull
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo.data import validate_market_sources
from cvar_portfolio.multiasset_ppo.environment import EXECUTION,calendar,metrics
from cvar_portfolio.multiasset_ppo.training import PPOConfig,train_ppo,load_checkpoint
from run_treasury_reference import read,save_json,digest,status
from report_joint_bond_selection import verify_files
from audit_causal_old_account import account_audit,benchmark_audit
from audit_five_state_emergencies import audit_contract_cashflows
import run_equal25_a500_benchmark as equal
import compare_a500_five_methods as compare
from run_five_state_budget import equal_replay

PRIOR=ROOT/'artifacts/joint-ppo/ten-bp-v4'
BONDS=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
HMM=ROOT/'artifacts/joint-ppo/hmm-five-state-v1'
INITIAL=100_000_000.
LAUNCH=20241015
POST_BEGIN=20241021  # first weekly t+1 execution whose t-1 marks follow launch
OLD_PATHS={'full_q5':PRIOR/'full_q5_10bp/capital_100m/full_q5',
    'hmm_cvar':PRIOR/'hmm_10bp/capital_100m/hmm_cvar',
    'ppo_cvar':PRIOR/'retrained_ppo_10bp/capital_100m/ppo_cvar'}


def evaluate(market,root,label,states,policies,begin):
    folder=root/label;folder.mkdir()
    cls={'full_q5':CausalOldFull,'hmm_cvar':CausalOldHMM,'ppo_cvar':CausalOldPPO,
         'frozen_ppo':CausalOldPPO}[label]
    kwargs=dict(five_states=states) if label=='hmm_cvar' else {}
    env=cls(market,begin,joint.END,label!='full_q5',record_dir=folder,**kwargs)
    obs=env.reset()
    days=np.flatnonzero((market.dates>=begin)&(market.dates<=joint.END))
    assert env.signals[0]+1==days[0], 'fresh account must start at first execution'
    for n,day in enumerate(env.signals,1):
        action=np.zeros(3)
        if label in ('ppo_cvar','frozen_ppo'):
            policy,norm=policies[int(market.dates[day+1])//10000]
            with torch.inference_mode():
                action=policy.act(torch.from_numpy(norm.transform(obs)),deterministic=True)[0].numpy()
        obs,_,_,_=env.step(action)
        if n%20==0 or n==len(env.signals):status(root.parent,'replay',arm=root.name,model=label,done=n,total=len(env.signals))
    report,rows,steps=account_audit(folder,INITIAL,dict(full=metrics(env.daily),annual={}),fee_rate=.001,
        expected_days=len(days),expected_decisions=len(env.signals))
    for step in steps:
        c=step['target']['certificate']
        assert c['account_cutoff']==c['market_cutoff']==step['cutoff']
        assert c['risk_state_count']==3
    ledger=[json.loads(line) for line in (folder/'ledger.jsonl').open(encoding='utf-8')]
    report['cashflow_audit']=audit_contract_cashflows(ledger,market)
    report['independent_cash_start']=True
    nav=[r['nav']/INITIAL for r in ledger]
    save_json(folder/'complete.json',report)
    del env,ledger;gc.collect()
    return report,nav


def table_report(output,comparisons):
    save_json(output/'comparison.json',comparisons)
    pd.DataFrame([dict(arm=a,method=k,period=p,**{x:y for x,y in v.items() if not isinstance(y,(dict,list))})
      for a,r in comparisons.items() for k,s in r.items() for p,v in [('full',s['full']),*s['annual'].items()]]).to_csv(
          output/'metrics.csv',index=False,encoding='utf-8-sig')
    names={**compare.LABELS,'frozen_ppo':'冻结旧PPO，修正输入后回放'}
    lines=['# 旧版风险预算下的信息时点修正与PPO重训','',
      '保留三状态共同风险预算、五状态HMM配置偏好、62维128—64层PPO、28个数值选债因子、每边10bp、50%严格目标换手和旧债只减不加。仅修正完整t−1账户快照及截至当时已出现有效报价的股票数分母。',
      '原评价区间用于与旧版比较；另从2024-10-21全现金独立建立三策略和四类等权账户，均不继承此前持仓。PPO仍沿用同一年度训练检查点。',
      'A500于2024-09-23发布；对应159338ETF于2024-10-15上市。基准继续使用A500价格指数的合成份额，属于工具可用时点之后的指数代理研究，未声称复现ETF成交、分红或跟踪误差。',
      '选择10月21日是为了保留周频：10月18日形成信号、信息截至10月17日、10月21日执行。首日不计入建仓前涨跌；除交易费用外，国债成交全价与当日估值价的差异也计入净值。','']
    for arm,r in comparisons.items():
        lines += [f'## {arm}','']
        for period in ['full','2024','2025','2026']:
            lines += [f'### {period}','','|方法|累计收益|年化收益|波动|夏普|日CVaR95|回撤幅度|','|---|---:|---:|---:|---:|---:|---:|']
            for k,s in r.items():
                v=s['full'] if period=='full' else s['annual'][period]
                lines.append(f"|{names[k]}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|")
            lines.append('')
    lines += ['历史区间已经查看，属于非盲研究比较；不自动晋升，不覆盖原报告或冻结结果。完整手续费、平均持仓与风险超限见JSON。']
    (output/'对比报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    resource=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                  free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resource)
    if resource['available_memory_gib']<5 or resource['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB post-import RAM and 6 GiB disk required')
    cfg=PPOConfig(**read(PRIOR/'protocol.json')['ppo'])
    save_json(output/'protocol.json',dict(ppo=asdict(cfg),initial_capital=INITIAL,cost_per_side=.001,
        risk_states=3,hmm_preference_states=5,ppo_inputs=62,strict_turnover=.5,
        snapshot_cutoff='t-1',denominator='expanding count of observed positive prices',
        training_start=20210104,evaluation=[joint.BEGIN,joint.END],post_launch_evaluation=[POST_BEGIN,joint.END],
        post_launch_independent_cash_start=True,supervised_retrained=False,hmm_retrained=False,
        ppo_retrained=True,benchmark='A500 price-index proxy after ETF launch',
        listing_source='https://www.szse.cn/disclosure/notice/t20241010_609897.html',listing_date=LAUNCH,
        nonblind_research=True,automatic_promotion=False))
    paths=[Path(__file__),ROOT/'scripts/audit_causal_old_account.py',ROOT/'scripts/run_five_state_budget.py',
        ROOT/'scripts/audit_five_state_emergencies.py',ROOT/'scripts/run_equal25_a500_benchmark.py',
        ROOT/'scripts/compare_a500_five_methods.py',*list((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py')),
        *list((ROOT/'src/cvar_portfolio/q5_multiasset').glob('*.py'))]
    code={p.relative_to(ROOT).as_posix():digest(p) for p in paths};save_json(output/'code.json',code)
    save_json(output/'source-check.json',{str(p):verify_files(p) for p in (PRIOR,HMM)})
    save_json(output/'market-source-check.json',validate_market_sources())
    EXECUTION['cost_per_side']=.001;jm._forward_bonds=forward_bonds;joint.BOND=BONDS
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(PRIOR/'inputs.json');save_json(output/'inputs.json',inputs)
    market=CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    states=pd.read_csv(HMM/'five_states.csv').set_index('date')
    for item in read(HMM/'mapping-evidence.json'):
        assert item['fit_cutoff']<item['cutoff']<item['signal']
        states.loc[item['cutoff'],'frozen_preference']=item['mapped']
    # Budget must match the old report on every evaluation date exactly.
    audit=[]
    for line in (OLD_PATHS['hmm_cvar']/'ledger.jsonl').open(encoding='utf-8'):
        r=json.loads(line);day=int(np.searchsorted(market.dates,r['date']))
        b=market.context(day)[-1];assert abs(b-r['budget'])<1e-12
        audit.append(dict(date=r['date'],old=r['budget'],new=b))
    save_json(output/'unchanged-budget.json',dict(status='passed',days=len(audit),checks=audit))
    bindings=read(PRIOR/'annual-boundaries.json');save_json(output/'annual-boundaries.json',bindings)
    # Independent cash feasibility for all training and evaluation signals.
    probe=CausalOldPPO(market,20210104,joint.END,True);checks=[]
    for n,day in enumerate(probe.signals):
        probe.reset();probe.day=int(day);probe._initial_snapshot=probe._snapshot(int(market.dates[day-1]))
        c=probe._target(np.zeros(3))[1]['certificate']
        assert c['target_cvar']<=c['budget']+2e-6 and c['target_turnover']<=.5+2e-6
        checks.append(dict(signal=int(market.dates[day]),budget=c['budget']))
        if n%50==0:status(output,'feasibility',completed=n+1,total=len(probe.signals))
    save_json(output/'preflight.json',dict(status='passed',checks=checks,scope='independent cash starts'))
    del probe;gc.collect()
    old_policies={}
    for year in joint.YEARS:
        p,n,_,payload=load_checkpoint(PRIOR/f'retrained_ppo_10bp/policy-{year}/checkpoint-20.pt',restore_rng=False)
        assert p.observation_dim==62
        old_policies[year]=(p.eval(),n)
    comparisons={'old_report':{k:read(p/'complete.json') for k,p in OLD_PATHS.items()}}
    full=output/'corrected_full_period';full.mkdir();comparisons[full.name]={}
    dates=market.dates[(market.dates>=joint.BEGIN)&(market.dates<=joint.END)]
    navs=pd.DataFrame({'date':np.r_[20231229,dates]})
    for label in ['full_q5','hmm_cvar','frozen_ppo']:
        report,nav=evaluate(market,full,label,states,old_policies,joint.BEGIN)
        comparisons[full.name][label]=report;navs[label]=[1.,*nav];table_report(output,comparisons)
    del old_policies;gc.collect()
    policies={}
    for year in joint.YEARS:
        folder=output/f'policy-{year}'
        env=CausalOldPPO(market,20210104,bindings[str(year)]['last_training_date'],True)
        assert len(env.signals)==bindings[str(year)]['decisions']
        status(output,'train_ppo',year=year,episodes=20,decisions=len(env.signals))
        train_ppo(env,folder,config=cfg)
        assert read(folder/'config.json')['initial_parameter_sha256']==read(PRIOR/f'retrained_ppo_10bp/policy-{year}/config.json')['initial_parameter_sha256']
        p,n,opt,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
        assert p.observation_dim==62 and payload['completed_episodes']==20
        save_json(folder/'complete.json',dict(**bindings[str(year)],parameters=sum(v.numel() for v in p.parameters()),checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
        policies[year]=(p.eval(),n);del env,opt,payload;gc.collect()
    comparisons[full.name]['ppo_cvar'],nav=evaluate(market,full,'ppo_cvar',states,policies,joint.BEGIN)
    navs['ppo_cvar']=[1.,*nav];navs.to_csv(full/'normalized-nav.csv',index=False,encoding='utf-8-sig')
    table_report(output,comparisons)
    post=output/'post_launch_fresh';post.mkdir();comparisons[post.name]={}
    postdays=np.flatnonzero((market.dates>=POST_BEGIN)&(market.dates<=joint.END))
    navs=pd.DataFrame({'date':np.r_[market.dates[postdays[0]-1],market.dates[postdays]]})
    for label in ['full_q5','hmm_cvar','ppo_cvar']:
        comparisons[post.name][label],nav=evaluate(market,post,label,states,policies,POST_BEGIN)
        navs[label]=[1.,*nav];table_report(output,comparisons)
    book=load_workbook(compare.INDEX,read_only=True,data_only=True)
    index={int(r[0].strftime('%Y%m%d')):float(r[5]) for r in book['A500_Index_Daily'].values if isinstance(r[0],datetime)};book.close()
    prices=np.array([index.get(int(d),np.nan) for d in market.dates])
    # Reuse the audited causal benchmark engine; only evaluation bounds change.
    prior_begin=joint.BEGIN;joint.BEGIN=POST_BEGIN
    prior_audit=equal.accounting_audit
    equal.accounting_audit=lambda path:benchmark_audit(path,len(postdays))
    try:report,nav=equal_replay(market,post,prices)
    finally:
        joint.BEGIN=prior_begin
        equal.accounting_audit=prior_audit
    signals,_=calendar(market.dates,POST_BEGIN,joint.END,market.ready)
    report['decisions']=len(signals);report['independent_cash_start']=True
    ledger=[json.loads(s) for s in (post/'equal25/ledger.jsonl').open(encoding='utf-8')]
    report['cashflow_audit']=audit_contract_cashflows(ledger,market)
    assert ledger[0]['date']==POST_BEGIN
    first=ledger[0]
    spread=sum(t['filled_delta']*(first['markets'][t['code']]-t['price']) for t in first['trades'])
    assert abs(first['return_net']-(spread-first['fee'])/INITIAL)<1e-10
    report['initial_trade_to_valuation_pnl']=spread
    assert min(json.loads(s)['cutoff'] for s in (post/'equal25/decisions.jsonl').open(encoding='utf-8'))>=LAUNCH
    save_json(post/'equal25/complete.json',report)
    comparisons[post.name]['equal25']=report;navs['equal25']=[1.,*nav]
    # A500 first-day close is the buy/normalization point: no pre-purchase return.
    p=np.array([index[int(d)] for d in market.dates[postdays]])
    navs['a500']=np.r_[1.,p/p[0]]
    a=compare.summary(compare.benchmark_rows(market.dates[postdays],p/p[0]*INITIAL))
    for v in [a['full'],*a['annual'].values()]:v['risk_breach_days']=None
    comparisons[post.name]['a500']=a
    navs.to_csv(post/'normalized-nav.csv',index=False,encoding='utf-8-sig')
    save_json(output/'benchmark-source.json',dict(path=str(compare.INDEX),sha256=digest(compare.INDEX),listing_url='https://www.szse.cn/disclosure/notice/t20241010_609897.html',listing_date=LAUNCH,first_signal=20241018,first_cutoff=20241017,first_execution=POST_BEGIN))
    table_report(output,comparisons)
    for name,sha in code.items():assert digest(ROOT/name)==sha,name
    status(output,'completed_research_unverified',annual_models=3,post_launch_days=len(postdays))
    save_json(output/'complete.json',dict(status='completed_research_unverified',files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    try:run(a.output)
    except Exception as e:
        save_json(a.output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()))
        status(a.output,'failed',reason=repr(e));raise
