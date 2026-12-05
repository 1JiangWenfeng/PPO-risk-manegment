"""Five-state shared CVaR budget, causal accounts, three policies and two benchmarks."""
import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import numpy as np
import pandas as pd
import psutil
import torch
from openpyxl import load_workbook
from cvar_portfolio.multiasset_ppo import joint_run as joint, joint_market as jm
from cvar_portfolio.multiasset_ppo.environment import EXECUTION, calendar, metrics
from cvar_portfolio.multiasset_ppo.five_state_budget import FiveStateBudgetMarket, FiveBudgetPPO, FiveBudgetHMM, FiveBudgetFull
from cvar_portfolio.multiasset_ppo.five_state_hmm import rolling, FEATURES, PROBABILITIES
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo.data import CACHE, validate_market_sources
from cvar_portfolio.multiasset_ppo.training import PPOConfig, train_ppo, load_checkpoint
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from run_treasury_reference import read, save_json, digest, status
from audit_five_state_budget import account_audit
from report_joint_bond_selection import verify_files
import run_equal25_a500_benchmark as equal
import compare_a500_five_methods as compare

PRIOR = ROOT/'artifacts/joint-ppo/ten-bp-v4'
HMM = ROOT/'artifacts/joint-ppo/hmm-five-state-v1'
BONDS = ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
INITIAL = 100_000_000.

# Approved 2026-11-28 after independently proving the strict 50% conflict.
# Scope is this new process only; frozen historical classes remain strict.
class EmergencyEvidence:
    strict_turnover = False

    def _target(self, latent):
        result = super()._target(latent)
        cert = result[1]['certificate']
        if cert['turnover_relaxed']:
            folder = getattr(self,'emergency_record_dir',None) or self.record_dir
            if folder is not None:
                folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
                snap=self.lagged_snapshot()
                equal.append(folder/'emergency-decisions.jsonl',dict(
                    reset_count=self.reset_count,signal=int(self.market.dates[self.day]),
                    cutoff=snap['date'],previous_state=asdict(snap['state']),
                    latent=np.asarray(latent).tolist(),target_codes=result[2],target=result[1]))
        return result


class EmergencyPPO(EmergencyEvidence,FiveBudgetPPO):
    pass


class EmergencyHMM(EmergencyEvidence,FiveBudgetHMM):
    pass


def evaluate(market, output, label, policies=None):
    folder = output/label
    folder.mkdir()
    cls = {'full_q5':FiveBudgetFull, 'hmm_cvar':EmergencyHMM, 'ppo_cvar':EmergencyPPO}[label]
    env = cls(market, joint.BEGIN, joint.END, label!='full_q5', record_dir=folder)
    obs = env.reset()
    assert len(env.signals)==142
    for n,day in enumerate(env.signals,1):
        action = np.zeros(3)
        if policies:
            policy,norm = policies[int(market.dates[day+1])//10000]
            with torch.inference_mode():
                action = policy.act(torch.from_numpy(norm.transform(obs)), deterministic=True)[0].numpy()
        obs,_,_,_ = env.step(action)
        if n%10==0 or n==1 or n==142:
            status(output,'replay',model=label,completed=n,total=142,date=int(market.dates[env.day]))
    report,rows,steps = account_audit(folder,INITIAL,dict(full=metrics(env.daily),annual={}),fee_rate=.001)
    for s in steps:
        c = s['target']['certificate']
        assert c['account_cutoff']==c['market_cutoff']==s['cutoff']
        assert c['risk_state_count']==5
    save_json(folder/'complete.json', report)
    slim = [json.loads(s) for s in (folder/'ledger.jsonl').open(encoding='utf-8')]
    nav = [r['nav']/INITIAL for r in slim]
    del env,slim
    gc.collect()
    return report,nav


def equal_replay(market, output, index):
    folder=output/'equal25';folder.mkdir()
    bm=equal.BenchmarkMarket(market.bonds.market,market.dates,index,market.spot)
    signals,_=calendar(market.dates,joint.BEGIN,joint.END,market.ready)
    schedule={int(d+1):int(d) for d in signals}
    state=AccountState(int(market.dates[signals[0]]),{},INITIAL,INITIAL)
    snapshots={int(signals[0]-1):state}
    periods=np.flatnonzero((market.dates>=joint.BEGIN)&(market.dates<=joint.END))
    for i in periods:
        date=int(market.dates[i]);order=None
        if i in schedule:
            signal=schedule[i];cutoff=signal-1;s=snapshots[cutoff]
            cols=equal.candidates(market.bonds.market,cutoff)
            held={market.bonds.market.issues[bm.bond_columns[c]]:c for c in s.units if c in bm.bond_columns}
            basket=[held.get(market.bonds.market.issues[j],market.bonds.market.codes[j]) for j in cols]
            target={equal.INDEX:.25,equal.GOLD:.25,**{c:.25/len(basket) for c in basket}}
            codes=sorted(set(target)|set(s.units))
            frozen=AccountState(int(market.dates[signal]),dict(s.units),s.cash,s.previous_nav)
            order=freeze_request(frozen,target,bm.marks(cutoff,codes),date,.25,equal.CFG)
            equal.append(folder/'decisions.jsonl',dict(signal_date=int(market.dates[signal]),
                cutoff=int(market.dates[cutoff]),account_cutoff=int(market.dates[cutoff]),
                candidate_count=len(basket),bond_codes=basket,target=target,order=asdict(order)))
        from types import SimpleNamespace
        adjusted,flows=JointEnvironment._cashflows(SimpleNamespace(market=bm,state=state),int(i))
        codes=sorted(set(adjusted.units)|(set(order.delta) if order else set()))
        marks,close,buy,sell=bm.trading(int(i),codes)
        fill=execute_order(adjusted,order,marks,buy,sell,date,equal.CFG,execution_prices=close)
        previous=state.previous_nav
        state=AccountState(date,{c:u for c,u in fill.state.units.items() if u>0},fill.state.cash,fill.state.previous_nav)
        nav,w=mark_weights(state,marks)
        cats=[w.get(equal.INDEX,0.),math.fsum(v for c,v in w.items() if c not in (equal.INDEX,equal.GOLD)),w.get(equal.GOLD,0.),state.cash/nav]
        equal.append(folder/'ledger.jsonl',dict(date=date,nav=nav,cash=state.cash,return_net=nav/previous-1,
            fee=fill.ledger['fees'],categories=cats,units=state.units,markets=marks,trades=list(fill.orders),cashflows=flows))
        snapshots[int(i)]=state
        snapshots={k:v for k,v in snapshots.items() if k>=i-2}
    rows,error=equal.accounting_audit(folder/'ledger.jsonl')
    report=equal.summarize(rows)
    for v in [report['full'],*report['annual'].values()]:v['risk_breach_days']=None
    report.update(max_ledger_residual=error,decisions=142,final_nav=rows[-1]['nav'])
    save_json(folder/'complete.json',report)
    return report,[r['nav']/INITIAL for r in rows]


def write_results(output,results,navs):
    save_json(output/'comparison.json',results)
    pd.DataFrame([dict(method=k,period=p,**{a:b for a,b in v.items() if not isinstance(b,(dict,list))})
        for k,r in results.items() for p,v in [('full',r['full']),*r['annual'].items()]]).to_csv(
        output/'metrics.csv',index=False,encoding='utf-8-sig')
    navs.to_csv(output/'normalized-nav.csv',index=False,encoding='utf-8-sig')
    lines=['# 五状态共同风险预算：三模型与两基准比较','',
        '样本外评价：2024-01-02—2026-09-30，666日；每边10bp，PPO年度扩展训练，五状态概率输入、128—64隐藏层。',
        '股票与28数值因子国债的历史前向评分复用；HMM重新按月拟合。账户头寸、现金、风险及未成交信息统一截至t−1，t+1执行。',
        '风险情景概率及参照股比均采用五状态，原预警与单股上限保留。旧债只减不加；通常目标换手上限50%，仅无解时提高至满足原预算的最小必要值，并保存证明。',
        'A500为不扣费的价格指数；四类等权使用其合成份额。2024-09-23发布前区间是历史回溯参照，不视为当时可投资产品。',
        '本轮同时修正账户快照与PPO历史候选池分母，并同步五状态输入；与旧报告的差异不能全部归因于预算。评价历史已多轮查看，属于非盲历史研究。','']
    for period,title in [('full','全期'),('2024','2024年'),('2025','2025年'),('2026','2026年截至9月30日')]:
        lines += [f'## {title}','','|方法|区间收益|年化收益|波动率|夏普|日CVaR95|最大回撤|Calmar|月胜率|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for key in compare.LABELS:
            if key not in results:continue
            v=results[key]['full'] if period=='full' else results[key]['annual'][period]
            lines.append(f"|{compare.LABELS[key]}|{v['cumulative_return']:.2%}|{v['annual_return']:.2%}|{v['volatility']:.2%}|{v['sharpe']:.4f}|{v['cvar95']:.4%}|{v['maximum_drawdown']:.2%}|{v['calmar']:.4f}|{v['monthly_win_rate']:.2%}|")
        lines.append('')
    lines += ['夏普以零无风险利率、252日年化；日CVaR取最差5%日损失的分数尾部均值。更多指标、费用与持仓见metrics.csv及comparison.json。',
              '目标CVaR和换手约束在决策时成立；成交与持有期间价格变化后的风险另行登记。']
    (output/'对比报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: need 5 GiB RAM after imports and 6 GiB disk')
    cfg=PPOConfig(**read(PRIOR/'protocol.json')['ppo'])
    protocol=dict(cost_per_side=.001,initial_capital=INITIAL,risk_states=5,ppo_inputs=64,
        ppo=asdict(cfg),training_start=20210104,evaluation=[joint.BEGIN,joint.END],
        cutoff='entire decision snapshot t-1; t+1 execution',supervised_retrained=False,
        hmm_retrained=True,ppo_retrained=True,stock_anchors=[1,.8,.6,.4,.2],
        preserved=['original red alerts','single-stock caps','old-bonds-reduce-only'],
        turnover_rule='50% normally; only certified infeasibility permits minimum necessary turnover plus 1e-9 solver margin',
        emergency_rule_user_approved=True,original_budget_never_relaxed=True,
        historical_nonblind=True,a500_prelaunch='retrospective reference only',automatic_promotion=False)
    save_json(output/'protocol.json',protocol)
    paths=[Path(__file__),ROOT/'scripts/audit_five_state_budget.py',ROOT/'scripts/run_equal25_a500_benchmark.py',
           ROOT/'scripts/compare_a500_five_methods.py',*list((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py'))]
    code={p.relative_to(ROOT).as_posix():digest(p) for p in paths};save_json(output/'code.json',code)
    status(output,'verify_sources',**resources)
    save_json(output/'verified-sources.json',{str(p):verify_files(p) for p in (PRIOR,HMM)})
    save_json(output/'market-source-check.json',validate_market_sources())
    features=pd.read_parquet(CACHE/'inputs/states.parquet')[['date',*FEATURES]]
    states,fits=rolling(features,progress=lambda r:status(output,'fit_five_state_hmm',refit_date=r['refit_date']))
    states.to_csv(output/'five_states.csv',index=False);save_json(output/'monthly_fits.json',fits)
    old=pd.read_csv(HMM/'five_states.csv',float_precision='round_trip')
    np.testing.assert_array_equal(states.date,old.date)
    np.testing.assert_allclose(states[list(PROBABILITIES)],old[list(PROBABILITIES)],atol=1e-12,rtol=0)
    save_json(output/'hmm-refit-check.json',dict(fits=len(fits),causal=(states.fit_cutoff<states.date).all().item(),matches_previous=True))
    EXECUTION['cost_per_side']=.001
    jm._forward_bonds=forward_bonds;joint.BOND=BONDS
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(PRIOR/'inputs.json');save_json(output/'inputs.json',inputs)
    market=FiveStateBudgetMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5',five_states=states.set_index('date'))
    bindings=read(PRIOR/'annual-boundaries.json');save_json(output/'annual-boundaries.json',bindings)
    probe=EmergencyPPO(market,20210104,joint.END,True);checks=[]
    expected,_=calendar(base.dates,20210104,joint.END,lambda _:True)
    np.testing.assert_array_equal(probe.signals,expected)
    for n,day in enumerate(expected):
        probe.reset();probe.day=int(day);probe._initial_snapshot=probe._snapshot(int(base.dates[day-1]))
        target=probe._target(np.zeros(3))[1];c=target['certificate']
        assert c['target_cvar']<=c['budget']+2e-6 and c['target_turnover']<=c['turnover_cap']+2e-6
        checks.append(dict(signal=int(base.dates[day]),budget=c['budget'],cvar=c['target_cvar']))
        if n%40==0:status(output,'full_history_cash_feasibility',completed=n+1,total=len(expected))
    save_json(output/'preflight.json',dict(scope='every historical decision independently starts in cash; not all reachable holdings',checks=checks,status='passed'))
    # Verify two continuous historical paths before expensive stochastic PPO training.
    for cls in (EmergencyHMM,EmergencyPPO):
        env=cls(market,20210104,joint.END,True)
        env.emergency_record_dir=output/'preflight-emergencies'/cls.__name__;env.reset()
        for n,_ in enumerate(env.signals,1):
            env.step(np.zeros(3))
            if n%40==0:status(output,'continuous_history_feasibility',model=cls.__name__,completed=n,total=len(env.signals))
        save_json(output/(cls.__name__+'-preflight.json'),dict(status='passed',decisions=len(env.signals),max_target_excess=max(d['target']['certificate']['target_cvar']-d['target']['certificate']['budget'] for d in env.decisions)))
        del env
    del probe;gc.collect()
    periods=np.flatnonzero((market.dates>=joint.BEGIN)&(market.dates<=joint.END))
    dates=market.dates[periods];navs=pd.DataFrame({'date':np.r_[20231229,dates]});results={}
    book=load_workbook(compare.INDEX,read_only=True,data_only=True)
    index={int(r[0].strftime('%Y%m%d')):float(r[5]) for r in book['A500_Index_Daily'].values if isinstance(r[0],datetime)};book.close()
    prices=np.array([index.get(int(d),np.nan) for d in market.dates])
    p=np.array([index[int(d)] for d in navs.date]);navs['a500']=p/p[0]
    results['a500']=compare.summary(compare.benchmark_rows(dates,p[1:]/p[0]*INITIAL))
    for v in [results['a500']['full'],*results['a500']['annual'].values()]:v['risk_breach_days']=None
    results['equal25'],v=equal_replay(market,output,prices);navs['equal25']=[1.,*v]
    write_results(output,results,navs)
    for label in ('full_q5','hmm_cvar'):
        results[label],v=evaluate(market,output,label);navs[label]=[1.,*v];write_results(output,results,navs)
    policies={}
    for year in joint.YEARS:
        env=EmergencyPPO(market,20210104,bindings[str(year)]['last_training_date'],True)
        env.emergency_record_dir=output/'training-emergencies'/str(year)
        assert len(env.signals)==bindings[str(year)]['decisions']
        status(output,'train_ppo',year=year,episodes=cfg.episodes,decisions=len(env.signals))
        folder=output/f'policy-{year}';train_ppo(env,folder,config=cfg)
        policy,norm,opt,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
        assert policy.observation_dim==64 and payload['completed_episodes']==20
        save_json(folder/'complete.json',dict(**bindings[str(year)],parameters=sum(p.numel() for p in policy.parameters()),checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
        policies[year]=(policy.eval(),norm);del env,opt,payload;gc.collect()
    results['ppo_cvar'],v=evaluate(market,output,'ppo_cvar',policies);navs['ppo_cvar']=[1.,*v]
    write_results(output,results,navs)
    compare.OUT=output;compare.figures(navs,{})
    for name,sha in code.items():assert digest(ROOT/name)==sha,name
    status(output,'completed_research_unverified',models=3,benchmarks=2)
    save_json(output/'complete.json',dict(status='completed_research_unverified',files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    try:run(args.output)
    except Exception as error:
        save_json(args.output/'failed.json',dict(error=repr(error),traceback=traceback.format_exc()))
        status(args.output,'failed',reason=repr(error))
        raise
