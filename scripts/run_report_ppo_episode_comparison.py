"""Report-bound 10/20/40 episodes: identical frozen inputs and financial rules."""
import argparse
from dataclasses import asdict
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
from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm,environment as env_module
from cvar_portfolio.multiasset_ppo import joint_environment as joint_env,report_baselines
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo.data import validate_market_sources
from cvar_portfolio.multiasset_ppo.training import load_checkpoint
from cvar_portfolio.multiasset_ppo.episode_extension import extend_episodes
from run_treasury_reference import read,save_json,digest,status
from run_joint_bond28_transition import StrictJoint,TrainingEnvironment,verify
from audit_joint_cost import account_audit
import run_report_capital_comparison as capital

PRIOR=ROOT/'artifacts/joint-ppo/ten-bp-v4'
OLD_POLICIES=PRIOR/'retrained_ppo_10bp'

def publish(output,results):
    save_json(output/'results.json',results)
    records=[]
    for arm,result in results.items():
        for period,m in [('full',result['full']),*result['annual'].items()]:
            records.append(dict(arm=arm,period=period,**{k:v for k,v in m.items() if isinstance(v,(int,float,str))}))
    pd.DataFrame(records).to_csv(output/'metrics.csv',index=False,encoding='utf-8-sig')
    lines=['# 报告模型 PPO 训练轮数对照','',
        '沿用报告 ten-bp-v4，唯一训练变量为完整轨迹数10/20/40。种子42，训练历史、年度边界、每轨迹4遍更新和费用不变。',
        '本实验继承报告历史评价口径，包含此前已识别的旧版时点限制；不是时点修正版，也不是盲测。不得据此自动晋升模型。','',
        '|轮数|区间|夏普|日CVaR95|最大回撤|年化收益|','|---|---|---:|---:|---:|---:|']
    for arm,result in results.items():
        for period,m in [('full',result['full']),*result['annual'].items()]:
            lines.append(f"|{arm}|{period}|{m['sharpe']:.4f}|{m['cvar95']:.4%}|{m['maximum_drawdown']:.4%}|{m['annual_return']:.4%}|")
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run(output):
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB after imports and 6 GiB disk required')
    status(output,'verify_report_baseline',**resources)
    registry=read(ROOT/'configs/report-current-evidence.json')
    assert registry['model_run']=='artifacts/joint-ppo/ten-bp-v4'
    frozen_code=read(PRIOR/'code.json')
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    baseline_sha=verify(PRIOR)
    save_json(output/'baseline-verification.json',dict(manifest_sha256=baseline_sha,code_hashes_match=True))
    protocol=read(PRIOR/'protocol.json');assert protocol['cost_per_side']==.001
    save_json(output/'protocol.json',dict(baseline=str(PRIOR),episodes=[10,20,40],seed=42,
        original_protocol=protocol,only_change='episodes',prefix_reuse=True,
        checkpoint_and_optimizer_rng_restored=True,historical_nonblind=True,
        inherited_report_timing=True,automatic_promotion=False,
        seed_followup_gate='full Sharpe strictly higher, full CVaR95 and drawdown no higher; at least 2/3 annual blocks Sharpe higher and CVaR95 no higher'))
    paths=[Path(__file__),ROOT/'src/cvar_portfolio/multiasset_ppo/episode_extension.py']
    save_json(output/'code.json',{p.relative_to(ROOT).as_posix():digest(p) for p in paths})
    env_module.EXECUTION['cost_per_side']=.001
    assert joint_env.EXECUTION is env_module.EXECUTION is report_baselines.EXECUTION
    capital.JointEnvironment=StrictJoint
    capital.account_audit=lambda folder,initial,expected:account_audit(folder,initial,expected,fee_rate=.001)
    joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input';jm._forward_bonds=forward_bonds
    save_json(output/'market-source-check.json',validate_market_sources())
    status(output,'load_frozen_inputs')
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(PRIOR/'inputs.json')
    save_json(output/'inputs.json',inputs)
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    bindings=read(PRIOR/'annual-boundaries.json');save_json(output/'annual-boundaries.json',bindings)
    results={'20':read(OLD_POLICIES/'capital_100m/ppo_cvar/complete.json')};publish(output,results)
    for year in joint.YEARS:
        env=TrainingEnvironment(market,20210104,bindings[str(year)]['last_training_date'],True)
        assert len(env.signals)==bindings[str(year)]['decisions']
        source=OLD_POLICIES/f'policy-{year}'
        p,n,opt,payload=load_checkpoint(source/'checkpoint-20.pt',restore_rng=False)
        assert payload['config']==protocol['ppo'] and payload['completed_episodes']==20
        assert p.observation_dim==62 and sum(v.numel() for v in p.parameters())==32903
        del p,n,opt,payload;gc.collect()
        status(output,'train_ppo_episodes',year=year,from_episode=20,to_episode=40,decisions=len(env.signals))
        extend_episodes(env,source/'checkpoint-20.pt',output/f'policy-{year}',40)
        save_json(output/f'policy-{year}/complete.json',dict(**bindings[str(year)],episodes=40,
            checkpoint_sha256=digest(output/f'policy-{year}/checkpoint-40.pt')))
        del env;gc.collect()
    for count in [10,40]:
        policies={}
        for year in joint.YEARS:
            root=OLD_POLICIES if count==10 else output
            p,n,_,payload=load_checkpoint(root/f'policy-{year}/checkpoint-{count:02d}.pt',restore_rng=False)
            assert payload['completed_episodes']==count
            policies[year]=(p.eval(),n)
        arm=output/f'episodes-{count}';arm.mkdir()
        status(output,'evaluate_episodes',episodes=count)
        report,rows,steps=capital.evaluate(market,arm,'ppo_cvar',100_000_000.,None,policies)
        # Scenario budgets are market-based and must stay common across arms.
        old_steps=[json.loads(line) for line in (OLD_POLICIES/'capital_100m/ppo_cvar/decisions.jsonl').open(encoding='utf-8')]
        np.testing.assert_allclose([s['target']['certificate']['budget'] for s in steps],
            [s['target']['certificate']['budget'] for s in old_steps],rtol=0,atol=1e-12)
        results[str(count)]=report;publish(output,results)
        del rows,steps,old_steps,policies;gc.collect()
    ref=results['20'];gate={}
    for arm in ['10','40']:
        r=results[arm];annual=sum(r['annual'][y]['sharpe']>ref['annual'][y]['sharpe'] and
            r['annual'][y]['cvar95']<=ref['annual'][y]['cvar95'] for y in ref['annual'])
        gate[arm]=dict(annual_joint_improvements=int(annual),eligible_for_multiseed=bool(annual>=2 and
            r['full']['sharpe']>ref['full']['sharpe'] and r['full']['cvar95']<=ref['full']['cvar95'] and
            r['full']['maximum_drawdown']<=ref['full']['maximum_drawdown']))
    save_json(output/'multiseed-gate.json',gate)
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    assert verify(PRIOR)==baseline_sha
    status(output,'completed',episodes=[10,20,40],multiseed_gate=gate)
    save_json(output/'complete.json',dict(status='completed_nonblind_report_episode_comparison',
        baseline_unchanged=True,files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    try:run(output)
    except Exception as e:
        status(output,'failed',reason=repr(e));save_json(output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
