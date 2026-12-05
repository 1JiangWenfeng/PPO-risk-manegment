"""Finite ten-seed report experiment; isolated workers, full outcome disclosure."""
import argparse
import csv
from dataclasses import replace,asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/'artifacts/joint-ppo/ten-bp-v4'
SEEDS=(42,7,11,19,23,37,53,71,89,123)
METRICS=('cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown','annual_gross_turnover','monthly_win_rate')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def status(output,stage,**kwargs):
    item=dict(stage=stage,local_time=datetime.now().isoformat(),**kwargs)
    save(output/'status.json',item);print(json.dumps(item,ensure_ascii=False),flush=True)

def aggregate(output,outcomes):
    rows=[];summary={}
    for seed,info in outcomes.items():
        if info['status']!='completed':continue
        result=read(Path(info['output'])/'result.json')
        for period,m in [('full',result['full']),*result['annual'].items()]:
            rows.append(dict(seed=int(seed),period=period,**{k:float(m[k]) for k in METRICS}))
    with (output/'metrics-by-seed.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['seed','period',*METRICS]);writer.writeheader();writer.writerows(rows)
    for period in ['full','2024','2025','2026']:
        group=[r for r in rows if r['period']==period]
        if not group:continue
        summary[period]={k:dict(n=len(group),mean=statistics.mean(r[k] for r in group),
            std=statistics.stdev(r[k] for r in group) if len(group)>1 else None,
            median=statistics.median(r[k] for r in group),minimum=min(r[k] for r in group),maximum=max(r[k] for r in group)) for k in METRICS}
    save(output/'outcomes.json',outcomes);save(output/'summary.json',summary)
    lines=['# 原20轮PPO模型：十随机种子检验','',
        '沿用报告ten-bp-v4，仅改变随机种子。三个年度各20轮，每边10bp；原有信息时点等历史限制保留，本轮为已查看历史上的随机性检验，不是盲测或时点修正版。',
        '所有预定种子均登记；失败不删除、不替换，不按测试表现挑选模型。','',
        f'计划10个种子；已完成{sum(v["status"]=="completed" for v in outcomes.values())}个，失败{sum(v["status"]=="failed" for v in outcomes.values())}个。','',
        '|种子|累计收益|年化收益|夏普|日CVaR95|最大回撤|','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['period']=='full':lines.append(f"|{r['seed']}|{r['cumulative_return']:.2%}|{r['annual_return']:.2%}|{r['sharpe']:.4f}|{r['cvar95']:.4%}|{r['maximum_drawdown']:.2%}|")
    if 'full' in summary:
        lines+=['','|全期指标|均值|样本标准差|最小值|最大值|','|---|---:|---:|---:|---:|']
        for k in METRICS:
            s=summary['full'][k];sd='—' if s['std'] is None else f"{s['std']:.6f}"
            lines.append(f"|{k}|{s['mean']:.6f}|{sd}|{s['minimum']:.6f}|{s['maximum']:.6f}|")
    lines+=['','全期和分年指标详见metrics-by-seed.csv。统计量仅描述已完成种子；若存在失败，不能称为完整十种子结论。比例指标在CSV和统计表中使用小数。']
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def worker(output,seed,reuse_models=None):
    sys.path.insert(0,str(ROOT/'src'))
    import gc
    import numpy as np
    import psutil
    import torch
    from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm,environment as env_module
    from cvar_portfolio.multiasset_ppo import joint_environment as joint_env,report_baselines
    from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
    from cvar_portfolio.multiasset_ppo.data import validate_market_sources
    from cvar_portfolio.multiasset_ppo.training import PPOConfig,train_ppo,load_checkpoint
    from run_joint_bond28_transition import StrictJoint,TrainingEnvironment,verify
    from audit_joint_cost import account_audit
    import run_report_capital_comparison as capital
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        status(output,'resource_wait',**resources);return 75
    status(output,'verify_baseline',seed=seed,**resources)
    frozen_code=read(PRIOR/'code.json')
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    original_sha=verify(PRIOR)
    expected_manifest=read(output.parent.parent/'protocol.json')['baseline_manifest_sha256']
    assert original_sha==expected_manifest
    source_protocol=read(PRIOR/'protocol.json')
    original=PPOConfig(**source_protocol['ppo']);config=replace(original,seed=seed)
    assert original.episodes==20 and original.seed==42
    save(output/'protocol.json',dict(seed=seed,ppo=asdict(config),baseline_sha256=original_sha))
    env_module.EXECUTION['cost_per_side']=.001
    assert joint_env.EXECUTION is env_module.EXECUTION is report_baselines.EXECUTION
    capital.JointEnvironment=StrictJoint
    capital.account_audit=lambda folder,initial,expected:account_audit(folder,initial,expected,fee_rate=.001)
    joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input';jm._forward_bonds=forward_bonds
    save(output/'market-source-check.json',validate_market_sources())
    status(output,'load_frozen_inputs',seed=seed)
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(PRIOR/'inputs.json');save(output/'inputs.json',inputs)
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    bindings=read(PRIOR/'annual-boundaries.json');save(output/'annual-boundaries.json',bindings)
    policies={};reproduction={}
    for year in joint.YEARS:
        env=TrainingEnvironment(market,20210104,bindings[str(year)]['last_training_date'],True)
        assert len(env.signals)==bindings[str(year)]['decisions']
        folder=output/f'policy-{year}'
        result=None
        if reuse_models is None:
            status(output,'train',seed=seed,year=year,episodes=20,decisions=len(env.signals))
            result=train_ppo(env,folder,config=config)
        else:
            source=Path(reuse_models)/f'policy-{year}'
            metadata=read(source/'complete.json')
            assert metadata['seed']==seed and metadata['episodes']==20
            assert metadata['checkpoint_sha256']==digest(source/'checkpoint-20.pt')
            for k,v in bindings[str(year)].items():assert metadata[k]==v
            assert read(Path(reuse_models)/'inputs.json')==inputs
            shutil.copytree(source,folder)
            status(output,'reuse_completed_training',seed=seed,year=year,source=str(source))
        policy,norm,optimizer,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
        assert policy.observation_dim==62 and sum(p.numel() for p in policy.parameters())==32903
        assert payload['completed_episodes']==20 and payload['config']==asdict(config)
        if seed==42:
            old=load_checkpoint(PRIOR/f'retrained_ppo_10bp/policy-{year}/checkpoint-20.pt',restore_rng=False)[3]
            for k,v in payload['policy'].items():assert torch.equal(v,old['policy'][k]),(year,k)
            for k,v in payload['normalizer'].items():np.testing.assert_array_equal(v,old['normalizer'][k])
            reproduction[str(year)]=dict(parameters_equal=True,normalizer_equal=True)
        save(folder/'complete.json',dict(**bindings[str(year)],seed=seed,episodes=20,checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
        policies[year]=(policy.eval(),norm)
        del env,result,optimizer,payload;gc.collect()
    status(output,'backtest',seed=seed)
    report,rows,steps=capital.evaluate(market,output,'ppo_cvar',100_000_000.,None,policies)
    oldroot=PRIOR/'retrained_ppo_10bp/capital_100m/ppo_cvar'
    oldsteps=[json.loads(line) for line in (oldroot/'decisions.jsonl').open(encoding='utf-8')]
    np.testing.assert_allclose([s['target']['certificate']['budget'] for s in steps],[s['target']['certificate']['budget'] for s in oldsteps],rtol=0,atol=1e-12)
    if seed==42:
        expected=read(oldroot/'complete.json')
        for period in ['full',*map(str,joint.YEARS)]:
            a=report['full'] if period=='full' else report['annual'][period]
            b=expected['full'] if period=='full' else expected['annual'][period]
            for k in METRICS:np.testing.assert_allclose(a[k],b[k],rtol=1e-10,atol=1e-10)
    save(output/'result.json',report)
    save(output/'audit.json',dict(days=len(rows),decisions=len(steps),common_budgets=True,
        target_breaches=report['target_breaches'],execution_breaches=report['execution_breaches'],
        seed42_reproduction=reproduction,max_ledger_residual=report['max_ledger_residual']))
    for name,sha in frozen_code.items():assert digest(ROOT/name)==sha,name
    assert verify(PRIOR)==original_sha
    status(output,'completed',seed=seed)
    save(output/'complete.json',dict(status='completed',seed=seed,files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))
    return 0

def recovery_plan(source):
    source=Path(source)
    old=read(source/'protocol.json')
    assert old['seeds']==list(SEEDS) and old['episodes_each']==20
    assert old['baseline_manifest_sha256']==digest(PRIOR/'complete.json')
    outcomes=read(source/'outcomes.json');reusable={}
    for seed,info in outcomes.items():
        if info['status']=='completed':
            folder=Path(info['output'])
            for name,sha in read(folder/'complete.json')['files'].items():assert digest(folder/name)==sha,name
    for seed in SEEDS:
        if str(seed) in outcomes:continue
        candidates=sorted((source/f'seed-{seed}').glob('attempt-*'),key=lambda p:int(p.name.split('-')[-1]),reverse=True)
        for folder in candidates:
            if all((folder/f'policy-{y}/complete.json').is_file() for y in (2024,2025,2026)):
                reusable[seed]=folder;break
    return outcomes,reusable

def batch(output,recover_from=None):
    output.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/'configs/report-current-evidence.json');assert config['model_run']=='artifacts/joint-ppo/ten-bp-v4'
    save(output/'protocol.json',dict(seeds=list(SEEDS),annual_models=30,episodes_each=20,total_trajectories=600,
        baseline=str(PRIOR),baseline_manifest_sha256=digest(PRIOR/'complete.json'),
        only_change='random_seed',all_seeds_trained_from_scratch=True,include_original_seed42=True,
        inherits_report_timing=True,historical_nonblind=True,automatic_promotion=False,
        resource_gate_gib=5,worker_processes_at_once=1,resource_wait_limit_seconds=3600,
        failed_seeds_retained=True,replace_failed_seeds=False,script_sha256=digest(Path(__file__))))
    outcomes,reusable=recovery_plan(recover_from) if recover_from else ({},{})
    save(output/'recovery.json',dict(source=str(recover_from) if recover_from else None,reuse_models={str(k):str(v) for k,v in reusable.items()},previous_outcomes=outcomes))
    aggregate(output,outcomes)
    for seed in SEEDS:
        if str(seed) in outcomes:continue
        started=time.monotonic();attempt=0
        while True:
            attempt+=1;folder=output/f'seed-{seed}'/f'attempt-{attempt}';folder.mkdir(parents=True)
            status(output,'worker_running',seed=seed,attempt=attempt,worker_output=str(folder),completed=sum(v['status']=='completed' for v in outcomes.values()))
            with (folder/'worker.log').open('w',encoding='utf-8') as stream:
                command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--seed',str(seed),'--output',str(folder)]
                if seed in reusable:command+=['--reuse-models',str(reusable[seed])]
                child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
                save(output/'active-worker.json',dict(pid=child.pid,seed=seed,output=str(folder)))
                code=child.wait()
            if code!=75:break
            if time.monotonic()-started>=3600:
                status(output,'resource_blocked',seed=seed);return 75
            status(output,'waiting_for_memory',seed=seed,retry_seconds=30)
            time.sleep(30)
        outcomes[str(seed)]=dict(status='completed' if code==0 else 'failed',output=str(folder),exit_code=code)
        aggregate(output,outcomes)
        if seed==42 and code!=0:
            status(output,'blocked_baseline_reproduction',outcomes=outcomes);return 1
    completed=sum(v['status']=='completed' for v in outcomes.values())
    status(output,'completed' if completed==10 else 'completed_with_failures',completed=completed,total=10)
    save(output/'complete.json',dict(completed=completed,total=10,outcomes=outcomes,automatic_promotion=False))
    return 0 if completed==10 else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',action='store_true');p.add_argument('--seed',type=int);p.add_argument('--recover-from',type=Path);p.add_argument('--reuse-models',type=Path);a=p.parse_args()
    output=a.output.resolve()
    try:code=worker(output,a.seed,a.reuse_models) if a.worker else batch(output,a.recover_from)
    except Exception as e:
        if output.exists():
            save(output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()));status(output,'failed',reason=repr(e))
        raise
    sys.exit(code)
