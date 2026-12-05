"""Use 10bp throughout funding, execution, reward and audit; isolate frozen runs."""
import argparse
from dataclasses import asdict
import gc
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
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.multiasset_ppo.training import PPOConfig,train_ppo,load_checkpoint
from run_treasury_reference import read,save_json,digest,status
from run_joint_bond28_transition import StrictJoint,TrainingEnvironment,verify
import run_report_capital_comparison as capital
from audit_joint_cost import account_audit
from report_joint_ten_bp import write_report

PRIOR=ROOT/'artifacts/joint-ppo/bond28-transition-v1'

def run(output):
    config_path=ROOT/'configs/current-research-execution.json'
    config=read(config_path);fee=config['cost_per_side'];assert fee==.001
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                   free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: need 5 GiB after imports and 6 GiB disk')
    cfg=PPOConfig(**read(PRIOR/'protocol.json')['ppo'])
    save_json(output/'protocol.json',dict(**config,ppo=asdict(cfg),training_start=20210104,
        predecessor=str(PRIOR),retrain_from_scratch=True,supervised_retrained=False,hmm_retrained=False))
    codepaths=[Path(__file__),config_path,ROOT/'scripts/audit_joint_cost.py',ROOT/'scripts/report_joint_ten_bp.py',
        ROOT/'scripts/run_report_capital_comparison.py',ROOT/'scripts/run_joint_bond28_transition.py',
        *list((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py')),
        *list((ROOT/'src/cvar_portfolio/q5_multiasset').glob('*.py'))]
    code={p.relative_to(ROOT).as_posix():digest(p) for p in codepaths};save_json(output/'code.json',code)
    status(output,'verify_completed_5bp_training',**resources)
    prior_sha=verify(PRIOR)
    save_json(output/'predecessor.json',dict(path=str(PRIOR),sha256=prior_sha,training_complete=True))
    # All actual target/order/execution paths share this process-local dictionary.
    assert joint_env.EXECUTION is env_module.EXECUTION is report_baselines.EXECUTION
    env_module.EXECUTION['cost_per_side']=fee
    assert capital.FullQ5Environment.step is joint_env.JointEnvironment.step
    assert capital.FrozenFiveStateHMM.step is joint_env.JointEnvironment.step
    assert StrictJoint.step is joint_env.JointEnvironment.step
    capital.JointEnvironment=StrictJoint
    capital.account_audit=lambda folder,initial,expected:account_audit(folder,initial,expected,fee_rate=fee)
    joint.BOND=PRIOR/'bond-input';jm._forward_bonds=forward_bonds
    save_json(output/'market-source-check.json',validate_market_sources())
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',
                                      ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(PRIOR/'inputs.json')
    save_json(output/'inputs.json',inputs)
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    old_hmm=ROOT/read(ROOT/'configs/course-report-models.json')['account_paths']['hmm_cvar']
    states=pd.read_csv(old_hmm.parent/'five_states.csv').set_index('date')
    for item in read(old_hmm.parent/'mapping-evidence.json'):
        assert item['fit_cutoff']<item['cutoff']<item['signal']
        states.loc[item['cutoff'],'frozen_preference']=item['mapped']
    results={
        'full_q5_5bp':read(ROOT/'artifacts/joint-ppo/capital-100m-v3/capital_100m/full_q5/complete.json'),
        'hmm_5bp':read(PRIOR/'hmm_new_bonds/capital_100m/hmm_cvar/complete.json'),
        'ppo_5bp':read(PRIOR/'retrained_ppo_new_bonds/capital_100m/ppo_cvar/complete.json')}
    save_json(output/'results.json',results)
    bindings=read(PRIOR/'annual-boundaries.json');save_json(output/'annual-boundaries.json',bindings)
    probe=TrainingEnvironment(market,20210104,joint.END,True);checks=[]
    expected,_=calendar(base.dates,20210104,joint.END,lambda _:True)
    np.testing.assert_array_equal(probe.signals,expected)
    for n,day in enumerate(probe.signals):
        probe.reset();probe.day=int(day)
        _,target,_,_,_,_=probe._target(np.zeros(3));c=target['certificate']
        assert c['target_turnover']<=.5+2e-6 and not c['turnover_relaxed']
        assert c['target_cvar']<=c['budget']+2e-6
        checks.append(dict(signal=int(base.dates[day]),budget=c['budget'],cvar=c['target_cvar']))
        if n%40==0:status(output,'preflight',completed=n+1,total=len(expected))
    save_json(output/'preflight.json',dict(status='passed',checks=checks,scope='independent cash starts; not all policy paths'))
    del probe;gc.collect()
    policies={}
    for year in joint.YEARS:
        p,n,_,payload=load_checkpoint(PRIOR/f'retrained_ppo_new_bonds/policy-{year}/checkpoint-20.pt',restore_rng=False)
        assert payload['completed_episodes']==20 and sum(w.numel() for w in p.parameters())==32903
        policies[year]=(p.eval(),n)
    budgets=None
    for arm,label in [('full_q5_10bp','full_q5'),('hmm_10bp','hmm_cvar'),('frozen_ppo_10bp','ppo_cvar')]:
        root=output/arm;root.mkdir();status(output,'cost_only_replay',arm=arm)
        report,rows,steps=capital.evaluate(market,root,label,100000000.,states,policies)
        dates_budgets=[(r['date'],r['budget']) for r in rows]
        if budgets is None:budgets=dates_budgets
        else:assert budgets==dates_budgets
        results[arm]=report;save_json(output/'results.json',results);write_report(output)
        del rows,steps;gc.collect()
    save_json(output/'cost-only-complete.json',dict(common_budgets=True,accounts=list(results)))
    policies={};root=output/'retrained_ppo_10bp';root.mkdir()
    for year in joint.YEARS:
        env=TrainingEnvironment(market,20210104,bindings[str(year)]['last_training_date'],True)
        assert len(env.signals)==bindings[str(year)]['decisions']
        status(output,'train_ppo_10bp',year=year,episodes=20,decisions=len(env.signals));write_report(output)
        folder=root/f'policy-{year}';train_ppo(env,folder,config=cfg)
        assert read(folder/'config.json')['initial_parameter_sha256']==read(PRIOR/f'retrained_ppo_new_bonds/policy-{year}/config.json')['initial_parameter_sha256']
        policy,norm,opt,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
        assert payload['completed_episodes']==20 and sum(w.numel() for w in policy.parameters())==32903
        save_json(folder/'complete.json',dict(**bindings[str(year)],cost_per_side=fee,
                                             checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
        policies[year]=(policy.eval(),norm);del env,opt,payload;gc.collect()
    report,rows,steps=capital.evaluate(market,root,'ppo_cvar',100000000.,states,policies)
    assert [(r['date'],r['budget']) for r in rows]==budgets
    results['retrained_ppo_10bp']=report;save_json(output/'results.json',results)
    for name,sha in code.items():assert digest(ROOT/name)==sha,name
    assert verify(PRIOR)==prior_sha
    status(output,'completed',models=3,cost_per_side=fee);write_report(output)
    save_json(output/'complete.json',dict(status='completed_research_unverified',cost_per_side=fee,
        common_budgets=True,files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    try:run(a.output)
    except Exception as e:
        status(a.output,'failed',reason=repr(e));save_json(a.output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()))
        if (a.output/'results.json').exists():write_report(a.output)
        raise
