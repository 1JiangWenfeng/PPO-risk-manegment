"""Proposed old-bond transition control; execute only after user accepts the rule."""
import argparse
from dataclasses import asdict
from datetime import datetime
import gc
from pathlib import Path
from shutil import copy2,copytree
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import psutil
from cvar_portfolio.multiasset_ppo import joint_run as joint, joint_market as jm
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo.data import validate_market_sources
from cvar_portfolio.multiasset_ppo.environment import calendar
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.multiasset_ppo.training import PPOConfig,load_checkpoint,train_ppo
from cvar_portfolio.etf.models import load_model
from run_treasury_reference import read,save_json,digest,status
import run_report_capital_comparison as capital

SELECTED=ROOT/'artifacts/treasury-factor-experiment/no-mask-v1'
FACTORS=ROOT/'artifacts/treasury-factor-experiment/four-groups-v1'
OLD=ROOT/'artifacts/treasury-top10/research-v2'

class StrictJoint(JointEnvironment):
    strict_turnover=True
    retain_old_bonds=True

class TrainingEnvironment(capital.CapitalMixin,StrictJoint):
    initial_capital=100_000_000.

def verify(folder,key='files'):
    record=read(folder/'complete.json')
    for name,sha in record[key].items():assert digest(folder/name)==sha,name
    return digest(folder/'complete.json')

def prepare(output):
    selection=read(ROOT/'configs/current-treasury-model.json')
    assert selection['manifest_sha256']==verify(SELECTED)
    verify(FACTORS);verify(OLD,'artifacts')
    frozen=output/'bond-input';frozen.mkdir()
    copy2(FACTORS/'extended-panel.parquet',frozen/'candidate-panel.parquet')
    copy2(OLD/'source.json',frozen/'source.json')
    copytree(SELECTED/'models',frozen/'models')
    versions=read(OLD/'training.json')
    for v in versions:
        y=v['version_year'];model=load_model(frozen/f'models/{y}/lambdarank.txt')
        assert model.num_feature()==28
        v['models']={'lambdarank':model.etf_metadata}
    save_json(frozen/'training.json',versions)
    save_json(frozen/'lineage.json',dict(selected=selection,
        panel_manifest=digest(FACTORS/'complete.json'),old_source_manifest=digest(OLD/'complete.json')))
    save_json(frozen/'complete.json',dict(status='completed_research_unverified',
        artifacts={p.relative_to(frozen).as_posix():digest(p) for p in frozen.rglob('*') if p.is_file()}))
    return frozen

def run(output):
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
                   free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save_json(output/'resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<6:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB RAM after imports, 6 GiB disk required')
    cfg=PPOConfig(**read(ROOT/'configs/ppo-history-extension-2019.json')['ppo'])
    save_json(output/'protocol.json',dict(initial_capital=100000000,side_fee=.0005,
        training_start=20210104,evaluation=[joint.BEGIN,joint.END],ppo=asdict(cfg),
        hmm_preference_states=5,common_risk_states=3,ppo_inputs=62,
        budget='common fresh treasury Q5 reference',strict_turnover=.5,
        hmm_old_bond_transition=True,ppo_old_bond_transition=True,
        arms=['hmm_new_bonds','frozen_ppo_new_bonds','retrained_ppo_new_bonds'],
        historical_nonblind=True,automatic_promotion=False))
    files=[Path(__file__),ROOT/'scripts/run_report_capital_comparison.py',
           *list((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py'))]
    code={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    save_json(output/'code.json',code)
    status(output,'prepare_bond_adapter',**resources)
    frozen=prepare(output)
    registry=read(ROOT/'configs/course-report-models.json')
    old_hmm=ROOT/registry['account_paths']['hmm_cvar']
    old_ppo=ROOT/registry['account_paths']['ppo_cvar']
    from report_joint_bond_selection import verify_files
    save_json(output/'verified_frozen.json',dict(hmm=verify_files(old_hmm.parent),ppo=verify_files(old_ppo.parent)))
    save_json(output/'market-source-check.json',validate_market_sources())
    # Routing is process-local. Original production files and defaults stay intact.
    joint.BOND=frozen;jm._forward_bonds=forward_bonds
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',
                                      ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    save_json(output/'inputs.json',inputs)
    old_inputs=read(old_ppo.parent/'inputs.json')
    assert {k:v for k,v in inputs.items() if k!='treasury_model_manifest'}=={k:v for k,v in old_inputs.items() if k!='treasury_model_manifest'}
    market=jm.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    save_json(output/'bond-selection.json',bonds.selection_evidence)
    signals,_=calendar(base.dates,joint.BEGIN,joint.END,market.ready)
    expected,_=calendar(base.dates,joint.BEGIN,joint.END,lambda _:True)
    np.testing.assert_array_equal(signals,expected);assert len(signals)==142
    history,_=calendar(base.dates,20210104,joint.END,market.ready)
    expected,_=calendar(base.dates,20210104,joint.END,lambda _:True)
    np.testing.assert_array_equal(history,expected)
    boundaries={}
    for year,count in zip(joint.YEARS,(152,204,256)):
        first=next(i for i in signals if base.dates[i+1]//10000==year)
        through=int(base.dates[first-1])
        env=TrainingEnvironment(market,20210104,through,True)
        assert len(env.signals)==count and env.reset().shape==(62,)
        boundaries[year]=dict(first_signal=int(base.dates[first]),last_training_date=through,decisions=count)
    save_json(output/'annual-boundaries.json',boundaries)
    states=pd.read_csv(old_hmm.parent/'five_states.csv').set_index('date')
    for item in read(old_hmm.parent/'mapping-evidence.json'):
        assert item['fit_cutoff']<item['cutoff']<item['signal']
        states.loc[item['cutoff'],'frozen_preference']=item['mapped']
    checks=[];probe=TrainingEnvironment(market,20210104,joint.END,True)
    for n,day in enumerate(history):
        e=bonds.selection_evidence[int(day)]
        assert e['latest_training_label']<e['model_cutoff']<=int(base.dates[day])
        assert e['extra_factor_latest_quote']<e['cutoff']<e['signal_date']
        probe.reset();probe.day=int(day)
        _,target,_,_,_,_=probe._target(np.zeros(3));cert=target['certificate']
        assert not cert['turnover_relaxed'] and cert['target_turnover']<=.5+2e-6
        assert cert['target_cvar']<=cert['budget']+2e-6
        checks.append(dict(date=int(base.dates[day]),budget=cert['budget'],cvar=cert['target_cvar']))
        if n%30==0:status(output,'preflight',completed=n+1,total=len(history))
    save_json(output/'preflight.json',dict(status='passed',checks=checks,
        scope='independent cash starts and equal preference; not every continuous policy path'))
    del probe,env;gc.collect()
    policies={}
    for year in joint.YEARS:
        policy,norm,_,_=load_checkpoint(old_ppo.parent/f'policy-{year}/checkpoint-20.pt',restore_rng=False)
        assert sum(p.numel() for p in policy.parameters())==32903
        policies[year]=(policy.eval(),norm)
    capital.JointEnvironment=StrictJoint
    results={};budget_rows={}
    for arm,label in [('hmm_new_bonds','hmm_cvar'),('frozen_ppo_new_bonds','ppo_cvar')]:
        armroot=output/arm;armroot.mkdir();status(output,'paired_replay',arm=arm)
        report,rows,steps=capital.evaluate(market,armroot,label,100000000.,states,policies)
        results[arm]=report;budget_rows[arm]=[(d['date'],d['budget']) for d in rows]
        save_json(output/'comparison.json',results)
        del rows,steps;gc.collect()
    assert budget_rows['hmm_new_bonds']==budget_rows['frozen_ppo_new_bonds']
    save_json(output/'stage2-complete.json',dict(common_budgets=True,results=results))
    policies={};armroot=output/'retrained_ppo_new_bonds';armroot.mkdir()
    for year in joint.YEARS:
        env=TrainingEnvironment(market,20210104,boundaries[year]['last_training_date'],True)
        status(output,'train_ppo',year=year,episodes=cfg.episodes,decisions=len(env.signals))
        folder=armroot/f'policy-{year}';train_ppo(env,folder,config=cfg)
        policy,norm,opt,payload=load_checkpoint(folder/'checkpoint-20.pt',restore_rng=False)
        assert sum(p.numel() for p in policy.parameters())==32903
        save_json(folder/'complete.json',dict(**boundaries[year],checkpoint_sha256=digest(folder/'checkpoint-20.pt')))
        policies[year]=(policy.eval(),norm)
        del env,opt,payload;gc.collect()
    report,rows,steps=capital.evaluate(market,armroot,'ppo_cvar',100000000.,states,policies)
    results['retrained_ppo_new_bonds']=report
    assert [(d['date'],d['budget']) for d in rows]==budget_rows['hmm_new_bonds']
    save_json(output/'comparison.json',results)
    for name,sha in code.items():assert digest(ROOT/name)==sha,name
    status(output,'completed')
    save_json(output/'complete.json',dict(status='completed_research_unverified',common_budgets=True,
        files={p.relative_to(output).as_posix():digest(p) for p in output.rglob('*') if p.is_file()}))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    try:run(args.output)
    except Exception as e:
        status(args.output,'failed',reason=repr(e))
        save_json(args.output/'failed.json',dict(error=repr(e),traceback=traceback.format_exc()));raise
