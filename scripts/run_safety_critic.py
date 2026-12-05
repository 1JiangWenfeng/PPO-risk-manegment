"""First safety-critic experiment: offline labels, temporal training, prediction only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_expert_mixture import read,save,mark


def worker(root,job):
    from dataclasses import asdict
    import numpy as np
    import psutil
    import torch
    from cvar_portfolio.multiasset_ppo.safety_critic import branch_from,loss_label,training_masks,fit,probabilities,assessment
    from run_treasury_reference import digest
    import run_report_rule_controls  # same dependency-loaded launch gate
    resources=dict(available_memory_gib=psutil.virtual_memory().available/2**30,
        free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(root/f'{job}-resources.json',resources)
    if resources['available_memory_gib']<5 or resources['free_disk_gib']<4:
        raise RuntimeError('RESOURCE_BLOCKED: requires 5 GiB available after imports and 4 GiB disk')
    config=read(root/'protocol.json');torch.set_num_threads(2)
    for p,h in read(root/'code.json').items():assert digest(ROOT/p)==h,p
    boundaries=read(ROOT/'artifacts/joint-ppo/expert-mixture-resume-v2/annual-boundaries.json')
    if job=='data':
        from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm
        from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldMarket,CausalOldPPO
        from cvar_portfolio.multiasset_ppo.environment import EXECUTION
        from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
        cache,hashes=run_report_rule_controls.bind_market_cache(root)
        EXECUTION['cost_per_side']=config['cost_per_side'];jm._forward_bonds=forward_bonds
        joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
        base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
        save(root/'inputs.json',inputs)
        market=CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
        env=CausalOldPPO(market,20210104,joint.END,True);env.reset()
        horizon=config['horizon_sessions'];records=[];features=[];paths=[];failures=[]
        for n,day in enumerate(env.signals):
            raw=env.observation();before=asdict(env.state)
            if day+horizon<=env.end:
                for candidate,w in enumerate(config['candidate_preferences']):
                    branch=branch_from(env,horizon);origin=branch.state.previous_nav
                    try:
                        branch.step(np.log(np.array(w[:3])/w[3]))
                    except Exception as exc:
                        # Infeasibility is not a safe label; preserve and fail on non-allocation errors.
                        from cvar_portfolio.multiasset_ppo.allocation import AllocationError
                        if not isinstance(exc,AllocationError):raise
                        failure=dict(signal=int(market.dates[day]),candidate=candidate,error=str(exc))
                        failures.append(failure);save(root/'candidate-failures.json',failures);continue
                    nav=np.array([r['nav'] for r in branch.daily])
                    label,loss=loss_label(nav,origin,config['loss_threshold'],horizon)
                    cert=branch.decisions[-1]['target']['certificate']
                    assert cert['account_cutoff']==int(market.dates[day-1]) and not cert['turnover_relaxed']
                    assert cert['target_cvar']<=cert['budget']+2e-6 and cert['target_turnover']<=.5+2e-6
                    records.append(dict(signal=int(market.dates[day]),cutoff=int(market.dates[day-1]),
                        execution=int(market.dates[day+1]),exit=int(market.dates[day+horizon]),
                        candidate=candidate,label=label,loss=loss,target_cvar=cert['target_cvar'],budget=cert['budget'],
                        turnover=cert['target_turnover'],fees=float(sum(r['fee'] for r in branch.daily)),
                        target=cert['category_weights'],origin_nav=origin))
                    features.append(np.r_[raw,w]);paths.append(nav)
                    assert asdict(env.state)==before,'counterfactual mutated real reference account'
                    np.testing.assert_array_equal(env.observation(),raw)
            env.step(np.zeros(3))
            if n%10==0:
                mark(root,'building_labels',decision=n+1,total=len(env.signals),samples=len(records),failed_candidates=len(failures))
                print(json.dumps(dict(decision=n+1,samples=len(records))),flush=True)
        if not records or len(failures)>.05*(len(records)+len(failures)):
            raise ValueError('insufficient feasible candidate coverage')
        years=np.array([r['execution']//10000 for r in records]);x=np.array(features,np.float32);nav=np.array(paths)
        summary={}
        for year in sorted(set(years)):
            mask=years==year;rows=[r for r,m in zip(records,mask) if m]
            np.savez_compressed(root/f'data-{year}.npz',x=x[mask],nav=nav[mask],
                **{k:np.array([r[k] for r in rows]) for k in ['label','loss','signal','cutoff','execution','exit']})
            save(root/f'evidence-{year}.json',rows)
            summary[str(year)]=dict(samples=len(rows),positives=sum(r['label'] for r in rows),
                positive_signal_dates=len({r['signal'] for r in rows if r['label']}))
        save(root/'data-summary.json',dict(years=summary,failed_candidates=len(failures),
            counterfactual=True,reference='fixed equal category preference',horizon=horizon,threshold=config['loss_threshold']))
        assert hashes=={p:digest(cache/p) for p in hashes}
        save(root/'dataset-sha.json',{p.name:digest(p) for p in root.glob('data-*.npz')})
    else:
        year=int(job.split('-')[1]);cutoff=boundaries[str(year)]['last_training_date']
        arrays=[]
        for prior_year in range(2021,year):
            path=root/f'data-{prior_year}.npz'
            assert digest(path)==read(root/'dataset-sha.json')[path.name]
            with np.load(path) as f:arrays.append({k:f[k].copy() for k in f.files if k!='nav'})
        data={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
        tr,va=training_masks(data['execution'],data['cutoff'],data['exit'],year,cutoff)
        if len(set(data['signal'][tr&(data['label']==1)]))<config['minimum_positive_signal_dates']:
            raise ValueError('positive events span too few training dates')
        model,meta=fit(data['x'],data['label'],tr,va,config)
        torch.save(dict(state_dict=model.state_dict(),metadata=meta,protocol=config,trained_until=cutoff,
            training_max_exit=int(data['exit'][tr].max()),validation_max_exit=int(data['exit'][va].max())),root/f'model-{year}.pt')
        validation=assessment(data['label'][va],probabilities(model,data['x'][va],meta),meta['training_prevalence'])
        # Only now read the held-out year. It cannot affect fitting or epoch selection.
        path=root/f'data-{year}.npz';assert digest(path)==read(root/'dataset-sha.json')[path.name]
        with np.load(path) as f:test={k:f[k].copy() for k in f.files if k!='nav'}
        eligible=test['cutoff']>=cutoff
        p=probabilities(model,test['x'][eligible],meta)
        report=dict(year=year,selected_epoch=meta['selected_epoch'],parameters=meta['parameters'],
            train_samples=int(tr.sum()),train_positives=int(data['label'][tr].sum()),
            validation=validation,test=assessment(test['label'][eligible],p,meta['training_prevalence']),
            trained_until=cutoff,prediction_only=True,counterfactual_test=True)
        save(root/f'result-{year}.json',report)
        np.savez_compressed(root/f'predictions-{year}.npz',probability=p,
            **{k:v[eligible] for k,v in test.items() if k!='x'})
        print(json.dumps(report),flush=True)
    save(root/f'{job}-complete.json',dict(status='completed',stage=job))


def main(root):
    from run_treasury_reference import digest
    root.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/'configs/safety-critic-v1.json');save(root/'protocol.json',config)
    old=read(ROOT/'artifacts/joint-ppo/expert-mixture-resume-v2/code.json')
    for p,h in old.items():assert digest(ROOT/p)==h,p
    paths=[Path(__file__),ROOT/'src/cvar_portfolio/multiasset_ppo/safety_critic.py',ROOT/'configs/safety-critic-v1.json']
    code={**old,**{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}
    save(root/'code.json',code)
    frozen={}
    for base in ['expert-mixture-v1','expert-mixture-resume-v2']:
        folder=ROOT/'artifacts/joint-ppo'/base
        for p in folder.glob('**/checkpoint-20.pt'):frozen[str(p.relative_to(ROOT))]=digest(p)
    save(root/'frozen-policies.json',frozen)
    for job in ['data','train-2024','train-2025','train-2026']:
        mark(root,'running',job=job)
        with (root/f'{job}.log').open('w',encoding='utf-8') as f:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(root),'--worker',job],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{job} failed; inspect its preserved log')
    assert all(digest(ROOT/p)==h for p,h in frozen.items())
    save(root/'complete.json',dict(status='completed_research_prediction_only',frozen_policies_unchanged=True))
    mark(root,'completed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker')
    a=p.parse_args();root=a.output.resolve()
    try:
        worker(root,a.worker) if a.worker else main(root)
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        if root.exists():save(root/f'{a.worker or "run"}-failed.json',dict(error=error));mark(root,'failed',job=a.worker)
        sys.exit(1)
