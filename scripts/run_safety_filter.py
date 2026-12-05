"""Calibration, distribution diagnostics and frozen B4 filtering ablation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_expert_mixture import read,save,mark
SOURCE=ROOT/'artifacts/joint-ppo/safety-critic-v1'
B4=ROOT/'artifacts/joint-ppo/expert-mixture-resume-v2'


def worker(root,job):
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    from run_treasury_reference import digest
    from cvar_portfolio.multiasset_ppo.safety_critic import fit,probabilities,assessment,branch_from,loss_label,SafetyCritic
    from cvar_portfolio.multiasset_ppo.safety_filter import split_three,calibrate,apply_calibration,SafetyFilterEnvironment,NoSafeCandidate
    import run_report_rule_controls as common
    resource=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(root/f'{job}-resources.json',resource)
    if resource['available_memory_gib']<5 or resource['free_disk_gib']<4:
        raise RuntimeError('RESOURCE_BLOCKED: 5 GiB post-import memory and 4 GiB disk required')
    torch.set_num_threads(2)
    for name,h in read(root/'code.json').items():assert digest(ROOT/name)==h,name
    config=read(SOURCE/'protocol.json');boundaries=read(B4/'annual-boundaries.json')
    if job=='calibrate':
        results={}
        for year in [2024,2025,2026]:
            frames=[]
            for y in range(2021,year):
                path=SOURCE/f'data-{y}.npz';assert digest(path)==read(SOURCE/'dataset-sha.json')[path.name]
                with np.load(path) as f:frames.append({k:f[k].copy() for k in f.files if k!='nav'})
            data={k:np.concatenate([f[k] for f in frames]) for k in frames[0]}
            cutoff=boundaries[str(year)]['last_training_date']
            tr,va,ca=split_three(data['execution'],data['cutoff'],data['exit'],year,cutoff)
            model,meta=fit(data['x'],data['label'],tr,va,config)
            raw=probabilities(model,data['x'][ca],meta)
            cal=calibrate(raw,data['label'][ca],data['signal'][ca])
            meta.update(training_min=data['x'][tr].min(0),training_max=data['x'][tr].max(0))
            torch.save(dict(state_dict=model.state_dict(),metadata=meta,calibration=cal,trained_until=cutoff),root/f'critic-{year}.pt')
            save(root/f'split-{year}.json',dict(train=int(tr.sum()),selection=int(va.sum()),calibration=int(ca.sum()),
                train_last_exit=int(data['exit'][tr].max()),selection_first_cutoff=int(data['cutoff'][va].min()),
                selection_last_exit=int(data['exit'][va].max()),calibration_first_cutoff=int(data['cutoff'][ca].min()),
                calibration_last_exit=int(data['exit'][ca].max()),trained_until=cutoff,selected_epoch=meta['selected_epoch'],
                calibrator=cal))
            # Frozen model and calibrator exist before the evaluation payload is opened.
            path=SOURCE/f'data-{year}.npz';assert digest(path)==read(SOURCE/'dataset-sha.json')[path.name]
            with np.load(path) as f:test={k:f[k].copy() for k in f.files if k!='nav'}
            eligible=test['cutoff']>=cutoff;ytest=test['label'][eligible]
            p=probabilities(model,test['x'][eligible],meta);q=apply_calibration(p,cal)
            results[str(year)]=dict(raw=assessment(ytest,p,meta['training_prevalence']),
                calibrated=assessment(ytest,q,meta['training_prevalence']),calibrator=cal,
                train_prevalence=float(data['label'][tr].mean()),selection_prevalence=float(data['label'][va].mean()),
                calibration_prevalence=float(data['label'][ca].mean()),test_prevalence=float(ytest.mean()))
            np.savez_compressed(root/f'counterfactual-predictions-{year}.npz',raw=p,calibrated=q,label=ytest)
        save(root/'calibration-results.json',results)
    else:
        from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm
        from cvar_portfolio.multiasset_ppo.environment import EXECUTION,metrics
        from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldMarket
        from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
        from cvar_portfolio.multiasset_ppo.expert_mixture_registry import ExpertRegistry
        from cvar_portfolio.multiasset_ppo.expert_mixture_training import load_gate
        import audit_causal_old_account as audit
        from audit_five_state_emergencies import audit_contract_cashflows
        folder=root/job;folder.mkdir()
        cache,hashes=common.bind_market_cache(folder)
        EXECUTION['cost_per_side']=.001;jm._forward_bonds=forward_bonds;joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
        base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
        assert inputs==read(SOURCE/'inputs.json');save(folder/'inputs.json',inputs)
        market=CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
        registry=ExpertRegistry(read(B4/'registry.json'))
        gates={y:load_gate(B4/f'gates/{y}/checkpoint-20.pt')[:2] for y in [2024,2025,2026]}
        critics={}
        for year in [2024,2025,2026]:
            p=torch.load(root/f'critic-{year}.pt',map_location='cpu',weights_only=False)
            assert p['trained_until']==boundaries[str(year)]['last_training_date']
            model=SafetyCritic();model.load_state_dict(p['state_dict']);model.eval();model.requires_grad_(False)
            critics[year]=(model,p['metadata'],p['calibration'])
        env=SafetyFilterEnvironment(market,20240102,20260930,True,record_dir=folder,
            registry=registry,critics=critics,candidates=config['candidate_preferences'],filtering=job=='filtered')
        obs=env.reset();labels=[];failure=None
        for n,day in enumerate(env.signals):
            year=int(market.dates[day+1])//10000;p,norm=gates[year]
            action=p.act(torch.from_numpy(norm.transform(obs)),deterministic=True)[0].numpy()
            branch=branch_from(env) if job=='shadow' and day+20<=env.end else None
            origin=env.state.previous_nav
            try:obs,_,_,_=env.step(action)
            except NoSafeCandidate as exc:
                failure=dict(status='no_safe_candidate',error=str(exc),signal=int(market.dates[day]),completed_decisions=n)
                save(folder/'failed.json',failure);break
            if branch is not None:
                w=np.array(env.last_safety['original']);branch.step(np.log(w[:3]/w[3]))
                label,loss=loss_label([r['nav'] for r in branch.daily],origin)
                labels.append(dict(signal=int(market.dates[day]),execution=int(market.dates[day+1]),
                    last=int(market.dates[day+20]),origin=origin,label=label,loss=loss,
                    raw_probability=env.last_safety['raw_probabilities'][0],probability=env.last_safety['probabilities'][0]))
            if n%20==0:mark(root,job,completed=n+1,total=len(env.signals))
        if failure is None:
            assert len(env.daily)==666 and len(env.decisions)==142
            report,rows,steps=audit.account_audit(folder,100_000_000.,dict(full=metrics(env.daily),annual={}),
                fee_rate=.001,expected_days=666,expected_decisions=142)
            for step in steps:
                c=step['target']['certificate'];assert c['account_cutoff']==c['market_cutoff']==step['cutoff']
            ledger=[json.loads(s) for s in (folder/'ledger.jsonl').read_text(encoding='utf-8').splitlines()]
            report['cashflow_audit']=audit_contract_cashflows(ledger,market)
            if job=='shadow':
                old=read(B4/'jobs/replay-evaluation/learned/complete.json')
                for key in ['cumulative_return','annual_return','volatility','sharpe','cvar95','maximum_drawdown']:
                    np.testing.assert_allclose(report['full'][key],old['full'][key],rtol=0,atol=1e-10)
                oldrows=[json.loads(s) for s in (B4/'jobs/replay-evaluation/learned/ledger.jsonl').read_text(encoding='utf-8').splitlines()]
                np.testing.assert_allclose([r['nav'] for r in ledger],[r['nav'] for r in oldrows],rtol=0,atol=1e-5)
                save(folder/'shadow-equivalence.json',dict(status='passed',days=666,decisions=142))
                diagnostics={}
                for year in [2024,2025,2026]:
                    records=[s['safety'] for s in steps if s['order']['execution_date']//10000==year]
                    x=np.array([s['raw_state']+s['original'] for s in records]);meta=critics[year][1]
                    z=(x-meta['mean'])/meta['scale'];shifts=np.abs(z.mean(0))
                    group=[s for s in labels if s['execution']//10000==year]
                    for s in group:
                        future=[r['nav'] for r in ledger if s['execution']<=r['date']<=s['last']]
                        s['continuing_ppo_label'],s['continuing_ppo_loss']=loss_label(future,s['origin'])
                    diagnostics[str(year)]=dict(observations=len(x),state_mean_abs_z=float(np.abs(z[:,:62]).mean()),
                        state_fraction_beyond_3sd=float((np.abs(z[:,:62])>3).mean()),
                        top_shift_dimensions=np.argsort(-shifts)[:10].tolist(),top_shift_values=np.sort(shifts)[-10:][::-1].tolist(),
                        training_category_mean=meta['mean'][42:46].tolist(),ppo_category_mean=x[:,42:46].mean(0).tolist(),
                        holding_label_evaluation=assessment([s['label'] for s in group],[s['probability'] for s in group],meta['training_prevalence']),
                        continuing_ppo_label_evaluation=assessment([s['continuing_ppo_label'] for s in group],[s['probability'] for s in group],meta['training_prevalence']))
                save(root/'state-drift-and-label-match.json',diagnostics);save(root/'ppo-state-labels.json',labels)
            report['filter']=dict(signals=len(steps),warnings=sum(s['safety']['triggered'] for s in steps),
                changed=sum(s['safety']['changed'] for s in steps),coverage_disabled=sum(not s['safety']['filter_enabled'] for s in steps))
            save(folder/'complete.json',report)
        registry.verify_frozen()
        assert hashes=={p:digest(cache/p) for p in hashes}
    save(root/f'{job}-complete.json',dict(status='completed' if job!='filtered' or failure is None else 'completed_with_infeasible_filter'))


def main(root):
    from run_treasury_reference import digest
    root.mkdir(parents=True,exist_ok=False)
    protocol=dict(mode='offline_comparison',baseline='frozen B4 learned mixture',
        temporal_calibration='previous year H1 epoch selection / H2 calibration, purged maturity',
        threshold=.5,calibrator='regularized monotone Platt; sparse-event fallback abstains',
        replacement='nearest feasible below-threshold original six candidates',
        no_safe_action='stop filtered account and preserve failure',cost_per_side=.001,turnover=.5,nonblind=True)
    save(root/'protocol.json',protocol)
    old=read(SOURCE/'code.json')
    for p,h in old.items():assert digest(ROOT/p)==h
    paths=[Path(__file__),ROOT/'src/cvar_portfolio/multiasset_ppo/safety_filter.py']
    save(root/'code.json',{**old,**{p.relative_to(ROOT).as_posix():digest(p) for p in paths}})
    save(root/'source-sha.json',{str(p.relative_to(ROOT)):digest(p) for p in [
        SOURCE/'protocol.json',SOURCE/'dataset-sha.json',B4/'registry.json',B4/'jobs/replay-evaluation/learned/complete.json']})
    for job in ['calibrate','shadow','filtered']:
        mark(root,'running',job=job)
        with (root/f'{job}.log').open('w',encoding='utf-8') as f:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(root),'--worker',job],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{job} failed; evidence retained')
    save(root/'complete.json',dict(status='completed',filtered_completed=(root/'filtered/complete.json').exists(),automatic_promotion=False))
    mark(root,'completed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker');a=p.parse_args();root=a.output.resolve()
    try:worker(root,a.worker) if a.worker else main(root)
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        if root.exists():save(root/f'{a.worker or "run"}-failed.json',dict(error=error));mark(root,'failed',job=a.worker)
        sys.exit(1)
