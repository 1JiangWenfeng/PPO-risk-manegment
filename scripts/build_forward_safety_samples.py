"""Build causal PPO-state samples; no risk-network fitting or policy promotion."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from run_expert_mixture import read,save,mark
B4=ROOT/'artifacts/joint-ppo/expert-mixture-resume-v2'


def worker(root,job):
    import numpy as np
    import psutil
    import torch
    from run_treasury_reference import digest
    from cvar_portfolio.multiasset_ppo.forward_risk_samples import (
        ForwardSingle,ForwardMixture,ForwardDriver,clone_window,paired_outcomes,pressure_flags)
    from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldPPO,CausalOldMarket
    from cvar_portfolio.multiasset_ppo import joint_run as joint,joint_market as jm
    from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
    from cvar_portfolio.multiasset_ppo.expert_mixture_registry import ExpertRegistry
    from cvar_portfolio.multiasset_ppo.expert_mixture_training import load_gate
    from cvar_portfolio.multiasset_ppo.training import load_checkpoint
    from cvar_portfolio.multiasset_ppo.environment import EXECUTION,metrics
    from cvar_portfolio.multiasset_ppo.allocation import AllocationError
    import run_report_rule_controls as common
    import audit_causal_old_account as audit
    from audit_five_state_emergencies import audit_contract_cashflows
    folder=root/job;folder.mkdir()
    resource=dict(available_memory_gib=psutil.virtual_memory().available/2**30,free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(folder/'resources.json',resource)
    if resource['available_memory_gib']<5 or resource['free_disk_gib']<4:raise RuntimeError('RESOURCE_BLOCKED: 5 GiB RAM and 4 GiB disk required')
    torch.set_num_threads(2)
    config=read(root/'protocol.json');boundaries=read(B4/'annual-boundaries.json')
    for name,h in read(root/'code.json').items():assert digest(ROOT/name)==h,name
    for name,h in read(root/'frozen-models.json').items():assert digest(ROOT/name)==h,name
    cache,hashes=common.bind_market_cache(folder)
    EXECUTION['cost_per_side']=.001;jm._forward_bonds=forward_bonds;joint.BOND=ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
    base,bonds,gold,inputs=joint._inputs(joint.CORRECTED,ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs==read(ROOT/'artifacts/joint-ppo/safety-critic-v1/inputs.json');save(folder/'inputs.json',inputs)
    market=CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    definitions={'single_balanced_2022':(20220101,20230131,2022,2022),
        'b4_development_2023':(20230101,20240131,2023,2023),
        'b4_evaluation_2024_2026':(20240102,20260930,2024,2026)}
    begin,end,lo,hi=definitions[job]
    policies={};is_b4=job.startswith('b4');registry=ExpertRegistry(read(B4/'registry.json'))
    years=range(lo,min(2026,end//10000)+1)
    for year in years:
        if is_b4:
            path=B4/f'gates/{year}/checkpoint-20.pt';receipt=read(path.parent/'receipt.json')
            assert digest(path)==receipt['checkpoint_sha256']
            assert receipt['trained_until']==boundaries[str(year)]['last_training_date']
            p,n,_,payload=load_gate(path)
        else:
            entry=registry.entries[str(year)]['balanced'];path=Path(entry['checkpoint'])
            assert digest(path)==entry['sha256']
            assert entry['trained_until']==boundaries[str(year)]['last_training_date']
            p,n,_,payload=load_checkpoint(path,restore_rng=False)
        assert payload['completed_episodes']==20
        p.eval();p.requires_grad_(False);policies[year]=(p,n)
    driver=ForwardDriver(policies,boundaries)
    ledger_dir=folder/'reference-account'
    env=(ForwardMixture(market,begin,end,True,registry=registry,record_dir=ledger_dir) if is_b4
         else ForwardSingle(market,begin,end,True,record_dir=ledger_dir))
    env.reset();records=[];failures=[];anchors=[];state_rows=[];gate_rows=[];hold_paths=[];dynamic_paths=[]
    def append(name,row):
        with (folder/name).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    for number,day in enumerate(env.signals):
        execution=int(market.dates[day+1]);anchor_year=execution//10000
        raw=CausalOldPPO.observation(env).copy();obs=env.observation().copy()
        flags=pressure_flags(raw);pressure=any(flags.values())
        eligible=bool(lo<=anchor_year<=hi and day+20<=env.end)
        seed=clone_window(env) if eligible else None
        action,version=driver.action(env)
        env.step(action)
        if not lo<=anchor_year<=hi:continue
        anchor=dict(signal=int(market.dates[day]),cutoff=int(market.dates[day-1]),execution=execution,
            policy_source=job,policy_family='B4' if is_b4 else 'single_balanced',policy_version=version,
            pressure=pressure,pressure_flags=flags,complete_horizon=eligible)
        anchors.append(anchor);append('anchors.jsonl',anchor)
        if not eligible:continue
        original=np.asarray(env.decisions[-1]['proposal'])
        candidates=[original]+([np.asarray(w) for w in config['pressure_auxiliary_candidates']] if pressure else [])
        for candidate,w in enumerate(candidates):
            try:result=paired_outcomes(seed,w,driver)
            except AllocationError as exc:
                failure=dict(**anchor,candidate=candidate,error=str(exc),status='infeasible_unlabelled')
                failures.append(failure);append('failures.jsonl',failure)
                if candidate==0:raise
                continue
            row=dict(**anchor,candidate=candidate,proposal=w.tolist(),exit=result['label_dates'][-1],
                label_dynamic=result['dynamic_label'],loss_dynamic=result['dynamic_loss'],
                label_hold=result['hold_label'],loss_hold=result['hold_loss'],origin_nav=result['origin_nav'],
                continuation_versions=result['continuation_versions'],continuation_decisions=result['dynamic_decisions'],
                fees_dynamic=result['dynamic_fees'],fees_hold=result['hold_fees'],
                original_action=candidate==0,b4_natural_calibration_eligible=bool(is_b4 and candidate==0),
                auxiliary_training_only=bool(candidate!=0 or not is_b4),
                gate_context_valid=is_b4,anchor_weight=1/len(candidates),scenario='historical_prices_no_synthetic_shocks')
            records.append(row);append('samples.jsonl',row)
            state_rows.append(raw.copy());gate_rows.append(obs[62:].copy() if is_b4 else np.zeros(15))
            hold_paths.append(result['hold_nav']);dynamic_paths.append(result['dynamic_nav'])
        if number%5==0:
            mark(root,'building_samples',source=job,decision=number+1,total=len(env.signals),samples=len(records),failed_candidates=len(failures))
            print(json.dumps(dict(decision=number+1,samples=len(records),failed_candidates=len(failures))),flush=True)
    # Original-action continuation must reproduce the real reference account's future path.
    daily={r['date']:r['nav'] for r in env.daily}
    for i,row in enumerate(records):
        if row['original_action']:
            dates=market.dates[(market.dates>=row['execution'])&(market.dates<=row['exit'])]
            np.testing.assert_allclose(dynamic_paths[i],[daily[int(d)] for d in dates],rtol=0,atol=.05)
    audit.YEARS=sorted({r['date']//10000 for r in env.daily})
    report,_,_=audit.account_audit(ledger_dir,100_000_000.,dict(full=metrics(env.daily),annual={}),fee_rate=.001,
        expected_days=len(env.daily),expected_decisions=len(env.signals))
    ledger=[json.loads(s) for s in (ledger_dir/'ledger.jsonl').read_text(encoding='utf-8').splitlines()]
    report['cashflow_audit']=audit_contract_cashflows(ledger,market);save(folder/'account-audit.json',report)
    prior=(B4/'jobs/replay-evaluation/learned/ledger.jsonl' if hi==2026 else
        ROOT/'artifacts/joint-ppo/expert-mixture-v1/jobs/replay-development/learned/ledger.jsonl')
    if is_b4:
        original_rows=[json.loads(s) for s in prior.read_text(encoding='utf-8').splitlines()]
        np.testing.assert_allclose([daily[r['date']] for r in original_rows],[r['nav'] for r in original_rows],rtol=0,atol=.05)
    registry.verify_frozen()
    np.savez_compressed(folder/'samples.npz',state=np.asarray(state_rows,np.float32),gate_context=np.asarray(gate_rows,np.float32),
        hold_nav=np.asarray(hold_paths),dynamic_nav=np.asarray(dynamic_paths),
        **{k:np.asarray([r[k] for r in records]) for k in ['signal','cutoff','execution','exit','candidate','proposal',
             'label_dynamic','label_hold','loss_dynamic','loss_hold','original_action','pressure',
             'b4_natural_calibration_eligible','auxiliary_training_only','gate_context_valid','anchor_weight']})
    summary={}
    for year in range(lo,hi+1):
        rows=[r for r in records if r['execution']//10000==year];natural=[r for r in rows if r['original_action']]
        summary[str(year)]=dict(samples=len(rows),natural_rows=len(natural),
            pressure_dates=len({r['signal'] for r in natural if r['pressure']}),
            natural_dynamic_positives=sum(r['label_dynamic'] for r in natural),natural_hold_positives=sum(r['label_hold'] for r in natural),
            auxiliary_rows=len(rows)-len(natural),all_dynamic_positives=sum(r['label_dynamic'] for r in rows),
            label_disagreements=sum(r['label_dynamic']!=r['label_hold'] for r in rows),
            unique_positive_dates=len({r['signal'] for r in rows if r['label_dynamic']}))
    assert hashes=={name:digest(cache/name) for name in hashes}
    save(folder/'complete.json',dict(status='completed_research_unverified',years=summary,failed_candidates=len(failures),
        natural_continuation_matches_reference=True,existing_B4_path_verified=is_b4,
        files={p.name:digest(p) for p in folder.glob('*') if p.is_file()}))


def main(root):
    from run_treasury_reference import digest
    root.mkdir(parents=True,exist_ok=False)
    config=read(ROOT/'configs/forward-safety-samples-v1.json');save(root/'protocol.json',config)
    old=read(ROOT/'artifacts/joint-ppo/safety-filter-v1/code.json')
    for p,h in old.items():assert digest(ROOT/p)==h,p
    paths=[Path(__file__),ROOT/'configs/forward-safety-samples-v1.json',ROOT/'src/cvar_portfolio/multiasset_ppo/forward_risk_samples.py']
    save(root/'code.json',{**old,**{p.relative_to(ROOT).as_posix():digest(p) for p in paths}})
    frozen=read(ROOT/'artifacts/joint-ppo/safety-critic-v1/frozen-policies.json')
    for p,h in frozen.items():assert digest(ROOT/p)==h
    save(root/'frozen-models.json',frozen)
    results={}
    for job in config['sources']:
        mark(root,'running',job=job)
        with (root/f'{job}.log').open('w',encoding='utf-8') as f:
            result=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--output',str(root),'--worker',job],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError(f'{job} failed; retain outputs')
        results[job]=read(root/job/'complete.json');save(root/'summary.json',results)
    assert all(digest(ROOT/p)==h for p,h in frozen.items())
    save(root/'complete.json',dict(status='completed',main_target='dynamic_continuation_20d',auxiliary_target='hold_20d',
        frozen_models_unchanged=True,risk_models_trained=False,results=results))
    mark(root,'completed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker');a=p.parse_args();root=a.output.resolve()
    try:worker(root,a.worker) if a.worker else main(root)
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
        if root.exists():save(root/f'{a.worker or "run"}-failed.json',dict(error=error));mark(root,'failed',job=a.worker)
        sys.exit(1)
