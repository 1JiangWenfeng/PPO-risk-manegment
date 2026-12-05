"""Finite, sequential, process-isolated expert/gate experiment (no live trading)."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def save(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def mark(root, stage, **kw):
    save(root/'status.json', dict(time=datetime.now().isoformat(), pid=os.getpid(), stage=stage, **kw))


def controller(root):
    root.mkdir(parents=True, exist_ok=False)
    jobs = ['prepare']
    for year in (2022, 2023):
        jobs += [f'expert-{year}-{name}' for name in ('conservative', 'balanced', 'aggressive')]
    jobs += ['gate-2023', 'replay-development']
    for year in (2024, 2025, 2026):
        jobs += [f'expert-{year}-{name}' for name in ('conservative', 'balanced', 'aggressive')]
        jobs += [f'gate-{year}']
    jobs += ['replay-evaluation']
    save(root/'schedule.json', dict(jobs=jobs, expert_models=15, gate_models=4,
        reason='all experts freshly trained to avoid assuming checkpoint identity', episodes_per_model=20))
    for i, job in enumerate(jobs):
        mark(root, 'running', job=job, job_number=i+1, total_jobs=len(jobs))
        with (root/f'{job}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                '--root', str(root), '--worker', job], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            mark(root, 'failed', job=job, returncode=result.returncode)
            raise RuntimeError(f'{job} failed; preserved evidence in {root}')
    mark(root, 'completed', jobs=len(jobs))
    save(root/'complete.json', dict(status='completed_research_unverified', jobs=jobs,
        automatic_promotion=False, nonblind_research=True))


def worker(root, job):
    # Heavy imports belong to the worker; controller exits each stage completely.
    import gc
    from dataclasses import asdict, replace
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    from cvar_portfolio.multiasset_ppo import joint_run as joint, joint_market as jm
    from cvar_portfolio.multiasset_ppo.environment import EXECUTION, calendar, metrics
    from cvar_portfolio.multiasset_ppo.causal_old_budget import CausalOldMarket, CausalOldPPO
    from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
    from cvar_portfolio.multiasset_ppo.training import PPOConfig, load_checkpoint
    from cvar_portfolio.multiasset_ppo.expert_mixture_training import train, load_gate
    from cvar_portfolio.multiasset_ppo.expert_mixture_environment import (
        RiskExpertEnvironment, MixtureEnvironment, CausalRiskParityEnvironment)
    from cvar_portfolio.multiasset_ppo.expert_mixture_registry import ExpertRegistry, NAMES, PENALTIES
    from run_report_rule_controls import bind_market_cache
    from run_treasury_reference import digest
    import audit_causal_old_account as audit
    from audit_five_state_emergencies import audit_contract_cashflows
    work = root/'jobs'/job; work.mkdir(parents=True, exist_ok=False)
    resources = dict(available_memory_gib=psutil.virtual_memory().available/2**30,
        free_disk_gib=psutil.disk_usage(str(ROOT)).free/2**30)
    save(work/'resources.json', resources)
    if resources['available_memory_gib'] < 5 or resources['free_disk_gib'] < 8:
        raise RuntimeError('RESOURCE_BLOCKED: requires 5 GiB RAM after imports and 8 GiB disk')
    torch.set_num_threads(2)
    prior = ROOT/'artifacts/joint-ppo/causal-old-budget-v5'
    cfg = PPOConfig(**read(prior/'protocol.json')['ppo'])
    assert cfg.episodes == 20 and (cfg.hidden_width_1, cfg.hidden_width_2) == (128, 64)
    code_paths = [Path(__file__), *list((ROOT/'src/cvar_portfolio/multiasset_ppo').glob('*.py')),
        *list((ROOT/'src/cvar_portfolio/q5_multiasset').glob('*.py')),
        ROOT/'scripts/run_report_rule_controls.py', ROOT/'scripts/audit_causal_old_account.py']
    code = {p.relative_to(ROOT).as_posix():digest(p) for p in code_paths}
    if job == 'prepare':
        for name, sha in read(prior/'code.json').items():
            assert digest(ROOT/name) == sha, f'Frozen source changed: {name}'
        save(root/'code.json', code)
        save(root/'protocol.json', dict(ppo=asdict(cfg), penalties=PENALTIES, gate_widths=[32,16],
            baseline=str(prior), risk_states=3, cost_per_side=.001, strict_turnover=.5,
            expert_inputs=62, gate_inputs=77, gate_raw_actions=2, training_start=20210104,
            gate_start=20220101, evaluation=[20240102,20260930], nonblind_research=True,
            safety_critic=False, automatic_promotion=False))
    else:
        assert read(root/'code.json') == code, 'implementation changed after preparation'
    cache, hashes = bind_market_cache(work)
    EXECUTION['cost_per_side'] = .001
    jm._forward_bonds = forward_bonds
    joint.BOND = ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
    base, bonds, gold, inputs = joint._inputs(joint.CORRECTED,
        ROOT.parent/'数据/02_国债资产.zip', ROOT.parent/'数据/03_黄金资产.zip', 'q5', load_etf=False)
    original_inputs = read(prior/'inputs.json')
    assert {k:v for k,v in inputs.items() if k!='stock_market_manifest'} == {
        k:v for k,v in original_inputs.items() if k!='stock_market_manifest'}
    save(work/'inputs.json', inputs)
    market = CausalOldMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    boundaries = {}
    for year in range(2022,2027):
        signals, _ = calendar(market.dates, year*10000+101, min(year*10000+1231,joint.END), market.ready)
        cutoff = int(market.dates[signals[0]-1])
        train_signals, _ = calendar(market.dates, 20210104, cutoff, market.ready)
        boundaries[str(year)] = dict(first_signal=int(market.dates[signals[0]]),
            last_training_date=cutoff, decisions=len(train_signals))
    for year, entry in read(prior/'annual-boundaries.json').items():
        assert boundaries[year] == entry
    if job == 'prepare':
        save(root/'annual-boundaries.json', boundaries)
    else:
        assert boundaries == read(root/'annual-boundaries.json')

    def registry():
        entries = {}
        for year in range(2022,2027):
            p = root/f'experts/{year}'
            if not all((p/name/'receipt.json').exists() for name in NAMES):
                continue
            entries[str(year)] = {}
            for name in NAMES:
                receipt = read(p/name/'receipt.json')
                if receipt['trained_until'] != boundaries[str(year)]['last_training_date']:
                    raise ValueError('expert receipt boundary changed')
                entries[str(year)][name] = receipt
        return ExpertRegistry(entries)

    if job == 'prepare':
        policy, norm, _, _ = load_checkpoint(prior/'policy-2024/checkpoint-20.pt', restore_rng=False)
        a = CausalOldPPO(market, 20240102, 20240202, True)
        b = RiskExpertEnvironment(market, 20240102, 20240202, True, penalty=.5)
        oa, ob = a.reset(), b.reset(); checks = []
        for _ in a.signals:
            np.testing.assert_array_equal(oa, ob)
            z = policy.act(torch.from_numpy(norm.transform(oa)), deterministic=True)[0].numpy()
            oa, ra, da, ia = a.step(z); ob, rb, db, ib = b.step(z)
            assert ra == rb and da == db and a.state == b.state
            assert a.decisions[-1]['target'] == b.decisions[-1]['target']
            checks.append(dict(signal=ia['signal_date'], reward=ra))
        save(work/'balanced-equivalence.json', dict(status='passed', steps=checks))
        del a,b; gc.collect()
        # Complete earliest training trajectory before starting optimization.
        probe = RiskExpertEnvironment(market,20210104,boundaries['2022']['last_training_date'],True)
        probe.reset()
        for _ in probe.signals:
            probe.step(np.zeros(3))
        save(work/'continuous-preflight.json', dict(status='passed', decisions=len(probe.signals),
            days=len(probe.daily), scope='neutral actions on earliest complete training path; no guarantee for other paths'))
        save(root/'registry.json', {})
    elif job.startswith('expert-'):
        _, ys, name = job.split('-'); year = int(ys)
        cutoff = boundaries[ys]['last_training_date']
        env = RiskExpertEnvironment(market,20210104,cutoff,True,penalty=PENALTIES[name])
        folder = root/f'experts/{year}/{name}'
        identity = dict(role=name, trained_until=cutoff, ppo=asdict(cfg), inputs=inputs,
            code_sha256=digest(root/'code.json'), penalty=PENALTIES[name])
        result = train(env,folder,cfg,identity=identity)
        checkpoint = folder/'checkpoint-20.pt'
        save(folder/'receipt.json', dict(checkpoint=str(checkpoint), sha256=digest(checkpoint),
            trained_until=cutoff, name=name, decisions=len(env.signals), completed_episodes=20,
            initial_parameter_sha256=read(folder/'config.json')['initial_parameter_sha256']))
        save(root/'registry.json', registry().entries)
    elif job.startswith('gate-'):
        year = int(job.split('-')[1]); cutoff = boundaries[str(year)]['last_training_date']
        reg = registry()
        gate_cfg = replace(cfg, hidden_width_1=32, hidden_width_2=16)
        env = MixtureEnvironment(market,20220101,cutoff,True,registry=reg)
        identity = dict(role='gate', trained_until=cutoff, ppo=asdict(gate_cfg), inputs=inputs,
            code_sha256=digest(root/'code.json'), experts=reg.entries)
        result = train(env,root/f'gates/{year}',gate_cfg,gate=True,identity=identity)
        reg.verify_frozen()
        p,n,_,_ = load_gate(root/f'gates/{year}/checkpoint-20.pt')
        np.testing.assert_array_equal(p.actor[0].weight.detach().numpy(), result.policy.actor[0].weight.detach().numpy())
        save(root/f'gates/{year}/receipt.json', dict(trained_until=cutoff, completed_episodes=20,
            checkpoint_sha256=digest(root/f'gates/{year}/checkpoint-20.pt'), frozen_experts_verified=True))
    elif job.startswith('replay-'):
        development = job.endswith('development')
        begin, end = (20230101,20231229) if development else (20240102,20260930)
        reg = registry(); results = {}; navs = {}
        arms = ['risk_parity','equal','regime',*NAMES,'learned']
        if not development:
            arms.insert(0, 'original_ppo')
        gates = {}
        for year in ([2023] if development else [2024,2025,2026]):
            gates[year] = load_gate(root/f'gates/{year}/checkpoint-20.pt')[:2]
        original = {} if development else {y:load_checkpoint(prior/f'policy-{y}/checkpoint-20.pt',restore_rng=False)[:2]
            for y in [2024,2025,2026]}
        for arm in arms:
            folder = work/arm; folder.mkdir()
            if arm == 'original_ppo':
                env = RiskExpertEnvironment(market,begin,end,True,record_dir=folder)
            elif arm == 'risk_parity':
                env = CausalRiskParityEnvironment(market,begin,end,True,record_dir=folder)
            else:
                env = MixtureEnvironment(market,begin,end,True,record_dir=folder,registry=reg,mode=arm)
            obs = env.reset()
            expected_dates = market.dates[(market.dates>=begin)&(market.dates<=end)]
            assert market.dates[env.signals[0]+1] == expected_dates[0], 'evaluation must start at first execution'
            for day in env.signals:
                action = np.zeros(2 if isinstance(env,MixtureEnvironment) else 3)
                year = int(market.dates[day+1])//10000
                if arm in ('learned','original_ppo'):
                    p,n = (gates if arm=='learned' else original)[year]
                    action = p.act(torch.from_numpy(n.transform(obs)), deterministic=True)[0].numpy()
                obs,_,_,_ = env.step(action)
            reg.verify_frozen()
            assert [r['date'] for r in env.daily] == expected_dates.tolist(), 'evaluation date coverage differs'
            # Audit supports arbitrary years via its explicitly imported year list.
            audit.YEARS = sorted({r['date']//10000 for r in env.daily})
            report, rows, steps = audit.account_audit(folder,100_000_000.,
                dict(full=metrics(env.daily),annual={}),fee_rate=.001,
                expected_days=len(env.daily),expected_decisions=len(env.signals))
            for step in steps:
                c = step['target']['certificate']
                assert c['account_cutoff']==c['market_cutoff']==step['cutoff'] and c['risk_state_count']==3
                if 'mixture' in step:
                    m = step['mixture']; np.testing.assert_allclose(np.asarray(m['mixing'])@m['expert_proposals'],step['proposal'],atol=1e-12)
            ledger = [json.loads(s) for s in (folder/'ledger.jsonl').open(encoding='utf-8')]
            report['cashflow_audit'] = audit_contract_cashflows(ledger, market)
            save(folder/'complete.json',report); results[arm]=report
            navs[arm]=[r['nav']/100_000_000. for r in ledger]
            save(work/'comparison.json',results)
            dates = [r['date'] for r in ledger]
            pd.DataFrame(dict(date=dates,**navs)).to_csv(work/'nav.csv',index=False)
            del env, ledger; gc.collect()
        pd.DataFrame([dict(method=k,**v['full']) for k,v in results.items()]).to_csv(work/'metrics.csv',index=False,encoding='utf-8-sig')
    else:
        raise ValueError(job)
    assert hashes == {name:digest(cache/name) for name in hashes}
    assert read(root/'code.json') == {p.relative_to(ROOT).as_posix():digest(p) for p in code_paths}
    save(work/'complete.json',dict(status='completed',job=job,consumed_inputs_unchanged=True))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--worker')
    args=parser.parse_args()
    try:
        if args.worker:
            worker(args.root.resolve(),args.worker)
        else:
            controller(args.root.resolve())
    except Exception:
        trace=traceback.format_exc()
        if args.root.exists():
            save(args.root/(f'{args.worker}-failed.json' if args.worker else 'failed.json'),dict(error=trace))
        print(trace,flush=True)
        sys.exit(1)
