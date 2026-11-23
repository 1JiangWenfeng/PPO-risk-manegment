"""Train annual PPO checkpoints and replay the three accounts continuously in 2024–2026."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import psutil

from replay_ppo_stock_preference import HMMReference, StockPreference, audit_account
from cvar_portfolio.multiasset_ppo.data import BUNDLE, REPO, Market, audit_etf_history, digest
from cvar_portfolio.multiasset_ppo.data import save_json, validate_market_sources
from cvar_portfolio.multiasset_ppo.environment import EXECUTION, PortfolioEnv, calendar
from cvar_portfolio.multiasset_ppo.training import PPOConfig, load_checkpoint, train_ppo

ROOT = REPO / 'artifacts/multiasset-ppo'
FORWARD = ROOT / 'forward-complete-2026-v1'
ETF = ROOT / 'inputs-2026-v1/etf'
FORWARD_STATUS = ROOT / 'forward-annual-2026-v1/status.json'
BEGIN, END = 20240102, 20260930
YEARS = (2024, 2025, 2026)
ARMS = {'ppo_cvar': PortfolioEnv, 'ppo_stock50_cvar': StockPreference, 'hmm_cvar': HMMReference}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_status(path, status):
    temp = path.with_suffix('.tmp')
    save_json(temp, status)
    temp.replace(path)


def schedule(dates):
    rows, _ = calendar(dates, BEGIN, END, lambda _: True)
    if len(rows) != 142 or np.sum((dates >= BEGIN) & (dates <= END)) != 666:
        raise ValueError('expected 142 weekly signals and 666 daily sessions')
    plans = {}
    for year in YEARS:
        first = int(rows[(dates[rows + 1] // 10000) == year][0])
        first_signal = int(dates[first])
        cutoff = int(dates[(dates < first_signal) & (dates < year * 10000 + 101)][-1])
        plans[str(year)] = dict(first_signal=first_signal, first_execution=int(dates[first + 1]),
                                last_training_date=cutoff)
    return plans


def inputs():
    marker = read(FORWARD / 'complete.json')
    if marker['years'] != list(range(2019, 2027)):
        raise ValueError('annual scoring panel incomplete')
    for year, evidence in zip(marker['years'], marker['annual_evidence'], strict=True):
        if evidence['year'] != year or evidence['last_maturity'] >= year * 10000 + 101:
            raise ValueError('annual scoring model used an immature training label')
    for name, sha in marker['files'].items():
        if digest(FORWARD / name) != sha:
            raise ValueError(f'forward input changed: {name}')
    market = validate_market_sources()
    etf = audit_etf_history(ETF)
    paths = [Path(__file__), Path(__file__).with_name('replay_ppo_stock_preference.py')]
    paths += list((REPO / 'src/cvar_portfolio/multiasset_ppo').glob('*.py'))
    paths += [REPO / f'src/cvar_portfolio/{relative}' for relative in (
        'q5_four_bucket/allocation.py', 'q5_multiasset/contracts.py',
        'q5_multiasset/execution.py', 'q5_multiasset/risk.py')]
    original = read(BUNDLE / 'configs/files.sha256.json')
    for relative in ('q5risk/allocator.py', 'q5risk/regime.py', 'q5risk/model.py'):
        path = BUNDLE / relative
        if digest(path) != original[relative]:
            raise ValueError(f'original allocation source changed: {relative}')
        paths.append(path)
    return dict(
        forward_manifest=digest(FORWARD / 'complete.json'), etf=etf, market=market,
        sources={str(p.resolve().relative_to(REPO)): digest(p) for p in paths},
        schedule=schedule(np.load(ETF / 'dates.npy')), stock_preference=.5,
        initial_cash=1_000_000, cost_per_side=EXECUTION['cost_per_side'],
        checkpoint_selection='execution calendar year; expanding causal history, train a fresh seed-42 policy',
        initial_hmm='original initial deployment exemption; subsequent 50% turnover cap',
        evaluation_dates=[BEGIN, END], account_rollover='continuous across annual checkpoint changes',
        research_only=True, known_historical_evaluation=True)


def verify_inputs(spec):
    if digest(FORWARD / 'complete.json') != spec['forward_manifest']:
        raise ValueError('forward manifest changed')
    for name, expected in read(FORWARD / 'complete.json')['files'].items():
        if digest(FORWARD / name) != expected:
            raise ValueError(f'forward panel changed: {name}')
    for name, expected in spec['etf'].items():
        if digest(ETF / name) != expected:
            raise ValueError(f'ETF input changed: {name}')
    if validate_market_sources() != spec['market']:
        raise ValueError('market source identity changed')
    for name, expected in spec['sources'].items():
        if digest(REPO / name) != expected:
            raise ValueError(f'source changed during job: {name}')


def load_market(through=None):
    market = Market(FORWARD, ETF, through=through)
    if read(FORWARD / 'stock_codes.json') != market.stocks:
        raise ValueError('forward stock order differs from market data')
    dates = np.load(FORWARD / 'dates.npy')
    scores = np.load(FORWARD / 'scores.npy', mmap_mode='r')
    count = len(dates) if through is None else int(np.searchsorted(dates, through, side='right'))
    market.attach_scores(dates[:count], scores[:count])
    return market


def fit(folder, spec, year):
    out = folder / f'policy-{year}'
    through = spec['schedule'][str(year)]['last_training_date']
    market = load_market(through=through)
    env = PortfolioEnv(market, 20200414, through, True)
    run = dict(year=year, through=through, training_first=20200417,
               training_decisions=len(env.signals), inputs_sha256=digest(folder / 'inputs.json'))
    print(json.dumps(run), flush=True)
    train_ppo(env, out, config=PPOConfig())
    verify_inputs(spec)
    checkpoint = out / 'checkpoint-20.pt'
    save_json(out / 'complete.json', dict(**run, checkpoint_sha256=digest(checkpoint)))


def evaluate(folder, spec):
    import torch

    market = load_market()
    policies = {}
    for year in YEARS:
        out = folder / f'policy-{year}'
        evidence = read(out / 'complete.json')
        checkpoint = out / 'checkpoint-20.pt'
        if (evidence['year'] != year or evidence['inputs_sha256'] != digest(folder / 'inputs.json')
                or evidence['through'] != spec['schedule'][str(year)]['last_training_date']
                or evidence['checkpoint_sha256'] != digest(checkpoint)):
            raise ValueError(f'checkpoint binding changed for {year}')
        policy, normalizer, _, checkpoint_data = load_checkpoint(checkpoint, restore_rng=False)
        if checkpoint_data['completed_episodes'] != 20:
            raise ValueError('annual policy checkpoint is incomplete')
        policies[year] = (policy.eval(), normalizer)
    dates = [int(date) for date in market.dates if BEGIN <= date <= END]
    results = {}
    for name, env_type in ARMS.items():
        env = env_type(market, BEGIN, END, True, record_dir=folder / name)
        expected_signals, _ = calendar(market.dates, BEGIN, END, lambda _: True)
        np.testing.assert_array_equal(env.signals, expected_signals)
        expected_budget = [market.context(int(row))[-1] for row in env.signals]
        observation = env.reset()
        assignments = []
        for day in env.signals:
            execution = int(market.dates[day + 1])
            year = execution // 10000
            action = None
            if name != 'hmm_cvar':
                if spec['schedule'][str(year)]['last_training_date'] >= int(market.dates[day]):
                    raise ValueError('annual policy training overlaps the signal')
                policy, normalizer = policies[year]
                action, _, _ = policy.act(torch.from_numpy(normalizer.transform(observation)),
                                          deterministic=True)
                action = action.numpy()
                assignments.append(dict(signal_date=int(market.dates[day]), execution=execution, policy_year=year))
            observation, _, _, _ = env.step(action)
        result = audit_account(env, dates, expected_budget)
        if name != 'hmm_cvar' and result['target_breach_signals']:
            raise ValueError(f'PPO CVaR target outside the budget: {name}')
        save_json(folder / name / 'policy_assignment.json', assignments)
        save_json(folder / name / 'metrics.json', result)
        results[name] = result
        print(json.dumps(dict(arm=name, **result)), flush=True)
    verify_inputs(spec)
    files = {str(path.relative_to(folder)): digest(path) for path in folder.rglob('*')
             if path.is_file() and path.name not in ('status.json', 'evaluate.log')}
    save_json(folder / 'complete.json', dict(status='complete', metrics=results, files=files))


def manage(folder):
    path = folder / 'status.json'
    progress = dict(status='waiting_for_forward_data', stages=[])
    write_status(path, progress)
    deadline = time.monotonic() + 6 * 3600
    while True:
        state = read(FORWARD_STATUS)
        if state['status'] == 'complete':
            break
        if state['status'] in ('failed', 'resource_blocked') or time.monotonic() > deadline:
            raise RuntimeError(f'forward preparation unavailable: {state.get("stage")}')
        time.sleep(10)
    save_json(folder / 'inputs.json', inputs())
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', PYTHONIOENCODING='utf-8')
    stages = [(f'fit-{year}', ['--fit', str(year)], folder / f'policy-{year}/complete.json')
              for year in YEARS]
    stages.append(('evaluate', ['--evaluate'], folder / 'complete.json'))
    for name, arguments, marker in stages:
        if psutil.virtual_memory().available < 3 * 2**30 or psutil.disk_usage('E:/').free < 6 * 2**30:
            raise RuntimeError(f'insufficient capacity before {name}')
        progress.update(status='running', active_stage=name)
        write_status(path, progress)
        print(f'START {name}', flush=True)
        started = time.monotonic()
        with (folder / (name + '.log')).open('x', encoding='utf-8') as log:
            worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--out', str(folder),
                                     *arguments], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        progress['stages'].append(dict(stage=name, seconds=time.monotonic() - started,
                                       exit_code=worker.returncode))
        write_status(path, progress)
        if worker.returncode or not marker.exists():
            raise RuntimeError(f'{name} failed; see {name}.log')
    progress.update(status='complete', active_stage=None)
    write_status(path, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    child = parser.add_mutually_exclusive_group()
    child.add_argument('--fit', type=int, choices=YEARS)
    child.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    folder = args.out.resolve()
    if args.fit or args.evaluate:
        spec = read(folder / 'inputs.json')
        verify_inputs(spec)
        if args.fit:
            fit(folder, spec, args.fit)
        else:
            evaluate(folder, spec)
        return
    folder.mkdir(parents=True, exist_ok=False)
    try:
        manage(folder)
    except Exception as error:
        status = read(folder / 'status.json') if (folder / 'status.json').exists() else {}
        status.update(status='failed', error=str(error))
        write_status(folder / 'status.json', status)
        save_json(folder / 'failed.json', dict(error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
