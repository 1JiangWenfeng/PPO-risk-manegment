"""Replay a fixed four-way allocation under the frozen PPO-CVaR portfolio rules."""
import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from replay_ppo_stock_preference import audit_account, read_rows
from run_ppo_annual_comparison import BEGIN, END, ROOT, load_market, read, verify_inputs
from cvar_portfolio.multiasset_ppo.data import digest, save_json
from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv


def returns_and_budgets(path):
    days, returns, budgets = [], [], []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            days.append(row['date'])
            returns.append(row['return_net'])
            budgets.append(row['budget'])
    return np.asarray(days), np.asarray(returns), np.asarray(budgets)


def proposal_statistics(records):
    p = np.array([d['proposal'] for d in records])
    t = np.array([d['target']['certificate']['category_weights'] for d in records])
    distance = np.abs(p - .25).sum(axis=1) / 2
    adjustment = np.abs(t - p).sum(axis=1) / 2
    return dict(mean=p.mean(axis=0).tolist(), minimum=p.min(axis=0).tolist(),
                maximum=p.max(axis=0).tolist(), std=p.std(axis=0).tolist(),
                mean_half_l1_from_equal=float(distance.mean()),
                max_half_l1_from_equal=float(distance.max()),
                mean_weekly_half_l1_change=float(np.abs(np.diff(p, axis=0)).sum(axis=1).mean() / 2),
                first_target=t[0].tolist(),
                noninitial_material_projection_count=int(np.sum(adjustment[1:] > 2e-6)),
                noninitial_max_projection=float(adjustment[1:].max()))


def run(folder):
    frozen = ROOT / 'annual-compare-2024-2026-v1'
    complete = read(frozen / 'complete.json')
    if complete['status'] != 'complete':
        raise ValueError('annual comparison is incomplete')
    spec = read(frozen / 'inputs.json')
    verify_inputs(spec)
    baseline = frozen / 'ppo_cvar'
    base_ledger = next(baseline.glob('*-ledger.jsonl'))
    base_signals = next(baseline.glob('*-decisions.jsonl'))
    sources = {
        str(path.relative_to(frozen)): digest(path)
        for path in (frozen / 'inputs.json', base_ledger, base_signals, baseline / 'metrics.json')
    }
    for name, sha in sources.items():
        if sha != complete['files'][name]:
            raise ValueError(f'frozen comparison file changed: {name}')
    manifest = dict(frozen_run_manifest=digest(frozen / 'complete.json'), reference_files=sources,
                    replay_source=digest(Path(__file__)), proposal=[.25] * 4,
                    optimizer='original PPO-CVaR optimizer, including common Q5 bucket optimization',
                    dates=[BEGIN, END], source_a500_backfill=True)
    save_json(folder / 'inputs.json', manifest)
    reference = read_rows(base_signals)
    dates, ppo_returns, budgets = returns_and_budgets(base_ledger)
    market = load_market()
    env = PortfolioEnv(market, BEGIN, END, True, record_dir=folder / 'equal_cvar')
    if list(map(int, market.dates[env.signals])) != [d['signal_date'] for d in reference]:
        raise ValueError('fixed and PPO accounts require the same signal calendar')
    env.reset()
    for _ in env.signals:
        env.step(np.zeros(3))
    expected_budget = [d['target']['certificate']['budget'] for d in reference]
    fixed = audit_account(env, dates.tolist(), expected_budget)
    records = read_rows(next(env.record_dir.glob('*-decisions.jsonl')))
    np.testing.assert_array_equal([d['proposal'] for d in records], np.full((142, 4), .25))
    if fixed['target_breach_signals']:
        raise ValueError('fixed strategy target violated the common CVaR budget')
    fixed_dates, fixed_returns, fixed_budgets = returns_and_budgets(next(env.record_dir.glob('*-ledger.jsonl')))
    np.testing.assert_array_equal(dates, fixed_dates)
    np.testing.assert_allclose(budgets, fixed_budgets, rtol=0, atol=1e-12)
    ppo = complete['metrics']['ppo_cvar']
    annual = {}
    for year in (2024, 2025, 2026):
        mask = dates // 10000 == year
        annual[str(year)] = dict(days=int(mask.sum()),
                                ppo_cvar=float(np.prod(1 + ppo_returns[mask]) - 1),
                                equal_cvar=float(np.prod(1 + fixed_returns[mask]) - 1))
    result = dict(status='complete', metrics={'ppo_cvar': ppo, 'equal_cvar': fixed},
                  ppo_proposals=proposal_statistics(reference),
                  fixed_proposals=proposal_statistics(records), annual_returns=annual,
                  return_correlation=float(np.corrcoef(ppo_returns, fixed_returns)[0, 1]),
                  annualized_tracking_error=float(np.std(ppo_returns - fixed_returns, ddof=1) * np.sqrt(252)),
                  known_data_limitation='shared A500 pre-release data availability bias')
    result['files'] = {str(p.relative_to(folder)): digest(p) for p in folder.rglob('*') if p.is_file()}
    save_json(folder / 'complete.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(output)
    except Exception:
        save_json(output / 'failed.json', dict(status='failed', traceback=traceback.format_exc()))
        raise
