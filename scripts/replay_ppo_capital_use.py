"""Compare wider turnover and lower cash preference using the frozen annual PPO policies."""
import argparse
import json
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np
import torch

from replay_ppo_stock_preference import audit_account, read_rows
from replay_ppo_equal_weight import returns_and_budgets
from run_ppo_annual_comparison import BEGIN, END, ROOT, YEARS, load_market, read, verify_inputs
from cvar_portfolio.multiasset_ppo import allocation
from cvar_portfolio.multiasset_ppo.data import digest, save_json
from cvar_portfolio.multiasset_ppo.environment import PortfolioEnv, proposal_from_latent
from cvar_portfolio.multiasset_ppo.training import load_checkpoint


class CapitalUseEnv(PortfolioEnv):
    def __init__(self, market, record_dir, *, turnover_limit, cash_preference):
        super().__init__(market, BEGIN, END, True, record_dir=record_dir)
        self.turnover_limit = turnover_limit
        self.cash_preference = cash_preference

    def allocation(self, z, q, ranks, previous, scenarios, probabilities, equity, cap):
        proposal = proposal_from_latent(z)
        if proposal[-1] > self.cash_preference:
            proposal[:-1] *= (1 - self.cash_preference) / proposal[:-1].sum()
            proposal[-1] = self.cash_preference
        # This single-threaded replay overrides the documented scalar only for this solve.
        with patch.object(allocation, 'TURNOVER_CAP', self.turnover_limit):
            result = allocation.allocate(q, ranks, previous, scenarios, probabilities,
                                         equity, cap, proposal, True)
        return proposal, result


def decision_summary(records, limit):
    certificates = [d['target']['certificate'] for d in records]
    proposal = np.array([d['proposal'] for d in records])
    targets = np.array([c['category_weights'] for c in certificates])
    turnover = np.array([c['target_turnover'] for c in certificates])
    slack = np.array([c['budget'] - c['target_cvar'] for c in certificates])
    return dict(mean_proposal=proposal.mean(axis=0).tolist(), first_target=targets[0].tolist(),
                mean_target=targets.mean(axis=0).tolist(),
                mean_weekly_category_change=float(np.abs(np.diff(proposal, axis=0)).sum(axis=1).mean() / 2),
                mean_target_turnover=float(turnover.mean()),
                max_post_opening_target_turnover=float(turnover[1:].max()),
                turnover_cap_hits=int(np.sum(turnover >= limit - 2e-6)),
                min_cvar_slack=float(slack.min()))


def run(folder):
    frozen = ROOT / 'annual-compare-2024-2026-v1'
    frozen_marker = frozen / 'complete.json'
    complete = read(frozen_marker)
    if complete['status'] != 'complete':
        raise ValueError('annual comparison is incomplete')
    spec = read(frozen / 'inputs.json')
    verify_inputs(spec)
    baseline = frozen / 'ppo_cvar'
    base_ledger = next(baseline.glob('*-ledger.jsonl'))
    base_decisions = next(baseline.glob('*-decisions.jsonl'))
    paths = [frozen / 'inputs.json', base_ledger, base_decisions, baseline / 'metrics.json']
    paths.extend(frozen / f'policy-{y}/checkpoint-20.pt' for y in YEARS)
    sources = {str(p.relative_to(frozen)): digest(p) for p in paths}
    if any(complete['files'].get(name) != value for name, value in sources.items()):
        raise ValueError('frozen source or checkpoint changed')
    policies = {}
    for year in YEARS:
        evidence = read(frozen / f'policy-{year}/complete.json')
        checkpoint = frozen / f'policy-{year}/checkpoint-20.pt'
        plan = spec['schedule'][str(year)]
        if (evidence['inputs_sha256'] != digest(frozen / 'inputs.json')
                or evidence['checkpoint_sha256'] != digest(checkpoint)
                or evidence['through'] != plan['last_training_date']):
            raise ValueError(f'checkpoint timing or identity differs for {year}')
        policy, normalizer, _, state = load_checkpoint(checkpoint, restore_rng=False)
        if state['completed_episodes'] != 20:
            raise ValueError(f'incomplete training for {year}')
        policies[year] = (policy.eval(), normalizer)
    variants = {'turnover75': (.75, 1.), 'cash10': (.50, .10)}
    save_json(folder / 'inputs.json', dict(frozen_manifest=digest(frozen_marker), source_hashes=sources,
              script_sha256=digest(Path(__file__)), variants=variants,
              fee_per_side=spec['cost_per_side'], shared_cvar=True, a500_backfill=True))
    daily, original_returns, daily_budget = returns_and_budgets(base_ledger)
    original = read_rows(base_decisions)
    budget = [d['target']['certificate']['budget'] for d in original]
    metrics = {'ppo_cvar': complete['metrics']['ppo_cvar']}
    decisions = {'ppo_cvar': decision_summary(original, .50)}
    returns = {'ppo_cvar': original_returns}
    market = load_market()
    for name, (turnover, cash) in variants.items():
        print(f'START {name}', flush=True)
        env = CapitalUseEnv(market, folder / name, turnover_limit=turnover, cash_preference=cash)
        expected = [d['signal_date'] for d in original]
        if list(map(int, market.dates[env.signals])) != expected:
            raise ValueError('decision calendars differ')
        observation = env.reset()
        for day in env.signals:
            year = int(market.dates[day + 1] // 10000)
            if spec['schedule'][str(year)]['last_training_date'] >= int(market.dates[day]):
                raise ValueError('checkpoint training overlaps decision')
            policy, normalizer = policies[year]
            latent, _, _ = policy.act(torch.from_numpy(normalizer.transform(observation)), deterministic=True)
            observation, _, _, _ = env.step(latent.numpy())
        metrics[name] = audit_account(env, daily.tolist(), budget)
        if metrics[name]['target_breach_signals']:
            raise ValueError(f'CVaR target outside limit for {name}')
        records = read_rows(next(env.record_dir.glob('*-decisions.jsonl')))
        proposals = np.array([d['proposal'] for d in records])
        if np.any(proposals[:, -1] > cash + 1e-12):
            raise ValueError('cash preference was not applied')
        for d in records:
            c = d['target']['certificate']
            if not c['turnover_relaxed'] and c['turnover_cap'] != turnover:
                raise ValueError('turnover limit was not applied')
        decisions[name] = decision_summary(records, turnover)
        dates, returns[name], actual_budget = returns_and_budgets(next(env.record_dir.glob('*-ledger.jsonl')))
        np.testing.assert_array_equal(dates, daily)
        np.testing.assert_allclose(actual_budget, daily_budget, atol=1e-12, rtol=0)
        print(json.dumps(dict(arm=name, **metrics[name]), ensure_ascii=False), flush=True)
    annual = {
        str(year): {name: float(np.prod(1 + values[daily // 10000 == year]) - 1)
                    for name, values in returns.items()} for year in YEARS
    }
    files = {str(p.relative_to(folder)): digest(p) for p in folder.rglob('*') if p.is_file()}
    save_json(folder / 'complete.json', dict(status='complete', metrics=metrics,
              decisions=decisions, annual_returns=annual, files=files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    try:
        run(out)
    except Exception:
        save_json(out / 'failed.json', dict(status='failed', traceback=traceback.format_exc()))
        raise
