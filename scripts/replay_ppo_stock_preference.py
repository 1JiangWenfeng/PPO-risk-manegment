"""Compare frozen PPO, its 50% stock preference, and the original HMM-CVaR allocation in 2022."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from cvar_portfolio.multiasset_ppo.data import (
    BUNDLE, REPO, Market, audit_etf_history, digest, save_json, validate_market_sources,
)
from cvar_portfolio.multiasset_ppo.environment import EXECUTION, PortfolioEnv, metrics, proposal_from_latent
from cvar_portfolio.multiasset_ppo.training import evaluate_policy, load_checkpoint
from cvar_portfolio.q5_multiasset.risk import weighted_cvar


class StockPreference(PortfolioEnv):
    def allocation(self, z, q, ranks, previous, scenarios, probabilities, equity, cap):
        from cvar_portfolio.multiasset_ppo.allocation import allocate

        proposal = proposal_from_latent(z)
        nonstock = proposal[1:].sum()
        if nonstock <= 0:
            raise ValueError('invalid non-stock preference')
        proposal = np.r_[.50, .50 * proposal[1:] / nonstock]
        target = allocate(q, ranks, previous, scenarios, probabilities, equity, cap, proposal, self.controlled)
        return proposal, target


class HMMReference(PortfolioEnv):
    def allocation(self, z, q, ranks, previous, scenarios, probabilities, equity, cap):
        from q5risk.allocator import TURNOVER_CAP, allocate

        n = len(q)
        if previous[n + 1] != 0:
            raise ValueError('unexpected gold position in stock/bond reference')
        ids = np.flatnonzero((q > 0) | (previous[:n] > 0))
        stock_bond = scenarios[:, np.r_[ids, n]]
        reference = np.r_[equity * q, 1 - equity, 0.]
        prior = np.r_[previous[:n + 1], previous[-1]]
        budget = weighted_cvar(-(stock_bond @ reference[np.r_[ids, n]]), probabilities)
        if self.k == 0:
            full = reference.copy()
            info = dict(solver_status='initial_reference', fallback='initial_reference')
        else:
            full, info = allocate(q, ranks, prior, stock_bond, ids, equity, cap, budget, .95,
                                  'relative_hard', fixed_stock=True, probabilities=probabilities)
        risk = weighted_cvar(-(stock_bond @ full[np.r_[ids, n]]), probabilities)
        turnover = float(np.abs(full - prior).sum() / 2)
        w = np.r_[full[:n + 1], 0., full[-1]]
        category = [float(w[:n].sum()), *w[-3:].tolist()]
        if self.k and turnover > TURNOVER_CAP + 2e-6:
            raise ValueError('original HMM target turnover outside limit')
        if info['fallback'] in ('none', 'initial_reference'):
            if (abs(category[0] - equity) > 2e-6 or risk > budget + 2e-6
                    or w[:n].max() > cap + 2e-6 or abs(w.sum() - 1) > 2e-6
                    or w.min() < -2e-6 or np.max((w[:n] - previous[:n])[q == 0], initial=0.) > 2e-6):
                raise ValueError('HMM target certificate failed')
        info.update(budget=budget, target_cvar=risk, target_turnover=turnover,
                    turnover_cap=1. if self.k == 0 else TURNOVER_CAP,
                    turnover_relaxation=0., turnover_relaxed=False, category_weights=category,
                    hmm_stock_target=equity)
        return np.array([equity, 1 - equity, 0., 0.]), dict(weights=w.tolist(), certificate=info)


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return list(map(json.loads, stream))


def audit_account(env, dates, expected_budget):
    """Reconcile the saved net value and executed trades, and summarize the risk certificates."""
    ledger_path = next(env.record_dir.glob('*-ledger.jsonl'))
    decisions = read_rows(next(env.record_dir.glob('*-decisions.jsonl')))
    if [row['signal_date'] for row in decisions] != list(map(int, env.market.dates[env.signals])):
        raise ValueError('weekly decision calendar differs')
    if len(decisions) != len(expected_budget):
        raise ValueError('weekly common budget coverage differs')
    prior_nav = prior_cash = 1_000_000.
    prior_units = {}
    turnover = 0.
    max_cash_error = max_nav_error = 0.
    daily_metrics = []
    with ledger_path.open(encoding='utf-8') as stream:
        for date, line in zip(dates, stream, strict=True):
            row = json.loads(line)
            if row['date'] != date:
                raise ValueError('accounts must cover identical trading days')
            day = int(np.searchsorted(env.market.dates, date))
            units = row['units']
            names = prior_units.keys() | units.keys()
            quotes = env.market.quotes(day, sorted(names))
            cashflows = [(units.get(code, 0.) - prior_units.get(code, 0.)) * quotes[code] for code in names]
            notional = math.fsum(abs(x) for x in cashflows)
            fee = notional * EXECUTION['cost_per_side']
            turnover += notional / (2 * prior_nav)
            cash = prior_cash - math.fsum(cashflows) - fee
            nav = cash + math.fsum(units[code] * quotes[code] for code in units)
            max_cash_error = max(max_cash_error, abs(cash - row['cash']))
            max_nav_error = max(max_nav_error, abs(nav - row['nav']))
            if abs(fee - row['fee']) > 1e-6 or abs(row['nav'] / prior_nav - 1 - row['return_net']) > 1e-12:
                raise ValueError('fee/return reconciliation failed')
            prior_nav, prior_cash, prior_units = row['nav'], row['cash'], units
            daily_metrics.append({k: row[k] for k in ('date', 'return_net', 'fee', 'maximum_drawdown',
                                                     'excess', 'categories')})
    if max(max_cash_error, max_nav_error) > 1e-6:
        raise ValueError('cash/NAV reconciliation failed')
    certificates = [d['target']['certificate'] for d in decisions]
    np.testing.assert_allclose([c['budget'] for c in certificates], expected_budget, atol=1e-12, rtol=0)
    target_excess = np.array([c['target_cvar'] - c['budget'] for c in certificates])
    target_stock = np.array([c['category_weights'][0] for c in certificates])
    return dict(**metrics(daily_metrics), ending_nav=prior_nav, total_return=prior_nav / 1e6 - 1,
                decisions=len(decisions), annual_turnover=turnover * 252 / len(daily_metrics),
                q5_stock_target_mean=float(target_stock.mean()), first_stock_target=float(target_stock[0]),
                stock_targets_at_50=int(np.sum(np.abs(target_stock - .5) <= 2e-6)),
                target_breach_signals=int(np.sum(target_excess > 2e-6)),
                target_binding_signals=int(np.sum(np.abs(target_excess) <= 2e-6)),
                max_daily_budget_excess=max(row['excess'] for row in daily_metrics),
                turnover_relaxations=sum(c['turnover_relaxed'] for c in certificates),
                max_target_turnover=max(c['target_turnover'] for c in certificates),
                fallback_counts=dict(Counter(c.get('fallback', 'none') for c in certificates)),
                max_cash_audit_error=max_cash_error, max_nav_audit_error=max_nav_error)


def run(folder):
    base = REPO / 'artifacts/multiasset-ppo'
    frozen = base / 'first-round-v1/cvar'
    forward = base / 'forward-complete-v1'
    etf = base / 'inputs-v1/etf'
    checkpoint = frozen / 'policy/checkpoint-20.pt'
    baseline_path = frozen / 'validation.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    manifest = json.loads((frozen / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete':
        raise ValueError('frozen PPO-CVaR source did not complete')
    for section in [forward, etf]:
        entry = 'complete.json' if section == forward else 'manifest.json'
        key = 'forward_manifest' if section == forward else 'etf_manifest'
        if digest(section / entry) != manifest[key]:
            raise ValueError(f'PPO validation source changed: {section.name}')
    verify = json.loads((forward / 'complete.json').read_text(encoding='utf-8'))['files']
    for name, sha in verify.items():
        if digest(forward / name) != sha:
            raise ValueError(f'forward file changed: {name}')
    if (validate_market_sources() != manifest['market_source_hashes']
            or audit_etf_history(etf) != manifest['etf_verified_hashes']):
        raise ValueError('market inputs differ from original validation')
    allocator = 'q5risk/allocator.py'
    expected = json.loads((BUNDLE / 'configs/files.sha256.json').read_text(encoding='utf-8'))[allocator]
    if digest(BUNDLE / allocator) != expected:
        raise ValueError('original HMM allocator changed')
    sources = [Path(__file__).resolve(), checkpoint, baseline_path, frozen / 'manifest.json',
               forward / 'complete.json', etf / 'manifest.json', BUNDLE / allocator]
    sources += [REPO / relative for relative in manifest['source_hashes']]
    hashes = {str(path.relative_to(REPO)): digest(path) for path in sources}
    save_json(folder / 'inputs.json', dict(hashes=hashes, stock_preference=.5, initial_cash=1_000_000,
        fees=EXECUTION['cost_per_side'], dates=[20220104, 20221230],
        comparison='frozen-PPO replay; original HMM allocator with common prices and ledger',
        hmm_initial_deployment='original first-signal reference, exempt from target turnover cap',
        market=manifest['market_source_hashes'], etf=manifest['etf_verified_hashes']))
    market = Market(forward, etf)
    if json.loads((forward / 'stock_codes.json').read_text(encoding='utf-8')) != market.stocks:
        raise ValueError('forward stock order changed')
    market.attach_scores(np.load(forward / 'dates.npy'), np.load(forward / 'scores.npy', mmap_mode='r'))
    policy, normalizer, _, checkpoint_data = load_checkpoint(checkpoint, restore_rng=False)
    if checkpoint_data['completed_episodes'] != 20:
        raise ValueError('expected final frozen checkpoint')
    dates = [int(d) for d in market.dates if 20220104 <= d <= 20221230]
    if len(dates) != 242:
        raise ValueError('expected 242 trading days')
    expected_budget = [x['budget'] for x in baseline['infos']]
    results = {}
    for name, env_type in [('ppo_cvar', PortfolioEnv), ('ppo_stock50_cvar', StockPreference),
                           ('hmm_cvar', HMMReference)]:
        started = time.monotonic()
        env = env_type(market, dates[0], dates[-1], True, record_dir=folder / name)
        if name == 'hmm_cvar':
            env.reset()
            for _ in env.signals:
                env.step(None)
        else:
            replay = evaluate_policy(env, policy, normalizer)
            if name == 'ppo_cvar':
                np.testing.assert_array_equal(replay['actions'], baseline['actions'])
                for key, expected_value in baseline['metrics'].items():
                    np.testing.assert_allclose(metrics(env.daily)[key], expected_value, atol=1e-10, rtol=0)
        result = audit_account(env, dates, expected_budget)
        if name != 'hmm_cvar' and result['target_breach_signals']:
            raise ValueError('PPO target violates hard CVaR budget')
        result['seconds'] = time.monotonic() - started
        save_json(folder / name / 'metrics.json', result)
        results[name] = result
        print(json.dumps(dict(arm=name, **result), ensure_ascii=False), flush=True)
    for path, sha in hashes.items():
        if digest(REPO / path) != sha:
            raise ValueError(f'source changed during replay: {path}')
    output_hashes = {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    save_json(folder / 'complete.json', dict(status='complete', metrics=results, files=output_hashes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(output)
    except Exception:
        save_json(output / 'failed.json', dict(status='failed', traceback=traceback.format_exc()))
        raise
