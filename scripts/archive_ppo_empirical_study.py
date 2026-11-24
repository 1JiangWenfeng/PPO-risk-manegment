"""Archive existing PPO experiment evidence for the course report, without rerunning it."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / 'artifacts/multiasset-ppo'
OUT = REPO / 'docs/experiment-results'
STUDY = 'empirical-study-02-v1'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def annual_metrics(path):
    groups = defaultdict(list)
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            groups[row['date'] // 10000].append(row)
    result = {}
    for year, rows in groups.items():
        returns = np.array([r['return_net'] for r in rows])
        wealth = np.r_[1., np.cumprod(1 + returns)]
        losses = np.sort(-returns)[::-1]
        tail_mass = len(losses) * .05
        whole = math.floor(tail_mass)
        cvar = (losses[:whole].sum() + (tail_mass - whole) * losses[whole]) / tail_mass
        vol = float(returns.std(ddof=1) * np.sqrt(252))
        turnover = sum(sum(f['notional'] for f in r['fills']) / (2 * r['ledger']['previous_nav']) for r in rows)
        result[str(year)] = dict(
            days=len(rows), start=rows[0]['date'], end=rows[-1]['date'],
            total_return=float(wealth[-1] - 1),
            annual_return=float(wealth[-1] ** (252 / len(rows)) - 1),
            volatility=vol, sharpe=float(returns.mean() * 252 / vol), cvar95=float(cvar),
            maximum_drawdown=float((1 - wealth / np.maximum.accumulate(wealth)).max()),
            fees=sum(r['fee'] for r in rows), annual_turnover=turnover * 252 / len(rows),
            risk_breach_days=sum(r['excess'] > 2e-6 for r in rows),
            average_categories=np.mean([r['categories'] for r in rows], axis=0).tolist())
    return result


def main():
    target = OUT / f'{STUDY}.json'
    csv_target = OUT / f'{STUDY}.csv'
    if target.exists() or csv_target.exists():
        raise FileExistsError('Archived version already exists. Use a new explicit version.')
    runs = ('annual-compare-2024-2026-v1', 'equal25-2024-2026-v1', 'capital-use-2024-2026-v1')
    sources = {}
    records = {}
    for name in runs:
        folder = BASE / name
        marker = folder / 'complete.json'
        record = read(marker)
        if record['status'] != 'complete':
            raise ValueError(f'Run is incomplete: {name}')
        verified = {}
        for relative, expected in record['files'].items():
            path = folder / relative
            value = sha(path)
            if value != expected:
                raise ValueError(f'Historical evidence changed: {name}/{relative}')
            verified[relative] = dict(sha256=value, bytes=path.stat().st_size)
        sources[name] = dict(path=str(folder), marker_sha256=sha(marker), verified_files=verified)
        records[name] = record
    arms = {
        'ppo_cvar': (runs[0], 'ppo_cvar'),
        'ppo_stock50_cvar': (runs[0], 'ppo_stock50_cvar'),
        'hmm_cvar': (runs[0], 'hmm_cvar'),
        'equal_cvar': (runs[1], 'equal_cvar'),
        'turnover75': (runs[2], 'turnover75'),
        'cash10': (runs[2], 'cash10'),
    }
    results = {}
    csv_rows = []
    for label, (run, arm) in arms.items():
        metrics = records[run]['metrics'][arm]
        folder = BASE / run / arm
        ledger = next(folder.glob('*-ledger.jsonl'))
        annual = annual_metrics(ledger)
        np.testing.assert_allclose(np.prod([1 + x['total_return'] for x in annual.values()]) - 1,
                                   metrics['total_return'], atol=1e-12, rtol=0)
        results[label] = dict(run=run, account=str(folder), full_precision=metrics, yearly=annual)
        for period, values in [('full', metrics), *annual.items()]:
            row = dict(strategy=label, period=period)
            row.update({key: values[key] for key in (
                'days', 'total_return', 'annual_return', 'volatility', 'sharpe', 'cvar95',
                'maximum_drawdown', 'annual_turnover', 'fees', 'risk_breach_days')})
            row.update(zip(('stock', 'bond', 'gold', 'cash'), values['average_categories']))
            csv_rows.append(row)
    dependencies = {}
    roots = [BASE / f'forward-{y}-v1' for y in range(2019, 2027)]
    roots += [BASE / 'forward-complete-2026-v1', BASE / 'inputs-2026-v1/etf']
    for root in roots:
        for path in sorted(root.rglob('*')):
            if path.is_file():
                dependencies[str(path.relative_to(REPO))] = dict(sha256=sha(path), bytes=path.stat().st_size)
    design_docs = (
        'docs/PPO与HMM-CVaR年度前向评价进度.md',
        'docs/多资产PPO首轮训练进度.md',
        'docs/superpowers/specs/2026-11-23-multiasset-ppo-first-training-design.md',
        'docs/superpowers/specs/2026-11-23-multiasset-ppo-discussion.md',
    )
    for name in design_docs:
        dependencies[name] = dict(sha256=sha(REPO / name), bytes=(REPO / name).stat().st_size)
    archive = dict(
        study_id=STUDY, title='实证研究二：PPO-CVaR多资产配置及配置偏好对照', date='2026-11-24',
        report='docs/实证研究二_PPO与CVaR多资产配置研究.md',
        status='archived_descriptive_with_known_data_availability_bias',
        promoted=False, interval=[20240102, 20260930], days=666, signals=142,
        initial_cash=1_000_000, cost_per_side=.0005, seed=42,
        main_accounts=['ppo_cvar', 'ppo_stock50_cvar', 'hmm_cvar'],
        additional_accounts=['equal_cvar', 'turnover75', 'cash10'],
        source_runs=sources, accounts=results, retained_dependencies=dependencies,
        schedule=read(BASE / runs[0] / 'inputs.json')['schedule'],
        known_limitations=[
            'A500 pre-release backfill enters five used alpha features and historical PPO training',
            '2024-2026 evaluation history already viewed; fixed sensitivity studies are descriptive',
            'Single PPO random seed; no significance tests or matched-exposure risk-layer ablation',
            'HMM uses stock/bond assets with original initial deployment exemption',
            'Historical price adjustment, transaction status and real execution remain uncertified',
        ],
        cache_cleanup=dict(
            date='2026-11-24', deleted_rebuildable_matrices=16,
            policy='Existing prepared manifests retain original hashes. Rebuild missing matrices in a new directory before full-payload verification or retraining.',
            protected='Financial outputs, yearly model checkpoints, predictions and source evidence remain retained read-only.'),
        preservation='Retain all three financial runs, annual PPO checkpoints, supervised models and predictions, account ledgers, decisions and evidence. New experiments use independent identities.',
        code_sha256=sha(Path(__file__)))
    with csv_target.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    archive['metrics_csv'] = dict(path=str(csv_target.relative_to(REPO)), sha256=sha(csv_target))
    with target.open('x', encoding='utf-8') as stream:
        json.dump(archive, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(study_id=STUDY, verified_run_files=sum(len(s['verified_files']) for s in sources.values()),
                         retained_dependencies=len(dependencies), accounts=len(results), csv_rows=len(csv_rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
