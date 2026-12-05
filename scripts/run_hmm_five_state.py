"""One causal five-state HMM allocation experiment with frozen common risk inputs."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from run_hmm_cvar_stock_mapping import (
    REPO, CORRECTED, JointMarket, _inputs, _evaluate, read, save_json, digest,
    status, verify_files, validate_market_sources, decisions, compare)
from run_hmm_bond_transition import enrich
from run_hmm_mapping_sweep import seal
from audit_transition_turnover import audit as turnover_audit
from cvar_portfolio.multiasset_ppo.data import CACHE
from cvar_portfolio.multiasset_ppo.five_state_hmm import (
    FEATURES, PROBABILITIES, FiveStateHMM, rolling, preference)

CONFIG = REPO/'configs/hmm-five-state.json'


def run(output):
    config = read(CONFIG)
    baseline = REPO/config['baseline_run']
    previous = REPO/config['comparison_run']
    status(output, 'verify_sources')
    verified = {str(p): verify_files(p) for p in (baseline, previous)}
    code = read(previous/'code.json')
    for name, sha in code.items():
        assert digest(REPO/name) == sha, name
    for name in ('configs/hmm-five-state.json', 'scripts/run_hmm_five_state.py',
                 'src/cvar_portfolio/multiasset_ppo/five_state_hmm.py',
                 'tests/unit/test_five_state_hmm.py', 'scripts/audit_transition_turnover.py'):
        code[name] = digest(REPO/name)
    save_json(output/'code.json', code)
    for name in code:
        target = output/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO/name).read_bytes())
    save_json(output/'protocol.json', dict(**config, verified_source_files=verified))
    sources = validate_market_sources()
    assert sources == read(baseline/'market-source-check.json')
    save_json(output/'market-source-check.json', sources)
    features = pd.read_parquet(CACHE/'inputs/states.parquet')[['date', *FEATURES]]
    assert features.date.max() == 20260930
    features.to_csv(output/'features.csv', index=False)
    status(output, 'fit_five_state_monthly', feature_rows=len(features))
    def progress(record):
        status(output, 'fit_five_state_monthly', refit_date=record['refit_date'],
               fit_status=record['status'], training_observations=record['observations'])
    states, fits = rolling(features, progress=progress)
    states.to_csv(output/'five_states.csv', index=False)
    save_json(output/'monthly_fits.json', fits)
    # Independently replay each stored monthly model one observation at a time.
    from cvar_portfolio.multiasset_ppo.data import original_modules
    ref, _ = original_modules()
    indexed = features.set_index('date')
    fitted = states.set_index('date')
    maximum_error = 0.
    for i, item in enumerate(fits):
        model = ref.GaussianRegime(**{k: np.asarray(v) if isinstance(v, list) else v
                                     for k, v in item['model'].items()})
        p = np.asarray(item['filter_initial_posterior'])
        end = fits[i+1]['refit_date'] if i+1 < len(fits) else 99999999
        for date, row in indexed.loc[(indexed.index >= item['refit_date']) & (indexed.index < end)].iterrows():
            p = model.update(p, row.to_numpy(float))
            saved = fitted.loc[date, list(PROBABILITIES)].to_numpy(float)
            maximum_error = max(maximum_error, float(np.max(np.abs(p-saved))))
            assert np.isfinite(p).all() and abs(p.sum()-1) < 1e-12
            assert int(fitted.loc[date, 'fit_cutoff']) < date
    assert maximum_error < 1e-12
    save_json(output/'filter-audit.json', dict(maximum_error=maximum_error, fits=len(fits),
        retained_fits=sum(f['status'] != 'ok' for f in fits), rows=len(states)))
    status(output, 'load_frozen_factor_predictions')
    base, bonds, gold, inputs = _inputs(CORRECTED, REPO.parent/'数据/02_国债资产.zip',
                                      REPO.parent/'数据/03_黄金资产.zip', 'q5', load_etf=False)
    assert inputs == read(baseline/'inputs.json') == read(previous/'inputs.json')
    assert bonds.selection_evidence == {int(k): v for k, v in read(baseline/'bond-selection.json').items()}
    save_json(output/'inputs.json', inputs)
    market = JointMarket(base, bonds, gold, direct_bonds=True, spot_gold=True, risk_reference='treasury_q5')
    evidence = []
    for d in decisions(baseline/'hmm_cvar'):
        day = int(np.searchsorted(market.dates, d['signal_date']))
        assert market.dates[day-1] == d['cutoff'] < d['signal_date']
        row = fitted.loc[d['cutoff']]
        p = row[list(PROBABILITIES)].to_numpy(float)
        red = base.states.iloc[day-1].alert == 'red'
        assert int(row.fit_cutoff) < d['cutoff']
        evidence.append(dict(signal=d['signal_date'], cutoff=d['cutoff'], fit_cutoff=int(row.fit_cutoff),
            probabilities=p.tolist(), red=red, mapped=preference(p, red)))
    save_json(output/'mapping-evidence.json', evidence)
    def environment(*args, **kwargs):
        return FiveStateHMM(*args, five_states=fitted, **kwargs)
    status(output, 'backtest_five_state')
    metrics = _evaluate(market, output/'mapped', environment_type=environment)
    save_json(output/'metrics.json', dict(mapped=metrics))
    status(output, 'independent_account_and_comparison_audit')
    accounts = compare(output, baseline, metrics, evidence)
    new = enrich(output/'mapped', accounts['mapped'])
    prior = read(previous/'comparison.json')['accounts']
    selected = {name: prior[name] for name in ('transition_hmm_original', 'transition_m50_35_20')}
    # Identical execution calendar, risk budgets and selected bonds against transition controls.
    new_steps = decisions(output/'mapped')
    for arm in ('hmm_original', 'm50_35_20'):
        for a, b in zip(decisions(previous/arm/'mapped'), new_steps, strict=True):
            assert (a['signal_date'], a['cutoff'], a['order']['execution_date'], a['bond_basket']) == (
                b['signal_date'], b['cutoff'], b['order']['execution_date'], b['bond_basket'])
            assert abs(a['target']['certificate']['budget']-b['target']['certificate']['budget']) < 1e-12
    selected['five_state'] = new
    turnover = turnover_audit(output/'mapped')
    save_json(output/'execution-turnover.json', turnover)
    probs = np.asarray([e['probabilities'] for e in evidence])
    diagnostics = dict(mean_probabilities=probs.mean(axis=0).tolist(),
        dominant_state_counts=np.bincount(probs.argmax(axis=1), minlength=5).tolist(),
        mean_stock_preference=float(np.mean([e['mapped'] for e in evidence])),
        min_stock_preference=min(e['mapped'] for e in evidence),
        max_stock_preference=max(e['mapped'] for e in evidence))
    save_json(output/'comparison.json', dict(accounts=selected, diagnostics=diagnostics,
        common_budget=True, common_calendar=True, common_bond_transition=True,
        change='five-state preference HMM with probability-weighted 100/80/60/40/20 anchors; original three-state risk reference retained',
        status='audited_research_unverified'))
    # CSV explicitly includes the matched transition controls, not the old-rule comparison.
    flat = []
    for name, account in selected.items():
        for period, row in {'full': account['full'], **account['annual']}.items():
            flat.append(dict(account=name, period=period, **{k:v for k,v in row.items() if np.isscalar(v)},
                             average_stock_weight=row['average_categories'][0]))
    pd.DataFrame(flat).to_csv(output/'comparison.csv', index=False, encoding='utf-8-sig')
    for name, sha in code.items():
        assert digest(REPO/name) == sha, name
    status(output, 'completed_research_unverified', sharpe=new['full']['sharpe'])
    seal(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    try:
        run(output)
    except Exception as exc:
        save_json(output/'failed.json', dict(reason=repr(exc)))
        raise
