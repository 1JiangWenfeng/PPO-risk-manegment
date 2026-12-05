"""Compare three- and five-state CVaR on the frozen 10bp portfolios."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from cvar_portfolio.multiasset_ppo import joint_market, joint_run
from cvar_portfolio.multiasset_ppo.allocation import weighted_cvar
from cvar_portfolio.multiasset_ppo.bond_model_adapter import forward_bonds
from cvar_portfolio.multiasset_ppo.five_state_hmm import PROBABILITIES, preference
from report_joint_bond_selection import digest, read, verify_files

RUN = ROOT/'artifacts/joint-ppo/ten-bp-v4'
HMM = ROOT/'artifacts/joint-ppo/hmm-five-state-v1'
BONDS = ROOT/'artifacts/joint-ppo/bond28-transition-v1/bond-input'
DEFAULT_OUTPUT = ROOT/'artifacts/report-v14-five-state-budget-audit'
MODES = ('original', 'weight_only', 'reference_only', 'both')
TOL = 2e-6  # Original exceedance tolerance, expressed as a decimal loss.


def read_records(path):
    with path.open(encoding='utf-8') as stream:
        return list(map(json.loads, stream))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def state_weights(market, day, five, five_fit_cutoff):
    cutoff = day-1
    history = slice(cutoff-252, cutoff+1)
    assert np.all(five_fit_cutoff[history] < market.dates[history])
    assert np.isfinite(five[history]).all()
    p5 = market.base.regime.scenario_weights(five, cutoff, 252, .5, 4.)
    p3 = market.context(day)[1]
    state = market.base.states.iloc[cutoff]
    h3 = float(state.hybrid_stock)
    h5 = preference(five[cutoff], red=state.alert == 'red')
    # Preserve the existing red alert and all scenario returns. The two
    # substitutions separate state conditioning from the choice of stock anchors.
    schemes = {'original': (p3, h3), 'weight_only': (p5, h3),
               'reference_only': (p3, h5), 'both': (p5, h5)}
    category_returns = market.context(day)[0]
    budgets = {k: weighted_cvar(-(h*category_returns[:,0]+(1-h)*category_returns[:,1]), p)
               for k, (p, h) in schemes.items()}
    np.testing.assert_allclose(budgets['original'], market.context(day)[-1], atol=1e-10, rtol=0)
    return dict(cutoff=int(market.dates[cutoff]), h3=h3, h5=h5,
                red=bool(state.alert == 'red'), budgets=budgets, p3=p3, p5=p5,
                scenario_tv=float(np.abs(p5-p3).sum()/2))


def holdings_loss(market, day, codes, weights):
    weights = np.asarray(weights, dtype=float)
    stocks = [(market.base.stock_positions[c], w) for c, w in zip(codes, weights)
              if c in market.base.stock_positions and w != 0]
    bonds = [(c, w) for c, w in zip(codes, weights) if c in market.bond_columns and w != 0]
    gold = sum(w for c,w in zip(codes,weights) if c == market.gold_code)
    assert all(c in market.base.stock_positions or c in market.bond_columns or c == market.gold_code for c in codes)
    rows, _, _ = market.scenario_rows(day, [i for i,_ in stocks], [c for c,_ in bonds])
    return -(rows @ np.array([*[w for _,w in stocks], *[w for _,w in bonds], gold]))


def deficit_row(model, kind, signal, date, state, loss):
    row = dict(model=model, kind=kind, risk_date=signal, ledger_date=date, cutoff=state['cutoff'])
    for mode, budget in state['budgets'].items():
        p = state['p5'] if mode in ('weight_only','both') else state['p3']
        risk = weighted_cvar(loss,p)
        row.update({f'{mode}_budget':budget, f'{mode}_risk':risk, f'{mode}_slack':budget-risk})
    return row


def statistics(budgets, deficits):
    output = {}
    for mode in MODES:
        delta = budgets[f'{mode}_budget'] - budgets.original_budget
        output[mode] = dict(mean_budget=float(budgets[f'{mode}_budget'].mean()),
            lower=int((delta < -TOL).sum()), higher=int((delta > TOL).sum()),
            near_equal=int((delta.abs()<=TOL).sum()), mean_change_bp=float(delta.mean()*1e4),
            median_change_bp=float(delta.median()*1e4), min_change_bp=float(delta.min()*1e4),
            max_change_bp=float(delta.max()*1e4), mean_abs_change_bp=float(delta.abs().mean()*1e4),
            exceedance={})
        for (model,kind), group in deficits.groupby(['model','kind'],sort=False):
            slack = group[f'{mode}_slack']
            output[mode]['exceedance'][f'{model}_{kind}'] = dict(count=int((slack < -TOL).sum()),
                maximum_excess_bp=float(max(0.,-slack.min())*1e4), observations=len(group))
    return output


def main(output):
    if output.exists():
        raise FileExistsError(output)
    binding = read(ROOT/'configs/report-current-evidence.json')
    assert binding['model_run'] == RUN.relative_to(ROOT).as_posix()
    for relative, checksum in read(RUN/'code.json').items():
        assert digest(ROOT/relative) == checksum, relative
    checked = {p.name:verify_files(p) for p in (RUN,HMM)}
    joint_market._forward_bonds = forward_bonds
    joint_run.BOND = BONDS
    base, bonds, gold, inputs = joint_run._inputs(joint_run.CORRECTED,
        ROOT.parent/'数据/02_国债资产.zip',ROOT.parent/'数据/03_黄金资产.zip','q5',load_etf=False)
    assert inputs == read(RUN/'inputs.json')
    market = joint_market.JointMarket(base,bonds,gold,direct_bonds=True,spot_gold=True,risk_reference='treasury_q5')
    five = pd.read_csv(HMM/'five_states.csv',float_precision='round_trip').set_index('date').reindex(market.dates)
    fit_cutoff = five.fit_cutoff.to_numpy()
    probs = five[list(PROBABILITIES)].to_numpy()
    date_to_day = {int(date):i for i,date in enumerate(market.dates)}
    accounts = {k:Path(binding['account_paths'][k]) for k in ('hmm_cvar','ppo_cvar')}
    decisions = {k:read_records(p/'decisions.jsonl') for k,p in accounts.items()}
    weekly = [r['signal_date'] for r in decisions['hmm_cvar']]
    assert weekly == [r['signal_date'] for r in decisions['ppo_cvar']] and len(weekly)==142
    cache = {}

    def risk_state(date):
        if date not in cache:
            cache[date] = state_weights(market,date_to_day[date],probs,fit_cutoff)
        return cache[date]

    budget_rows = []
    for d in weekly:
        item = risk_state(d)
        budget_rows.append(dict(signal_date=d,cutoff=item['cutoff'],h3=item['h3'],h5=item['h5'],
            red=item['red'],scenario_tv=item['scenario_tv'], **{f'{k}_budget':v for k,v in item['budgets'].items()}))
    print('142 weekly budgets recomputed. Checking saved portfolios.', flush=True)

    deficit_rows = []
    for model, account in accounts.items():
        by_execution = {a['order']['execution_date']:a for a in decisions[model]}
        for d in decisions[model]:
            signal = d['signal_date']
            ctx = risk_state(signal)
            assert ctx['cutoff']==d['cutoff']
            cert = d['target']['certificate']
            loss = holdings_loss(market,date_to_day[signal],d['target_codes'],d['target']['weights'][:-1])
            row = deficit_row(model,'target',signal,d['order']['execution_date'],ctx,loss)
            np.testing.assert_allclose(row['original_budget'],cert['budget'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(row['original_risk'],cert['target_cvar'],atol=1e-10,rtol=0)
            deficit_rows.append(row)
        ledger = 0
        with (account/'ledger.jsonl').open(encoding='utf-8') as stream:
            for info in map(json.loads,stream):
                d = info['date']
                codes = list(info['units'])
                weights = [info['units'][c]*info['markets'][c]/info['nav'] for c in codes]
                loss = holdings_loss(market,date_to_day[d],codes,weights)
                row = deficit_row(model,'daily',d,d,risk_state(d),loss)
                np.testing.assert_allclose(row['original_budget'],info['budget'],atol=1e-10,rtol=0)
                np.testing.assert_allclose(row['original_risk'],info['current_cvar'],atol=1e-10,rtol=0)
                deficit_rows.append(row)
                if d in by_execution:
                    step = by_execution[d]
                    signal = step['signal_date']
                    loss = holdings_loss(market,date_to_day[signal],codes,weights)
                    row = deficit_row(model,'post_trade',signal,d,risk_state(signal),loss)
                    np.testing.assert_allclose(max(0.,-row['original_slack']),step['execution_excess'],atol=1e-10,rtol=0)
                    deficit_rows.append(row)
                ledger += 1
        assert ledger == 666
        print(f'{model}: 142 targets, 142 fills, 666 daily risk readings matched.', flush=True)
    budgets, deficits = pd.DataFrame(budget_rows),pd.DataFrame(deficit_rows)
    summary = statistics(budgets,deficits)
    for model, path in accounts.items():
        saved = read(path/'complete.json')
        for kind, expected in [('target',saved['target_breaches']),('post_trade',saved['execution_breaches']),
                               ('daily',saved['full']['risk_breach_days'])]:
            assert summary['original']['exceedance'][f'{model}_{kind}']['count'] == expected
    combined = budgets.both_budget-budgets.original_budget
    example = budgets.loc[[combined.idxmin(),combined.idxmax()]].to_dict('records')
    results = dict(verified_run_files=checked, inputs=inputs, weekly_decisions=len(budgets),
        mean_reference_equity={'three':float(budgets.h3.mean()),'five':float(budgets.h5.mean())},
        fraction_reference_lower=float((budgets.h5<budgets.h3-1e-12).mean()),
        mean_scenario_probability_total_variation=float(budgets.scenario_tv.mean()),
        examples=example, comparison=summary, red_and_single_stock_cap='original three-state rules retained',
        same_frozen_holdings=True, new_optimization=False, new_training=False, new_backtest=False)
    output.mkdir(parents=True,exist_ok=False)
    budgets.to_csv(output/'weekly-budgets.csv',index=False,encoding='utf-8-sig',float_format='%.16g')
    deficits.to_csv(output/'frozen-holdings-risk.csv',index=False,encoding='utf-8-sig',float_format='%.16g')
    save(output/'summary.json',results)
    print(json.dumps({k:{'mean_change_bp':v['mean_change_bp'],'lower':v['lower'],
        'exceedances':{key:x['count'] for key,x in v['exceedance'].items()}} for k,v in summary.items()}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    main(parser.parse_args().output)
