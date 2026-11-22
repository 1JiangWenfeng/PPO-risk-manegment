"""只读比较既有Q5账户；按实际持仓拆分损益，不运行策略或修改预算。"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cvar_portfolio.q5_multiasset.evaluation import summarize_returns


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'来源摘要不一致：{path}')
    return actual


def extra_stats(dates, returns):
    stats = summarize_returns(returns)
    monthly, yearly = {}, {}
    for date, value in zip(dates, returns):
        month, year = str(date)[:6], str(date)[:4]
        monthly.setdefault(month, []).append(value)
        yearly.setdefault(year, []).append(value)
    stats.update(calmar=stats['annualized_return'] / abs(stats['max_drawdown']),
                 monthly_win_rate=sum(np.expm1(np.log1p(v).sum()) > 0
                                      for v in monthly.values()) / len(monthly),
                 months=len(monthly),
                 annual_arithmetic_mean=float(np.mean(returns) * 252),
                 yearly_returns={k: float(np.expm1(np.log1p(v).sum()))
                                 for k, v in yearly.items()})
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('分析输出必须是新目录')
    root = Path(__file__).resolve().parents[1]
    old = root / 'artifacts/portable-q5/dab5064add79/check-20261117-213817-019582'
    new = Path('D:/AI风险管理/q5-stock-bond-gold/simple-four-bucket-v1')
    cache = Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
    marker_hash = checked(new / 'report.done.json',
                          '248c261648822efdbd2ca1af2f48a26cd9e0af5d73a5e10b6adb4bdee01d3aff')
    marker = read_json(new / 'report.done.json')
    checked(new / 'metrics.json', marker['files']['metrics.json'])
    new_metrics = read_json(new / 'metrics.json')
    old_manifest = read_json(old / 'result_manifest.json')
    old_metrics = read_json(old / 'results/metrics.json')['results']
    evidence = {'new_report_marker_sha256': marker_hash, 'files': {}}
    for rel in ['results/metrics.json', 'results/hmm_conditional_cvar_daily.csv',
                'results/full_q5_daily.csv', 'independent_audit.json']:
        evidence['files'][str(old / rel)] = checked(old / rel, old_manifest[rel.replace('/', '\\')])
    sources = read_json(new / 'sources.json')
    for rel in ['inputs/schema.json', 'market-cache/prices.npy']:
        evidence['files'][str(cache / rel)] = checked(cache / rel, sources['files'][rel]['sha256'])
    schema = read_json(cache / 'inputs/schema.json')
    prices = np.load(cache / 'market-cache/prices.npy', mmap_mode='r')
    date_index = {int(v): i for i, v in enumerate(schema['dates'])}
    code_index = {v: i for i, v in enumerate(schema['codes'])}
    stock_codes = set(schema['stock_codes'])
    categories = ['stock', 'treasury', 'gold']

    def category(code):
        if code in stock_codes:
            return 0
        if code == '511010.SH':
            return 1
        if code == '518880.SH':
            return 2
        raise ValueError(f'未知持仓类别：{code}')

    dates, returns, contributions, gross_values, fee_values, weights = [], [], [], [], [], []
    daily_rows, previous_units, turnover = [], {}, []
    max_return_error, max_nav_error, max_fee_error = 0., 0., 0.
    log_hash = hashlib.sha256()
    with (new / 'N0.jsonl').open('rb') as stream:
        for line in stream:
            log_hash.update(line)
            row = json.loads(line)
            date, ledger = row['date'], row['ledger']
            index = date_index[date]
            assert not dates or index == date_index[dates[-1]] + 1
            assert math.isclose(ledger['previous_nav'], daily_rows[-1]['nav'] if dates else 1e6,
                                rel_tol=1e-12, abs_tol=1e-7)
            gross, fees = np.zeros(3), np.zeros(3)
            for code, quantity in previous_units.items():
                column = code_index[code]
                if quantity:
                    assert np.isfinite(prices[index-1:index+1, column]).all()
                    gross[category(code)] += quantity * (prices[index, column] - prices[index-1, column])
            for fill in row['fills']:
                fees[category(fill['code'])] += fill['fee']
            net = (gross - fees) / ledger['previous_nav']
            max_return_error = max(max_return_error, abs(net.sum() - ledger['daily_return']))
            actual_nav = math.fsum([ledger['cash'], *(quantity * prices[index, code_index[code]]
                                                   for code, quantity in row['units'].items() if quantity)])
            max_nav_error = max(max_nav_error, abs(actual_nav - ledger['nav']))
            max_fee_error = max(max_fee_error, abs(fees.sum() - ledger['fees']))
            dates.append(date)
            returns.append(ledger['daily_return'])
            contributions.append(net)
            gross_values.append(gross)
            fee_values.append(fees)
            weights.append(row['diagnostics']['category_weights'])
            turnover.append(.5 * math.fsum(abs(v['notional']) for v in row['fills']) / ledger['previous_nav'])
            daily_rows.append(dict(date=date, net_return=ledger['daily_return'], nav=ledger['nav'],
                                   **{f'{key}_net_contribution': float(net[i]) for i, key in enumerate(categories)}))
            previous_units = row['units']
    assert log_hash.hexdigest() == marker['files']['N0.jsonl']
    evidence['files'][str(new / 'N0.jsonl')] = log_hash.hexdigest()
    evidence['files'][str(new / 'C1.jsonl')] = checked(new / 'C1.jsonl', log_hash.hexdigest())
    assert max_return_error < 1e-12 and max_nav_error < 1e-6 and max_fee_error < 1e-8
    r = np.asarray(returns)
    c = np.asarray(contributions)
    g, f = np.sum(gross_values, axis=0), np.sum(fee_values, axis=0)
    profit = daily_rows[-1]['nav'] - 1e6
    assert math.isclose(float((g - f).sum()), profit, rel_tol=1e-12, abs_tol=1e-6)
    variance = np.var(r, ddof=1)
    attribution = {name: dict(gross_pnl=float(g[i]), fees=float(f[i]), net_pnl=float(g[i]-f[i]),
                              net_profit_share=float((g[i]-f[i])/profit),
                              annual_arithmetic_contribution=float(c[:, i].mean()*252),
                              variance_contribution=float(np.cov(c[:, i], r, ddof=1)[0, 1]/variance))
                   for i, name in enumerate(categories)}
    assert abs(sum(v['variance_contribution'] for v in attribution.values()) - 1.) < 1e-10
    stats = extra_stats(dates, r)
    for key in ['sharpe', 'annualized_return', 'annualized_volatility', 'realized_cvar95', 'max_drawdown']:
        assert abs(stats[key] - new_metrics['accounts']['N0'][key]) < 1e-12
    stats.update(average_weights=np.mean(weights, axis=0).tolist(), final_nav=daily_rows[-1]['nav'],
                 fees=float(f.sum()), annualized_half_gross_turnover=float(sum(turnover)*252/len(r)))
    accounts = {'new_N0_equals_C1': stats}
    mapping = dict(total_return='cumulative_return', annualized_return='cagr',
                   annualized_volatility='volatility', sharpe='sharpe', max_drawdown='max_drawdown')
    for arm in ['hmm_conditional_cvar', 'full_q5']:
        frame = pd.read_csv(old / f'results/{arm}_daily.csv')
        old_dates = pd.to_datetime(frame.return_dates.astype(str), format='%Y%m%d').dt.strftime('%Y%m%d').astype(int).tolist()
        assert old_dates == dates
        result = extra_stats(dates, frame.net_return.to_numpy())
        for key, old_key in mapping.items():
            assert abs(result[key] - old_metrics[arm][old_key]) < 1e-10
        # CVaR may be rounded differently by legacy code; retain both values explicitly.
        result.update(published_cvar95=old_metrics[arm]['cvar95'],
                      fees=float(frame.fee_amount.sum()), final_nav=float(frame.nav_amount.iloc[-1]),
                      average_weights=[float(frame.stock_exposure.mean()), float(frame.bond_exposure.mean()),
                                       0., float(frame.cash_ratio.mean())],
                      annualized_half_gross_turnover=float((.5*(frame.buy_amount+frame.sell_amount)/
                          np.r_[1e6, frame.nav_amount.to_numpy()[:-1]]).sum()*252/len(frame)))
        accounts[arm] = result

    gate_hash = hashlib.sha256()
    max_cvar, min_scale, cap_binding, targets_differ, gate_days = -math.inf, 1., 0, 0, 0
    with (new / 'gate.jsonl').open('rb') as stream:
        for line in stream:
            gate_hash.update(line)
            row = json.loads(line)
            gate_days += 1
            controlled = row['targets']['C1']
            max_cvar = max(max_cvar, controlled['base_cvar'])
            min_scale = min(min_scale, controlled['scale'])
            targets_differ += row['targets']['C1']['weights'] != row['targets']['N0']['weights']
            raw = np.std(np.asarray(row['snapshot']['returns'])[-60:], axis=0, ddof=1)
            inv = 1 / np.maximum(raw, 1e-8)
            cap_binding += int(inv[0]/inv.sum() > row['snapshot']['cap'])
    checked(new / 'gate.jsonl', read_json(new / 'check.done.json')['files']['gate.jsonl'])
    assert gate_days == len(dates) == 666 and targets_differ == 0 and min_scale == 1.
    evidence.update(max_daily_return_attribution_error=max_return_error,
                    max_nav_reconstruction_error_rmb=max_nav_error,
                    max_fee_allocation_error_rmb=max_fee_error,
                    total_pnl_reconciliation_error_rmb=float((g-f).sum()-profit))
    output = dict(period=[dates[0], dates[-1]], days=len(dates), accounts=accounts,
                  new_asset_attribution=attribution,
                  risk_gate=dict(days=gate_days, target_different_days=targets_differ,
                                 min_scale=min_scale, max_base_cvar=max_cvar,
                                 budget=marker['identity']['config']['budget'], hmm_cap_binding_days=cap_binding),
                  evidence=evidence,
                  limitations=['同日期不等于等风险、等费用或相同国债工具',
                               '实际损益归因不是去除资产后的策略反事实',
                               '历史非盲、数据未认证、无训练或新回测'])
    serialized = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'comparison.json').write_text(serialized, encoding='utf-8')
    with (args.output / 'new_daily_attribution.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(daily_rows[0]))
        writer.writeheader()
        writer.writerows(daily_rows)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
