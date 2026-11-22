"""原Q5 HMM+CVaR：只改股票每边5bp及国债511010；原包只读。"""
import argparse
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil

REPO = Path(__file__).resolve().parents[1]
BUNDLE = REPO/'artifacts/portable-q5/dab5064add79/bundle/portable-q5-ensemble'
REFERENCE = BUNDLE.parents[1]/'check-20261117-213817-019582'
CACHE = Path('D:/AI风险管理/q5-stock-bond-gold/research-d-v1')
OUTPUT = Path('D:/AI风险管理/q5-original-hmm-cvar/stock5bp-511010-v1')
STOCKS = REPO.parent/'数据/A股数据集.parquet'
CACHE_MANIFEST = 'a12e1d44f6a4f81785efd3e156474a721b174adcb134ffe24225a32c3224de5a'
NEEDED = ['inputs/schema.json', 'inputs/states.parquet', 'market-cache/prepared/returns.npy',
          'market-cache/prepared/eligible.npy', 'market-cache/prices.npy',
          *['alpha/frozen_alpha/'+n+'.npy' for n in
            ('dates', 'rows', 'codes', 'raw_score', 'LightGBM', 'XGBoost', 'MLP')]]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def bind():
    assert sha(CACHE/'manifest.json') == CACHE_MANIFEST, '派生源清单身份改变'
    manifest = read(CACHE/'manifest.json')['files']
    entries = {}
    for name in NEEDED:
        path = CACHE/name
        assert sha(path) == manifest[name], name
        entries[str(path)] = manifest[name]
    inventory = read(BUNDLE/'configs/files.sha256.json')
    for name, expected in inventory.items():
        assert sha(BUNDLE/name) == expected, name
        entries[str(BUNDLE/name)] = expected
    reference = read(REFERENCE/'result_manifest.json')
    for name in ('results/metrics.json', 'results/hmm_conditional_cvar_daily.csv',
                 'results/full_q5_daily.csv', 'results/risk_weekly.csv'):
        path = REFERENCE/name
        expected = reference[name.replace('/', '\\')]
        assert sha(path) == expected, name
        entries[str(path)] = expected
    cfg = read(BUNDLE/'configs/strategy.json')
    assert sha(STOCKS) == cfg['inputs']['stocks_parquet']
    entries[str(STOCKS)] = cfg['inputs']['stocks_parquet']
    entries[str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
    entries[str(REPO/'scripts/replay_portable_q5_parquet.py')] = sha(REPO/'scripts/replay_portable_q5_parquet.py')
    return entries


def modules():
    sys.path.insert(0, str(BUNDLE))
    from q5risk import __main__ as original
    sys.path.insert(0, str(REPO/'scripts'))
    from replay_portable_q5_parquet import execution_quotes_from_parquet
    original.verify()
    return original, execution_quotes_from_parquet


def load_inputs(cfg):
    schema = read(CACHE/'inputs/schema.json')
    dates = np.asarray(schema['dates'], dtype=np.int64)
    codes = np.load(CACHE/'alpha/frozen_alpha/codes.npy', mmap_mode='r')
    assert codes.tolist() == schema['stock_codes']
    original, quotes_loader = modules()
    days, rows = original.weekly_calendar(dates, cfg['test'])
    score_rows = np.load(CACHE/'alpha/frozen_alpha/rows.npy', mmap_mode='r')
    score_dates = np.load(CACHE/'alpha/frozen_alpha/dates.npy', mmap_mode='r')
    assert np.array_equal(dates[score_rows], score_dates)
    positions = np.searchsorted(score_rows, days-1)
    assert np.array_equal(score_rows[positions], days-1)
    predictions = {n:np.load(CACHE/f'alpha/frozen_alpha/{n}.npy', mmap_mode='r')[positions]
                   for n in cfg['weights']}
    scores = sum(w*predictions[n].astype(np.float64) for n, w in cfg['weights'].items())
    retained = np.load(CACHE/'alpha/frozen_alpha/raw_score.npy', mmap_mode='r')[positions]
    np.testing.assert_array_equal(scores, retained)
    eligible = np.load(CACHE/'market-cache/prepared/eligible.npy', mmap_mode='r')
    np.testing.assert_array_equal(np.isfinite(scores), eligible[days-1])
    returns = np.load(CACHE/'market-cache/prepared/returns.npy', mmap_mode='r')
    assert returns.shape == (len(dates), len(codes))
    states = pd.read_parquet(CACHE/'inputs/states.parquet')
    # 原market_states采用已完成首次拟合后的inner merge；不带入预热行。
    states = states.loc[~states.warmup_only].set_index('date')
    assert (states.fit_cutoff.to_numpy() < states.index.to_numpy()).all()
    quotes = quotes_loader(STOCKS, dates[days[0]-1:days[-1]+1], codes)
    prices = np.load(CACHE/'market-cache/prices.npy', mmap_mode='r')
    etf_levels = pd.Series(np.asarray(prices[:, schema['codes'].index('511010.SH')]), index=dates)
    assert np.isfinite(etf_levels.iloc[rows[0]-cfg['cv']['lookback']:]).all()
    return original, dates, days, rows, scores, states, returns, quotes, etf_levels


def replay_case(case, cfg, inputs, levels, original):
    _, dates, days, rows, scores, states, returns, quotes, _ = inputs
    folder = OUTPUT/case
    folder.mkdir()
    certificates = folder/'certificates'
    certificates.mkdir()
    implementation = original.replay_treasury
    written = []

    def observed(*args, **kwargs):
        if kwargs.get('target_policy') is None:
            return implementation(*args, **kwargs)
        target, after = kwargs['target_policy'], kwargs['after_execution']
        saved = {}

        def get_target(p, stocks, bonds):
            answer = target(p, stocks, bonds)
            saved['target'] = np.r_[answer[0], answer[1]]
            return answer

        def get_after(p, stocks, bonds, turnover):
            after(p, stocks, bonds, turnover)
            local = inspect.getclosurevars(after).nonlocals
            ids, scenario, probabilities = local['scenario']
            weights = inspect.getclosurevars(target).nonlocals['weight'][p]
            path = certificates/f'{p:03}.npz'
            np.savez_compressed(path, ids=ids, probabilities=probabilities,
                                target=saved['target'], actual=np.r_[stocks, bonds], q5=weights,
                                row=np.asarray(rows[p]), scenario_sha256=np.asarray(
                                    hashlib.sha256(np.ascontiguousarray(scenario).tobytes()).hexdigest()))
            written.append(path.name)
            if p % 25 == 0 or p == len(rows)-1:
                print(f'{case}: 调仓 {p+1}/{len(rows)}', flush=True)

        kwargs['target_policy'], kwargs['after_execution'] = get_target, get_after
        return implementation(*args, **kwargs)

    original.replay_treasury = observed
    try:
        paths, risk = original.replay(cfg, dates, days, rows, scores, states, returns, levels, quotes)
    finally:
        original.replay_treasury = implementation
    assert len(written) == cfg['test']['rebalances']
    for group, frame in paths.items():
        frame.to_csv(folder/f'{group}_daily.csv', index=False, encoding='utf-8-sig')
    risk.to_csv(folder/'risk_weekly.csv', index=False, encoding='utf-8-sig')
    dump(folder/'producer_metrics.json', {k:original.summarize(v) for k,v in paths.items()})
    return paths, risk


def generate():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    available = psutil.virtual_memory().available
    # 不重算全历史因子；维持原复现入口的4GiB启动门槛。
    assert available >= 4*1024**3, '可用内存未达到原复现4GiB启动线'
    import shutil
    assert shutil.disk_usage(OUTPUT).free >= 4*1024**3, '新结果需至少4GiB磁盘余量'
    sources = bind()
    dump(OUTPUT/'sources.json', sources)
    cfg = read(BUNDLE/'configs/strategy.json')
    changed = copy.deepcopy(cfg)
    changed['costs_bps']['stock'] = 5
    assert changed['costs_bps']['treasury'] == 5
    restored = copy.deepcopy(changed)
    restored['costs_bps']['stock'] = cfg['costs_bps']['stock']
    assert restored == cfg, '配置出现额外变动'
    dump(OUTPUT/'protocol.json', dict(
        original_config=cfg, changed_config=changed,
        changes=['stock fee 10bp to 5bp', 'treasury CBA00621 to 511010.SH'],
        preserved=['original HMM target', 'fixed_stock=True', 'dynamic reference CVaR budget',
                   'original bucket allocator and turnover cap', 'original EMA timeline and missing-history proxy',
                   'original execution and continuous research units; no gold or inverse-vol allocation'],
        alpha_training=False, source_cache_manifest=CACHE_MANIFEST, nonblind=True, data_certified=False,
        starting_available_memory_bytes=available))
    inputs = load_inputs(cfg)
    original = inputs[0]
    levels = pd.read_csv(BUNDLE/'treasury_levels.csv', float_precision='round_trip').set_index('date')['close']
    baseline, baseline_risk = replay_case('control-original', cfg, inputs, levels, original)
    differences = {}
    for group, frame in baseline.items():
        expected = pd.read_csv(REFERENCE/f'results/{group}_daily.csv')
        pd.testing.assert_frame_equal(frame, expected, check_exact=False, rtol=1e-7, atol=1e-8)
        differences[group] = float(np.max(np.abs(frame.net_return - expected.net_return)))
    pd.testing.assert_frame_equal(baseline_risk, pd.read_csv(REFERENCE/'results/risk_weekly.csv'),
                                  check_exact=False, rtol=1e-7, atol=1e-9)
    dump(OUTPUT/'control_equivalence.json', dict(passed=True, all_daily_columns_checked=True,
                                               risk_weekly_checked=True, max_daily_return_difference=differences))
    print('原口径控制组复现通过，再启动两项变更。', flush=True)
    replay_case('changed-stock5-etf511010', changed, inputs, inputs[-1], original)
    assert bind() == sources, '运行期间来源或脚本变化'
    info = psutil.Process().memory_info()
    dump(OUTPUT/'generate.done.json', dict(completed=True, elapsed_seconds=time.monotonic()-started,
        peak_working_set_bytes=getattr(info, 'peak_wset', info.rss),
        files={str(p.relative_to(OUTPUT)):sha(p) for p in OUTPUT.rglob('*') if p.is_file()}))
    print('generate: passed', flush=True)


def tail_cvar(returns, probabilities=None):
    losses = -np.asarray(returns, dtype=float)
    p = np.full(len(losses), 1/len(losses)) if probabilities is None else np.asarray(probabilities)
    order = np.argsort(-losses)
    remaining, total = .05, 0.
    for i in order:
        take = min(float(p[i]), remaining)
        total += take*float(losses[i])
        remaining -= take
        if remaining <= 1e-15:
            break
    assert remaining <= 1e-12
    return total/.05


def audit_frame(frame, stock_fee):
    nav, r = frame.nav_amount.to_numpy(), frame.net_return.to_numpy()
    previous = np.r_[1e6, nav[:-1]]
    nav_error = np.max(np.abs(nav-(frame.cash+frame.stock_value+frame.bond_value+frame.dividend_receivable)))
    pnl_error = np.max(np.abs(nav-previous-(frame.stock_pnl+frame.bond_pnl+frame.dividend_income-frame.fee_amount)))
    fee_error = np.max(np.abs(frame.fee_amount-(frame.stock_buy_amount+frame.stock_sell_amount)*stock_fee-
                             (frame.bond_buy_amount+frame.bond_sell_amount)*.0005))
    assert nav_error < 1e-6 and pnl_error < 1e-6 and fee_error < 1e-7
    assert np.max(np.abs(nav/previous-1-r)) < 1e-12
    assert frame.cash.min() >= -1e-7 and len(frame) == 666
    assert np.isfinite(frame.select_dtypes(include=np.number).to_numpy()).all()
    wealth = np.r_[1., np.cumprod(1+r)]
    drawdown = wealth/np.maximum.accumulate(wealth)-1
    cagr = wealth[-1]**(252/len(r))-1
    monthly = pd.Series(r, index=pd.to_datetime(frame.return_dates.astype(str), format='%Y%m%d')).groupby(lambda x:x.strftime('%Y%m')).apply(lambda x:np.prod(1+x)-1)
    return dict(days=len(r), cumulative_return=float(wealth[-1]-1), cagr=float(cagr),
                sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(252)), volatility=float(r.std(ddof=1)*np.sqrt(252)),
                max_drawdown=float(drawdown.min()), calmar=float(cagr/abs(drawdown.min())),
                cvar95=tail_cvar(r), worst_day=float(r.min()), monthly_win_rate=float((monthly>0).mean()),
                positive_months=int((monthly>0).sum()), months=len(monthly),
                annualized_half_gross_turnover=float((.5*(frame.buy_amount+frame.sell_amount)/previous).sum()*252/len(r)),
                fees_rmb=float(frame.fee_amount.sum()), stock_fees=float(frame.stock_fee.sum()), bond_fees=float(frame.bond_fee.sum()),
                final_nav=float(nav[-1]), actual_stock=float(frame.stock_exposure.mean()),
                actual_bond=float(frame.bond_exposure.mean()), actual_cash=float(frame.cash_ratio.mean()),
                yearly_returns={str(k):float(np.prod(1+part.net_return)-1) for k,part in frame.groupby(frame.return_dates//10000)},
                nav_identity_error=float(nav_error), pnl_identity_error=float(pnl_error), fee_identity_error=float(fee_error))


def audit():
    assert not (OUTPUT/'audit.done.json').exists() and not (OUTPUT/'failure.json').exists()
    marker = read(OUTPUT/'generate.done.json')
    for name, expected in marker['files'].items():
        assert sha(OUTPUT/name) == expected, name
    assert read(OUTPUT/'sources.json') == bind()
    schema = read(CACHE/'inputs/schema.json')
    dates = np.asarray(schema['dates'])
    returns = np.load(CACHE/'market-cache/prepared/returns.npy', mmap_mode='r')
    all_prices = np.load(CACHE/'market-cache/prices.npy', mmap_mode='r')
    groups, risk_results = {}, {}
    expected_dates = pd.read_csv(REFERENCE/'results/hmm_conditional_cvar_daily.csv').return_dates.to_numpy()
    for case, cost in [('control-original', .001), ('changed-stock5-etf511010', .0005)]:
        folder = OUTPUT/case
        frame = pd.read_csv(folder/'hmm_conditional_cvar_daily.csv')
        assert np.array_equal(frame.return_dates, expected_dates)
        groups[case] = audit_frame(frame, cost)
        full = pd.read_csv(folder/'full_q5_daily.csv')
        audit_frame(full, cost)
        risk = pd.read_csv(folder/'risk_weekly.csv')
        if case == 'control-original':
            levels = pd.read_csv(BUNDLE/'treasury_levels.csv', float_precision='round_trip').set_index('date').close.reindex(dates).to_numpy()
        else:
            levels = np.asarray(all_prices[:, schema['codes'].index('511010.SH')])
        br = levels[1:]/levels[:-1]-1
        max_risk_error, target_breaches, executed_breaches = 0., 0, 0
        for p, row in risk.iterrows():
            with np.load(folder/f'certificates/{p:03}.npz', allow_pickle=False) as cert:
                ids, at = cert['ids'], int(cert['row'])
                raw = np.asarray(returns[at-252:at, ids])
                valid = np.isfinite(raw)
                peers = valid & (cert['q5'][ids]>0)
                count = peers.sum(axis=1)
                average = np.divide(np.where(peers, raw, 0.).sum(axis=1), count,
                                    out=np.zeros(252), where=count>0)
                scenario = np.column_stack((np.where(valid, raw, average[:, None]), br[at-252:at]))
                assert hashlib.sha256(np.ascontiguousarray(scenario).tobytes()).hexdigest() == str(cert['scenario_sha256'])
                probabilities = cert['probabilities']
                assert probabilities.min() >= .5/252-1e-12 and probabilities.max() <= 4/252+1e-12
                assert abs(probabilities.sum()-1) < 1e-12
                ref = np.r_[cert['q5'][ids]*row.planned_stock, 1-row.planned_stock]
                budget = tail_cvar(scenario@ref, probabilities)
                target = tail_cvar(scenario@cert['target'][np.r_[ids, len(cert['q5'])]], probabilities)
                actual = tail_cvar(scenario@cert['actual'][np.r_[ids, len(cert['q5'])]], probabilities)
                error = max(abs(budget-row.budget), abs(actual-row.executed_cvar))
                max_risk_error = max(max_risk_error, error)
                assert abs(cert['target'][:-1].sum()-row.planned_stock) < 2e-6
                assert cert['target'].min() >= -2e-6 and abs(cert['target'].sum()-1) < 2e-6
                if p:
                    assert abs(target-row.target_cvar) < 1e-10
                    assert row.target_turnover <= .50+2e-6
                target_breaches += int(target > budget+2e-6)
                executed_breaches += int(actual > budget+2e-6)
                assert abs(cert['actual'][:-1].sum()-frame.loc[frame.return_dates.eq(row.execution_date), 'stock_exposure'].iloc[0]) < 1e-10
        assert len(risk) == 142 and max_risk_error < 1e-10
        risk_results[case] = dict(rebalances=len(risk), target_exceedances=target_breaches,
                                  executed_exceedances=executed_breaches,
                                  max_executed_excess=float(risk.executed_excess.max()),
                                  independent_risk_max_error=max_risk_error,
                                  fallbacks=risk.fallback.value_counts().to_dict(),
                                  solver_statuses=risk.solver_status.fillna('initial_reference').value_counts().to_dict())
    original = read(REFERENCE/'results/metrics.json')['results']['hmm_conditional_cvar']
    for name in ('cumulative_return', 'cagr', 'sharpe', 'volatility', 'max_drawdown', 'cvar95'):
        assert abs(groups['control-original'][name]-original[name]) < 1e-9, name
    # HMM目标保持一致；新债券收益只改变动态预算与优化内部分配。
    r0 = pd.read_csv(OUTPUT/'control-original/risk_weekly.csv')
    r1 = pd.read_csv(OUTPUT/'changed-stock5-etf511010/risk_weekly.csv')
    np.testing.assert_array_equal(r0.planned_stock, r1.planned_stock)
    result = dict(passed=True, groups=groups, risk_audit=risk_results,
                  hmm_target_identical=True, changes_only_stock_fee_and_bond=True,
                  nonblind=True, data_certified=False, alpha_retrained=False)
    dump(OUTPUT/'comparison.json', result)
    dump(OUTPUT/'audit.done.json', dict(passed=True, comparison_sha256=sha(OUTPUT/'comparison.json'),
        source_unchanged=read(OUTPUT/'sources.json') == bind(),
        generation_marker_sha256=sha(OUTPUT/'generate.done.json')))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('generate', 'audit'))
    phase = parser.parse_args().phase
    try:
        generate() if phase == 'generate' else audit()
    except BaseException:
        if OUTPUT.is_dir() and not (OUTPUT/'failure.json').exists():
            dump(OUTPUT/'failure.json', dict(phase=phase, traceback=traceback.format_exc()))
        raise
