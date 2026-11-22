"""T07 daily events, causal decisions and persistent paired research accounts."""
import json
import hashlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.q5_multiasset.monitor import observe_event, decision_reason
from cvar_portfolio.q5_multiasset.accounts import run_account
from cvar_portfolio.q5_multiasset.contracts import MarketPanel, SignalPanel, ResearchError
from cvar_portfolio.q5_multiasset import accounts
from cvar_portfolio.q5_multiasset.certificate_storage import CertificateReader


def test_only_r2_responds_between_weekly_dates():
    event = {'active': True, 'triggered_today': True}
    assert decision_reason('R2', False, event) == 'risk'
    assert decision_reason('R1', False, event) is None
    assert decision_reason('R0', False, event) is None
    assert decision_reason('R2', True, event) == 'weekly_and_risk'


def test_event_continues_until_both_timings_clear():
    e = observe_event(None, 20240102, None, .01, 2e-6)
    old = e.copy()
    e = observe_event(e, 20240103, .02, -.001, 2e-6)
    assert e['event_id'] == old['event_id']
    assert e['duration_days'] == 2 and not e['triggered_today']
    assert e['active'] and e['maximum_excess'] == .02
    e = observe_event(e, 20240104, None, -.001, 2e-6)
    assert not e['active'] and e['resolved_date'] == 20240104
    fresh = observe_event(e, 20240105, None, .03, 2e-6)
    assert fresh['event_id'] != e['event_id'] and fresh['triggered_today']
    assert old['duration_days'] == 1


@pytest.fixture
def inputs():
    cfg = json.loads(Path('configs/q5-stock-bond-gold.json').read_text(encoding='utf-8'))
    ds = pd.bdate_range('2022-12-01', '2024-01-12').strftime('%Y%m%d').astype(int).to_numpy()
    codes = ('000001.SZ', '000002.SZ', '511010.SH', '518880.SH', 'CBA00621')
    classes = ('stock', 'stock', 'treasury', 'gold', 'treasury')
    rng = np.random.default_rng(72)
    prices = 100 * np.cumprod(1 + rng.normal(0, [.015, .013, .003, .008, .002], (len(ds), 5)), axis=0)
    flags = np.ones(prices.shape, bool)
    panel = MarketPanel(ds, codes, classes, prices, flags, flags, {})
    q = np.tile([.5, .5], (len(ds), 1))
    signals = SignalPanel(ds, codes[:2], q, q, np.ones(q.shape, bool), q, q)
    states = pd.DataFrame({'date': ds, 'p_low': .3, 'p_normal': .4, 'p_stress': .3,
                           'hybrid_stock': .75, 'single_cap': .4, 'fit_cutoff': 20221201})
    ref = SimpleNamespace(regime=SimpleNamespace(scenario_weights=lambda *args: np.full(252, 1/252)))
    return panel, signals, states, cfg, ref


def run(inputs, tmp_path, arm='R0', **changes):
    panel, signals, states, cfg, ref = inputs
    return run_account(arm, changes.get('panel', panel), changes.get('signals', signals),
                       changes.get('states', states), changes.get('budget', .02), cfg,
                       tmp_path / arm, reference=ref)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


@pytest.mark.parametrize('arm', ['T', 'G', 'S', 'B0', 'B1', 'R0', 'R1', 'R2'])
def test_all_arms_persist_cash_first_day_and_no_final_liquidation(inputs, tmp_path, arm):
    status = run(inputs, tmp_path, arm)
    assert status['status'] == 'completed'
    out = tmp_path / arm
    ledger = pd.read_csv(out / 'ledger.csv')
    targets = records(out / 'targets.jsonl')
    assert ledger.iloc[0]['date'] == 20240102 and ledger.iloc[0]['daily_return'] == 0
    assert ledger.iloc[0]['cash'] == 1000000
    assert targets[0]['signal_date'] == 20240102 and targets[0]['execution_date'] == 20240103
    assert targets[0]['is_initial_signal'] and not targets[0]['is_weekly_signal']
    assert targets[-1]['execution_date'] is None
    assert targets[-1]['outcome'] == 'no_next_execution'
    positions = pd.read_parquet(out / 'positions.parquet')
    assert positions[positions.date == 20240112]['units'].sum() > 0
    assert (out / 'events.csv').exists() and (out / 'solver.jsonl').exists()
    assert len(pd.read_csv(out / 'monitor.csv')) == len(ledger)
    for target in targets:
        assert (out / target['risk_ref']).is_file()
        assert set(target['raw_asset_weights']) == set(target['execution_asset_weights'])
        assert 'signal_state' in target and 'frozen_order' in target
        if target['frozen_order'] is not None:
            payload = json.dumps(target['frozen_order'], ensure_ascii=False, sort_keys=True,
                                 separators=(',', ':'), allow_nan=False).encode('utf-8')
            assert hashlib.sha256(payload).hexdigest() == target['order_id']
    if arm in ('B0', 'B1'):
        assert targets[0]['active_categories'] == [True, True, False]
        assert targets[0]['base'][2] == 0
        assert '518880.SH' not in targets[0]['raw_asset_weights']
    if arm == 'B0':
        assert 'CBA00621' in targets[0]['raw_asset_weights']
        assert '511010.SH' not in targets[0]['raw_asset_weights']


def test_price_future_perturbation_and_account_rejection_isolation(inputs, tmp_path):
    run(inputs, tmp_path / 'base')
    panel = inputs[0]
    p = panel.prices.copy()
    p[panel.dates >= 20240109] *= 1.2
    run(inputs, tmp_path / 'future', panel=replace(panel, prices=p))
    a = records(tmp_path / 'base/R0/targets.jsonl')
    b = records(tmp_path / 'future/R0/targets.jsonl')
    assert [r for r in a if r['signal_date'] < 20240109] == [r for r in b if r['signal_date'] < 20240109]
    flags = panel.can_buy.copy()
    flags[panel.dates == 20240103] = False
    run(inputs, tmp_path / 'reject', panel=replace(panel, can_buy=flags))
    c = records(tmp_path / 'reject/R0/targets.jsonl')
    assert c[0] == a[0]
    assert pd.read_csv(tmp_path / 'reject/R0/fills.csv').query('date == 20240103').empty
    run(inputs, tmp_path / 'independent')
    assert records(tmp_path / 'independent/R0/targets.jsonl') == a


def test_monitor_failure_preserves_posttrade_account_without_fake_risk(inputs, tmp_path):
    states = inputs[2].copy()
    states.loc[states.date == 20240103, 'p_low'] = np.nan
    result = run(inputs, tmp_path, states=states)
    assert result['status'] == 'failed' and result['last_ledger_date'] == 20240103
    ledger = pd.read_csv(tmp_path / 'R0/ledger.csv')
    assert ledger.iloc[-1]['date'] == 20240103
    assert ledger.iloc[-1]['nav'] > 0
    assert pd.read_parquet(tmp_path / 'R0/positions.parquet')['units'].sum() > 0
    assert pd.read_csv(tmp_path / 'R0/monitor.csv')['date'].tolist() == [20240102]
    with pytest.raises(FileExistsError):
        run(inputs, tmp_path)


def test_offweek_price_shock_triggers_only_r2_next_observed_close(inputs, tmp_path):
    panel, signals, states, cfg, ref = inputs
    prices = panel.prices.copy()
    prices[panel.dates >= 20240104] *= .1
    # Isolate the Thu trigger and Fri execution from subsequent solver problems.
    keep = panel.dates <= 20240105
    shocked = replace(panel, dates=panel.dates[keep], prices=prices[keep],
                      can_buy=panel.can_buy[keep], can_sell=panel.can_sell[keep])
    changed_q = signals.q5.copy()
    changed_q[signals.dates == 20240104] = [.8, .2]
    changed = replace(signals, q5=changed_q)
    states = states.copy()
    states.loc[states.date == 20240104, 'hybrid_stock'] = .2
    for arm in ('R0', 'R1', 'R2'):
        assert run(inputs, tmp_path, arm, panel=shocked, signals=changed, states=states)['status'] == 'completed'
        out = tmp_path / arm
        targets = records(out / 'targets.jsonl')
        offweek = [t for t in targets if t['signal_date'] == 20240104]
        if arm != 'R2':
            assert offweek == []
        else:
            assert len(offweek) == 1 and offweek[0]['reason'] == 'risk'
            assert offweek[0]['execution_date'] == 20240105
            assert offweek[0]['q'] == targets[0]['q']
            assert offweek[0]['base'] == targets[0]['base']
            assert offweek[0]['equity_cap'] == .2
            assert len({t['signal_date'] for t in targets}) == len(targets)
        mon = pd.read_csv(out / 'monitor.csv').set_index('date')
        assert pd.isna(mon.loc[20240104, 'order_cvar'])
        assert mon.loc[20240104, 'current_excess'] > 2e-6


def test_failed_projection_keeps_observed_event_and_problem_evidence(inputs, tmp_path, monkeypatch):
    def fail(problem):
        error = ResearchError('NUMERICAL_FAILURE', 'synthetic solver failure')
        error.diagnostics = {'status': 'NUMERICAL_FAILURE', 'solves': [{'phase': 'full', 'attempts': []}]}
        raise error
    monkeypatch.setattr(accounts, 'project', fail)
    status = run(inputs, tmp_path)
    assert status['status'] == 'failed'
    out = tmp_path / 'R0'
    assert json.loads((out / 'problems/20240102.json').read_text())['problem'] is not None
    row=records(out / 'solver.jsonl')[0]
    assert 'diagnostics' not in row
    assert CertificateReader(out).read(row['certificate_ref'],row)['status'] == 'NUMERICAL_FAILURE'
    assert len(pd.read_csv(out / 'monitor.csv')) == 1
    assert (out / 'monitor-risk/20240102.npz').exists()


def test_held_missing_history_fails_and_no_zero_risk_is_recorded(inputs, tmp_path, monkeypatch):
    original = accounts.window_at
    def fail_held(panel, row, codes, p):
        if panel.dates[row] == 20240104:
            raise ResearchError('RISK_HISTORY', 'missing held history')
        return original(panel, row, codes, p)
    monkeypatch.setattr(accounts, 'window_at', fail_held)
    status = run(inputs, tmp_path)
    assert status['status'] == 'failed' and status['error_code'] == 'RISK_HISTORY'
    assert status['last_ledger_date'] == 20240104 and status['last_monitor_date'] == 20240103
    assert 20240104 not in pd.read_csv(tmp_path / 'R0/monitor.csv')['date'].tolist()


def test_no_trade_needed_has_full_risk_evidence(inputs, tmp_path, monkeypatch):
    original = accounts.make_order
    def unchanged(*args, **kwargs):
        return replace(original(*args, **kwargs), delta={})
    monkeypatch.setattr(accounts, 'make_order', unchanged)
    assert run(inputs, tmp_path)['status'] == 'completed'
    targets = records(tmp_path / 'R0/targets.jsonl')
    assert targets[0]['outcome'] == 'no_trade_needed'
    assert pd.read_csv(tmp_path / 'R0/orders.csv').empty
    assert pd.read_csv(tmp_path / 'R0/fills.csv').empty
    assert (tmp_path / 'R0/posttrade-risk/20240103.npz').exists()


def test_extreme_synthetic_crash_fails_closed_with_all_evidence(inputs, tmp_path):
    panel = inputs[0]
    prices = panel.prices.copy()
    prices[panel.dates >= 20240104] *= .1
    status = run(inputs, tmp_path, 'R2', panel=replace(panel, prices=prices))
    assert status['status'] == 'failed' and status['error_code'] == 'NUMERICAL_FAILURE'
    day = status['failed_date']
    out = tmp_path / 'R2'
    assert status['last_ledger_date'] == day and status['last_monitor_date'] == day
    assert pd.read_csv(out / 'ledger.csv').iloc[-1]['date'] == day
    assert pd.read_csv(out / 'monitor.csv').iloc[-1]['outcome'] == 'decision_failed'
    assert pd.read_csv(out / 'events.csv').iloc[-1]['date'] == day
    row=next(r for r in records(out/'solver.jsonl') if r['date']==day)
    cert = CertificateReader(out).read(row['certificate_ref'],row)
    assert cert['status'] == 'NUMERICAL_FAILURE'
    assert cert['solves'][-1]['phase'] == 'min_cash'
    assert len(cert['solves'][-1]['attempts']) == 2
    assert (out / f'problems/{day}.json').exists()
    assert (out / f'risk/{day}.npz').exists()


def test_frozen_breach_current_clear_keeps_episode_and_no_trade_record(inputs, tmp_path, monkeypatch):
    original_order = accounts.make_order
    def controlled_risk(window, weights, alpha):
        if int(window.end_dates[-1]) == 20240102 and weights:
            return .03
        return 0.
    def no_correction_needed(*args, **kwargs):
        order = original_order(*args, **kwargs)
        return replace(order, delta={}) if order.signal_date == 20240103 else order
    monkeypatch.setattr(accounts, '_risk', controlled_risk)
    monkeypatch.setattr(accounts, 'make_order', no_correction_needed)
    assert run(inputs, tmp_path, 'R2')['status'] == 'completed'
    out = tmp_path / 'R2'
    rows = pd.read_csv(out / 'monitor.csv').set_index('date')
    assert rows.loc[20240103, 'order_excess'] > 0 and rows.loc[20240103, 'current_excess'] < 0
    assert rows.loc[20240103, 'active'] and rows.loc[20240103, 'outcome'] == 'no_trade_needed'
    events = pd.read_csv(out / 'events.csv')
    assert events.iloc[0]['event_id'] == events.iloc[1]['event_id']
    assert events.iloc[1]['resolved_date'] == 20240104


def test_single_stock_excess_does_not_add_offweek_trigger(inputs, tmp_path):
    states = inputs[2].copy()
    states.loc[states.date == 20240104, 'single_cap'] = .001
    assert run(inputs, tmp_path, 'R2', states=states, budget=.5)['status'] == 'completed'
    out = tmp_path / 'R2'
    row = pd.read_csv(out / 'monitor.csv').set_index('date').loc[20240104]
    assert row['single_cap_excess'] > 0 and row['current_excess'] < 0
    assert all(t['signal_date'] != 20240104 for t in records(out / 'targets.jsonl'))


def test_unused_archived_code_does_not_accumulate_in_current_monitor(inputs, tmp_path):
    panel, signals, states, cfg, ref = inputs
    flags = panel.can_buy.copy()
    flags[:, 1] = False  # Never acquire this stock in S.
    q = signals.q5.copy()
    q[signals.dates >= 20240105] = [1., 0.]
    assert run(inputs, tmp_path, 'S', panel=replace(panel, can_buy=flags),
               signals=replace(signals, q5=q))['status'] == 'completed'
    out = tmp_path / 'S'
    with np.load(out / 'monitor-risk/20240109.npz', allow_pickle=False) as risk:
        assert '000002.SZ' not in risk['codes']
    with np.load(out / 'risk/20240105.npz', allow_pickle=False) as risk:
        assert '000002.SZ' in risk['codes']  # Original archive remains intact.
