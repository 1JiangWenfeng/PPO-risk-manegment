"""Eight independent accounts with streaming daily records and audit evidence.

``output`` is the exclusive accounts/<arm> directory, not the run root. T10
passes its verified reference; omitted reference is loaded read-only from the
frozen manifest's bundle. Relative references in this module are account-local.
Failure returns status=failed and retains the last actual ledger, never a forced
liquidation. Completion here is execution completion, not T08 independent audit.
"""
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cvar_portfolio.etf.artifacts import atomic_json, fingerprint
from .allocation import make_problem, project
from .contracts import AccountState, AllocationResult, MarketPanel, SignalPanel, MembershipPanel, ResearchError, validate_config
from .execution import execute_order, make_order, mark_weights
from .market import window_at
from .monitor import observe_event, decision_reason
from .regime import conditional_probabilities
from .risk import inverse_vol, weighted_cvar
from .sources import load_reference
from .window_storage import WindowStoreWriter, problem_evidence
from .certificate_storage import write_certificate


_ACTIVE = {'T': (False, True, False), 'G': (False, False, True),
           'S': (True, False, False), 'B0': (True, True, False),
           'B1': (True, True, False), 'R0': (True, True, True),
           'R1': (True, True, True), 'R2': (True, True, True)}
_CONTEXT = ['schema_version', 'date', 'signal_date', 'execution_date', 'order_id', 'origin', 'risk_ref']
_ORDER = _CONTEXT + ['code', 'requested_delta', 'filled_delta', 'unfilled_delta', 'side',
    'price', 'notional', 'gross_cash_flow', 'fee', 'buy_scale', 'reason', 'reasons',
    'units_before', 'units_after', 'can_buy', 'can_sell']
_LEDGER = _CONTEXT + ['previous_nav', 'pretrade_nav', 'nav', 'cash', 'fees', 'daily_return', 'buy_scale']
_EVENT = ['schema_version', 'date', 'event_id', 'first_trigger_date', 'active', 'triggered_today',
    'duration_days', 'order_excess', 'current_excess', 'maximum_excess', 'corrective_order_ids', 'resolved_date']
_MONITOR = ['schema_version', 'date', 'order_cvar', 'order_excess', 'order_risk_ref',
    'current_cvar', 'current_excess', 'current_risk_ref', 'single_cap_excess',
    'equity_cap_excess', 'event_id', 'active', 'decision_reason', 'outcome']
_POSITION_SCHEMA = pa.schema([('schema_version', pa.int64()), ('date', pa.int64()),
    ('code', pa.string()), ('class', pa.string()), ('units', pa.float64()),
    ('price', pa.float64()), ('value', pa.float64()), ('weight', pa.float64())])


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


class _Evidence:
    """Flush each day; only one date's positions are materialized at once."""
    def __init__(self, root):
        self.root, self.handles, self.tables = root, [], {}
        for name, fields in [('orders', _ORDER), ('fills', _ORDER), ('ledger', _LEDGER),
                             ('events', _EVENT), ('monitor', _MONITOR)]:
            handle = (root / f'{name}.csv').open('x', newline='', encoding='utf-8')
            self.handles.append(handle)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            self.tables[name] = writer
        self.lines = {}
        for name in ('targets', 'solver'):
            handle = (root / f'{name}.jsonl').open('x', encoding='utf-8')
            self.handles.append(handle)
            self.lines[name] = handle
        self.positions = pq.ParquetWriter(root / 'positions.parquet', _POSITION_SCHEMA)

    def row(self, table, value):
        self.tables[table].writerow({k: _json(v) if isinstance(v, (list, dict)) else v for k, v in value.items()})

    def line(self, table, value):
        self.lines[table].write(_json(value) + '\n')

    def flush(self):
        for handle in self.handles:
            handle.flush()

    def close(self):
        self.positions.close()
        for handle in self.handles:
            handle.close()


def _state_caps(states, date, arm):
    if 'date' not in states or states.date.duplicated().any():
        raise ResearchError('STATE_HISTORY', 'states require unique explicit dates')
    row = states.loc[states.date == date]
    if len(row) != 1:
        raise ResearchError('STATE_HISTORY', f'missing state {date}')
    caps = [float(row.iloc[0][key]) for key in ('hybrid_stock', 'single_cap')]
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in caps):
        raise ResearchError('STATE_HISTORY', 'nonfinite or invalid current caps')
    return (1., 1.) if arm in ('T', 'G', 'S') else tuple(caps)


def _q_at(signals, day, classes):
    rows = np.flatnonzero(signals.dates == day)
    if len(rows) != 1:
        raise ResearchError('SIGNAL', f'missing signal {day}')
    q = {c: float(w) for c, w in zip(signals.codes, signals.q5[rows[0]]) if w > 0}
    if (not q or not np.isclose(sum(q.values()), 1., atol=1e-10, rtol=0)
            or any(classes.get(c) != 'stock' for c in q)):
        raise ResearchError('SIGNAL', 'nonempty normalized stock-only q required')
    return q


def _base(window, q, active, treasury):
    if sum(active) == 1:
        return np.asarray(active, float)
    columns = []
    if active[0]:
        columns.append(sum(window.returns[-60:, window.codes.index(c)] * w for c, w in q.items()))
    if active[1]:
        columns.append(window.returns[-60:, window.codes.index(treasury)])
    if active[2]:
        columns.append(window.returns[-60:, window.codes.index('518880.SH')])
    result = np.zeros(3)
    result[np.array(active)] = inverse_vol(np.column_stack(columns))
    return result


def _save_window(root, ref, window, timing, budget, weights, *, storage=None, **extra):
    payload = dict(schema_version=np.array(1), timing=np.array(timing), budget=np.array(budget),
        codes=np.asarray(window.codes), start_dates=window.start_dates, end_dates=window.end_dates,
        probabilities=window.probabilities,
        actual_weights=np.array([weights.get(c, 0.) for c in window.codes]))
    if storage is None:
        payload['returns'] = window.returns
    else:
        payload['returns_descriptor'] = np.array(_json(storage.descriptor(window)))
    payload.update(extra)
    np.savez_compressed(root / ref, **payload)


def _risk(window, weights, alpha):
    if not set(weights) <= set(window.codes):
        raise ResearchError('RISK_CODES', 'risk snapshot omitted positive actual holdings')
    return weighted_cvar(-window.returns @ np.array([weights.get(c, 0.) for c in window.codes]),
                         window.probabilities, alpha)


def _pure_result(window, q, arm, treasury):
    weights = np.array([q.get(c, 0.) if arm == 'S' else
                        float(c == (treasury if arm == 'T' else '518880.SH')) for c in window.codes])
    return AllocationResult(window.codes, weights, np.array(_ACTIVE[arm], float), 0.,
                            {'schema_version': 1, 'status': 'PURE_REFERENCE', 'solves': []})


def _target_evidence(state, result, snapshot, order, reason, risk_ref, certificate_ref):
    raw = dict(zip(result.codes, map(float, result.weights)))
    interpreted = {c: max(0., w) for c, w in raw.items()}
    nav, _ = mark_weights(state, snapshot['prices'])
    delta = {c: interpreted[c] - w for c, w in raw.items()}
    return dict(schema_version=1, signal_date=state.date,
        execution_date=None if order is None else order.execution_date, reason=reason,
        q=snapshot['q'], base=list(map(float, snapshot['base'])),
        active_categories=list(snapshot['active_categories']), raw_asset_weights=raw,
        execution_asset_weights=interpreted, interpreted_minus_raw_weight=delta,
        interpreted_minus_raw_ideal_units={c: nav * w / snapshot['prices'][c] for c, w in delta.items()},
        category_weights=result.category_weights.tolist(), active_cash=float(result.cash),
        semantic_active_cash=min(1., max(0., float(result.cash))),
        equity_cap=snapshot['equity_cap'], single_cap=snapshot['single_cap'],
        budget=snapshot['budget'], risk_ref=risk_ref, certificate_ref=certificate_ref,
        signal_state={'date': state.date, 'units': state.units, 'cash': state.cash,
                      'previous_nav': state.previous_nav, 'nav': nav},
        signal_prices=snapshot['prices'], signal_can_buy=snapshot['can_buy'],
        signal_can_sell=snapshot['can_sell'], frozen_order=None if order is None else asdict(order),
        order_id=None if order is None else fingerprint(asdict(order)),
        outcome='no_next_execution' if order is None else 'scheduled' if order.delta else 'no_trade_needed')


def run_account(arm: str, panel: MarketPanel, signals: SignalPanel | MembershipPanel, states: pd.DataFrame,
                budget: float, cfg: dict, output: Path, *, reference=None) -> dict:
    """Execute one frozen arm; caller may run all eight against shared inputs.

    Tables and paths are described by schema.json. All solver attempts, problem
    inputs, targets and original requests survive, including failed decisions.
    """
    cfg = validate_config(cfg)
    if arm not in _ACTIVE or not np.isfinite(budget) or budget <= 0:
        raise ResearchError('ACCOUNT', 'known arm and positive fixed budget required')
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    for folder in ('risk', 'monitor-risk', 'posttrade-risk', 'problems', 'certificates'):
        (root / folder).mkdir()
    status = dict(schema_version=1, arm=arm, status='running', last_ledger_date=None,
                  last_monitor_date=None, failed_date=None, reason=None, data_certified=False,
                  promotion_allowed=False, live_execution=False)
    atomic_json(root / 'status.json', status)
    atomic_json(root / 'schema.json', {'schema_version': 1, 'reference_base': 'account_directory',
        'date_format': 'YYYYMMDD', 'risk_units': 'return_fraction', 'tables': {
        'orders.csv': {'columns': _ORDER, 'sort_keys': ['date', 'code']},
        'fills.csv': {'columns': _ORDER, 'sort_keys': ['date', 'code']},
        'ledger.csv': {'columns': _LEDGER, 'sort_keys': ['date']},
        'events.csv': {'columns': _EVENT, 'sort_keys': ['date'], 'semantics': 'daily_episode_snapshots'},
        'monitor.csv': {'columns': _MONITOR, 'sort_keys': ['date']},
        'positions.parquet': {'columns': _POSITION_SCHEMA.names, 'sort_keys': ['date', 'code'],
                              'semantics': 'all_positive_actual_holdings; cash in ledger'},
        'targets.jsonl': {'sort_keys': ['signal_date']}, 'solver.jsonl': {'sort_keys': ['date']}},
        'timings': ['order_decision', 'posttrade_frozen', 'current_monitor']})
    writer = _Evidence(root)
    day, observation = None, None
    try:
        storage = WindowStoreWriter.for_account(root)
        if reference is None:
            repo = Path(__file__).resolve().parents[3]
            manifest = repo / cfg['sources']['q5_manifest']['path']
            reference = load_reference(manifest.parent.parent)
        start, end = [int(cfg[k].replace('-', '')) for k in ('start', 'end')]
        rows = np.flatnonzero((panel.dates >= start) & (panel.dates <= end))
        if not len(rows) or rows[0] == 0:
            raise ResearchError('CALENDAR', 'evaluation requires a preceding observed date')
        status.update(first_evaluation_date=int(panel.dates[rows[0]]),
                      last_evaluation_date=int(panel.dates[rows[-1]]), planned_days=len(rows))
        parsed = pd.to_datetime(panel.dates.astype(str), format='%Y%m%d').isocalendar()
        weeks = list(zip(parsed.year, parsed.week))
        weekly = {int(panel.dates[i]) for i in range(len(panel.dates))
                  if i == len(panel.dates)-1 or weeks[i] != weeks[i+1]}
        active, treasury = _ACTIVE[arm], 'CBA00621' if arm == 'B0' else '511010.SH'
        classes = dict(zip(panel.codes, panel.classes))
        required = ({treasury} if active[1] else set()) | ({'518880.SH'} if active[2] else set())
        if any(classes.get(c) != ('gold' if c == '518880.SH' else 'treasury') for c in required):
            raise ResearchError('ACCOUNT_ASSET', 'required source class missing or wrong')
        state = AccountState(int(panel.dates[rows[0]-1]), {}, cfg['initial_cash'], cfg['initial_cash'])
        atomic_json(root / 'initial_state.json', {'schema_version': 1, **asdict(state)})
        pending, frozen_window, event, q, base = None, None, None, {}, None
        for row in rows:
            day = int(panel.dates[row])
            observation = None
            prices = {c: float(p) for c, p in zip(panel.codes, panel.prices[row])}
            buys = dict(zip(panel.codes, map(bool, panel.can_buy[row])))
            sells = dict(zip(panel.codes, map(bool, panel.can_sell[row])))
            fill = execute_order(state, pending, prices, buys, sells, day, cfg)
            state = fill.state
            writer.row('ledger', fill.ledger)
            for record in fill.orders:
                writer.row('orders', record)
            for record in fill.fills:
                writer.row('fills', record)
            nav, weights = mark_weights(state, prices)
            writer.positions.write_table(pa.Table.from_pylist([
                dict(schema_version=1, date=day, code=c, **{'class': classes[c]}, units=state.units[c],
                     price=prices[c], value=state.units[c]*prices[c], weight=w)
                for c, w in sorted(weights.items())], schema=_POSITION_SCHEMA))
            status['last_ledger_date'] = day
            writer.flush()
            atomic_json(root / 'last_state.json', {'schema_version': 1, **asdict(state)})
            order_risk, order_ref = None, None
            if pending is not None:
                order_risk = _risk(frozen_window, weights, cfg['alpha'])
                order_ref = f'posttrade-risk/{day}.npz'
                _save_window(root, order_ref, frozen_window, 'posttrade_frozen', budget, weights,
                             storage=storage,
                             order_risk_ref=np.array(pending.risk_ref), order_id=np.array(fingerprint(asdict(pending))))
            pending = None
            equity_cap, single_cap = _state_caps(states, day, arm)
            refresh = day in weekly or row == rows[0]
            next_q = _q_at(signals, day, classes) if active[0] and refresh else q
            # The archived order window is checked separately above. Do not
            # recursively carry all historical basket codes into new windows.
            codes = tuple(sorted(set(weights) | set(q) | set(next_q) | required))
            p = conditional_probabilities(reference, states, panel.dates, int(row))
            window = window_at(panel, int(row), codes, p)
            risk = _risk(window, weights, cfg['alpha'])
            monitor_ref = f'monitor-risk/{day}.npz'
            _save_window(root, monitor_ref, window, 'current_monitor', budget, weights, storage=storage)
            event = observe_event(event, day, None if order_risk is None else order_risk-budget,
                                  risk-budget, cfg['risk_tolerance'])
            reason = decision_reason(arm, refresh, event)
            stock_weights = [w for c, w in weights.items() if classes[c] == 'stock']
            observation = dict(schema_version=1, date=day, order_cvar=order_risk,
                order_excess=None if order_risk is None else order_risk-budget, order_risk_ref=order_ref,
                current_cvar=risk, current_excess=risk-budget, current_risk_ref=monitor_ref,
                single_cap_excess=max(stock_weights, default=0.)-single_cap,
                equity_cap_excess=sum(stock_weights)-equity_cap, event_id=event['event_id'],
                active=event['active'], decision_reason=reason, outcome='observe_only')
            status['last_monitor_date'] = day
            if refresh:
                q = next_q
                base = _base(window, q, active, treasury)
            outcome = 'observe_only'
            if reason:
                risk_ref, problem_ref = f'risk/{day}.npz', f'problems/{day}.json'
                certificate_ref = f'certificates/{day}.json'
                snapshot = dict(date=day, q=q, base=base.tolist(), active_categories=list(active),
                    prices={c: prices[c] for c in codes}, can_buy={c: buys[c] for c in codes},
                    can_sell={c: sells[c] for c in codes}, equity_cap=equity_cap,
                    single_cap=single_cap, budget=budget if arm in ('R1', 'R2') else None)
                _save_window(root, risk_ref, window, 'order_decision', budget, weights,
                             storage=storage, fixed=np.zeros(len(codes)))
                # Save decision inputs before adapter/solver: failure must remain reconstructible.
                problem_record = dict(schema_version=1, date=day, arm=arm, snapshot=snapshot,
                    state=asdict(state), risk_ref=risk_ref, problem=None)
                atomic_json(root / problem_ref, problem_record)
                try:
                    if arm in ('T', 'G', 'S'):
                        result = _pure_result(window, q, arm, treasury)
                    else:
                        problem = make_problem(snapshot, window, state, cfg, arm)
                        problem_record['problem'] = problem_evidence(problem, window, storage)
                        atomic_json(root / problem_ref, problem_record)
                        _save_window(root, risk_ref, window, 'order_decision', budget, weights,
                            storage=storage,
                            fixed=problem.fixed, mapping=problem.mapping, lower=problem.lower,
                            upper=problem.upper, base=problem.base,
                            equity_cap=np.array(problem.equity_cap), single_cap=np.array(problem.single_cap),
                            active_categories=np.array(problem.active_categories))
                        result = project(problem)
                    diagnostics = result.diagnostics
                except Exception as error:
                    diagnostics = getattr(error, 'diagnostics', {'status': 'failed', 'error': str(error)})
                    digest = write_certificate(root / certificate_ref, diagnostics)
                    writer.line('solver', dict(schema_version=2, date=day, problem_ref=problem_ref,
                                               certificate_ref=certificate_ref, certificate_sha256=digest))
                    raise
                digest = write_certificate(root / certificate_ref, diagnostics)
                writer.line('solver', dict(schema_version=2, date=day, problem_ref=problem_ref,
                                          certificate_ref=certificate_ref, certificate_sha256=digest))
                if row < rows[-1]:
                    pending = make_order(state, result, snapshot['prices'], snapshot['can_buy'],
                        snapshot['can_sell'], int(panel.dates[row+1]), reason, risk_ref, cfg)
                target = _target_evidence(state, result, snapshot, pending, reason, risk_ref, certificate_ref)
                target['problem_ref'] = problem_ref
                target.update(is_initial_signal=bool(row == rows[0]), is_weekly_signal=day in weekly)
                writer.line('targets', target)
                outcome = target['outcome']
                if pending is not None:
                    frozen_window = window
                    if arm == 'R2' and event['active'] and pending.delta:
                        event['corrective_order_ids'].append(target['order_id'])
            if event['event_id']:
                writer.row('events', event)
            observation['outcome'] = outcome
            writer.row('monitor', observation)
            observation = None
            writer.flush()
            atomic_json(root / 'status.json', status)
        if storage is not None:
            storage.verify_unchanged()
        status['status'] = 'completed'
    except Exception as error:
        if observation is not None:
            observation['outcome'] = 'decision_failed'
            writer.row('monitor', observation)
            if event['event_id']:
                writer.row('events', event)
        status.update(status='failed', failed_date=day, reason=str(error),
                      error_code=getattr(error, 'code', type(error).__name__))
    finally:
        writer.close()
        atomic_json(root / 'status.json', status)
    return status
