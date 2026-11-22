"""Streaming two-account quantities; source scenarios never copied to account logs."""
from dataclasses import asdict
import json
import math

import numpy as np

from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from cvar_portfolio.q5_multiasset.risk import weighted_cvar
from .allocation import allocate, freeze_request
from .data import require


def line(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n')
    stream.flush()


def target(snapshot, cfg, arm):
    return allocate(snapshot['returns'], snapshot['probabilities'], snapshot['cap'], cfg['budget'], arm=='C1')


def expanded(snapshot, allocation):
    weights = {c:w*allocation['weights'][0] for c,w in snapshot['q'].items()}
    weights.update({'511010.SH':allocation['weights'][1], '518880.SH':allocation['weights'][2]})
    return weights


def check_targets(inputs, folder, cfg):
    with (folder/'gate.jsonl').open('x',encoding='utf-8') as stream:
        for day in inputs.days:
            snapshot = inputs.snapshot(int(day))
            record = dict(snapshot=snapshot, targets={a:target(snapshot,cfg,a) for a in cfg['arms']})
            line(stream, record)
    return {'passed': True, 'days':len(inputs.days), 'targets':len(inputs.days)*2}


def diagnostics(inputs, day, state, active_day, active_target, cfg):
    codes = sorted(c for c,u in state.units.items() if u>0)
    nav, weights = mark_weights(state, inputs.quotes(day,codes))
    w = np.asarray([weights[c] for c in codes])
    def risk(at):
        return weighted_cvar(-(inputs.returns(at,codes) @ w),inputs.probabilities(at)) if codes else 0.
    current, frozen = risk(day), risk(active_day) if active_day is not None else 0.
    stocks = set(inputs.stocks)
    category = [math.fsum(v for c,v in weights.items() if c in stocks),
                weights.get('511010.SH',0.),weights.get('518880.SH',0.),state.cash/nav]
    state_row = inputs.state_index.loc[int(inputs.dates[day])]
    max_stock = max([v for c,v in weights.items() if c in stocks] or [0.])
    goal = active_target['weights']+[active_target['cash']] if active_target else [0.,0.,0.,1.]
    return {'current_cvar':current, 'frozen_cvar':frozen,
            'current_excess':max(0.,current-cfg['budget']), 'frozen_excess':max(0.,frozen-cfg['budget']),
            'category_weights':category, 'target_deviation_l1':float(np.abs(np.asarray(category)-goal).sum()),
            'stock_cap_excess':max(0.,category[0]-float(state_row.hybrid_stock)),
            'single_cap_excess':max(0.,max_stock-float(state_row.single_cap))}


def run_accounts(inputs, folder, cfg):
    states = {a:AccountState(int(inputs.dates[inputs.days[0]-1]),{},cfg['initial_cash'],cfg['initial_cash']) for a in cfg['arms']}
    pending = dict.fromkeys(cfg['arms'])
    active_day, active_target = dict.fromkeys(cfg['arms']),dict.fromkeys(cfg['arms'])
    streams = {}
    try:
        for a in cfg['arms']:
            streams[a] = (folder/f'{a}.jsonl').open('x',encoding='utf-8')
        with (folder/'gate.jsonl').open(encoding='utf-8') as gates:
            for day in inputs.days:
                day = int(day)
                gate = json.loads(next(gates))
                snapshot = inputs.snapshot(day)
                require(gate['snapshot']==snapshot,'daily gate differs from bound source')
                for arm in cfg['arms']:
                    allocation = target(snapshot,cfg,arm)
                    require(allocation==gate['targets'][arm], 'target differs from complete-history gate')
                    previous = states[arm]
                    codes = sorted(set(previous.units) | (set(pending[arm].delta) if pending[arm] else set()))
                    quotes = inputs.quotes(day,codes)
                    buy,sell = inputs.flags(day,codes)
                    filled = execute_order(previous,pending[arm],quotes,buy,sell,int(inputs.dates[day]),cfg)
                    states[arm] = filled.state
                    risk = diagnostics(inputs,day,filled.state,active_day[arm],active_target[arm],cfg)
                    record = dict(date=int(inputs.dates[day]), ledger=filled.ledger,
                                  units=filled.state.units, orders=list(filled.orders), fills=list(filled.fills),
                                  active_signal_date=None if active_day[arm] is None else int(inputs.dates[active_day[arm]]),
                                  diagnostics=risk, new_order=None)
                    pending[arm] = None
                    if inputs.scheduled(day):
                        weights = expanded(snapshot,allocation)
                        codes = sorted(set(weights)|set(filled.state.units))
                        order = freeze_request(filled.state,weights,inputs.quotes(day,codes),
                                               int(inputs.dates[day+1]),allocation['cash'],cfg)
                        pending[arm] = order
                        active_day[arm],active_target[arm] = day,allocation
                        record['new_order'] = asdict(order)
                    line(streams[arm],record)
            require(not gates.read().strip(),'extra gate dates')
    finally:
        for stream in streams.values():
            stream.close()
    return {'complete':True,'days':len(inputs.days),'arms':cfg['arms']}
