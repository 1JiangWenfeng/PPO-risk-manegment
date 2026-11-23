"""全部潜在信号检查后，执行两个666日独立账户。"""
from dataclasses import asdict
import json
import math

import numpy as np

from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from cvar_portfolio.q5_four_bucket.data import write, require
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from cvar_portfolio.q5_multiasset.risk import weighted_cvar
from .allocation import allocate


def line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n')


def target(snapshot, arm):
    return allocate(snapshot['returns'], snapshot['probabilities'], snapshot['equity'], arm=='C1')


def expanded(snapshot, allocation):
    return {**{code:weight*allocation['weights'][0] for code,weight in snapshot['q'].items()},
            '511010.SH':allocation['weights'][1], '518880.SH':allocation['weights'][2]}


def check(inputs, folder, cfg):
    with (folder/'gate.jsonl').open('x', encoding='utf-8') as stream:
        for day in inputs.potential:
            snapshot = inputs.snapshot(int(day))
            targets = {arm:target(snapshot,arm) for arm in cfg['arms']}
            if snapshot['date'] in inputs.reference_budgets.index:
                require(abs(targets['C1']['budget']-inputs.reference_budgets.loc[snapshot['date']])<1e-10,
                        'dynamic budget differs from preserved original stock/bond reference')
            line(stream,dict(snapshot=snapshot,targets=targets))
    return dict(passed=True, potential_signals=len(inputs.potential), targets=2*len(inputs.potential), actual_signals=len(inputs.signal_rows))


def diagnostics(inputs, day, state, active_day, active_target):
    codes = sorted(c for c,u in state.units.items() if u>0)
    nav, weights = mark_weights(state, inputs.quotes(day,codes))
    w = np.array([weights[c] for c in codes])
    current_s = inputs.snapshot(day)
    current_t = target(current_s,'C1')
    current = weighted_cvar(-(inputs.returns(day,codes)@w),inputs.probabilities(day)) if codes else 0.
    frozen = weighted_cvar(-(inputs.returns(active_day,codes)@w),inputs.probabilities(active_day)) if codes else 0.
    category = [math.fsum(v for c,v in weights.items() if c in inputs.stock_positions),
                weights.get('511010.SH',0.),weights.get('518880.SH',0.),state.cash/nav]
    return dict(category_weights=category,current_cvar=current,frozen_cvar=frozen,
                current_budget=current_t['budget'],frozen_budget=active_target['budget'],
                current_excess=max(0.,current-current_t['budget']),
                frozen_excess=max(0.,frozen-active_target['budget']),
                stock_target=float(current_s['equity']),
                target_deviation_l1=float(np.abs(np.array(category)-np.r_[active_target['weights'],active_target['cash']]).sum()))


def run(inputs, folder, cfg):
    gate = {}
    with (folder/'gate.jsonl').open(encoding='utf-8') as stream:
        for value in stream:
            record = json.loads(value)
            gate[record['snapshot']['date']] = record
    initial_day = int(inputs.signal_rows[0])
    initial_date = int(inputs.dates[initial_day])
    initial = gate[initial_date]
    state = {a:AccountState(initial_date,{},cfg['initial_cash'],cfg['initial_cash']) for a in cfg['arms']}
    active_day = {a:initial_day for a in cfg['arms']}
    active_target = {a:initial['targets'][a] for a in cfg['arms']}
    pending = {}
    for arm in cfg['arms']:
        weights = expanded(initial['snapshot'],active_target[arm])
        pending[arm] = freeze_request(state[arm],weights,inputs.quotes(initial_day,list(weights)),
                                     int(inputs.dates[initial_day+1]),0.,cfg)
    write(folder/'initial_orders.json',{a:asdict(v) for a,v in pending.items()})
    signal_rows = set(map(int,inputs.signal_rows))
    streams = {a:(folder/f'{a}.jsonl').open('x',encoding='utf-8') for a in cfg['arms']}
    try:
        for day in inputs.days:
            day = int(day)
            record = gate[int(inputs.dates[day])]
            require(record['snapshot']==inputs.snapshot(day),'gate snapshot changed')
            for arm in cfg['arms']:
                previous = state[arm]
                codes = sorted(set(previous.units) | (set(pending[arm].delta) if pending[arm] else set()))
                buy,sell = inputs.flags(day,codes)
                result = execute_order(previous,pending[arm],inputs.quotes(day,codes),buy,sell,int(inputs.dates[day]),cfg)
                state[arm] = result.state
                row = dict(date=int(inputs.dates[day]),ledger=result.ledger,units=state[arm].units,
                           orders=list(result.orders),fills=list(result.fills),
                           active_signal_date=int(inputs.dates[active_day[arm]]),
                           diagnostics=diagnostics(inputs,day,state[arm],active_day[arm],active_target[arm]),new_order=None)
                pending[arm] = None
                if day in signal_rows:
                    allocation = target(record['snapshot'],arm)
                    require(allocation==record['targets'][arm],'target changed')
                    weights = expanded(record['snapshot'],allocation)
                    codes = sorted(set(weights)|set(state[arm].units))
                    pending[arm] = freeze_request(state[arm],weights,inputs.quotes(day,codes),
                                                 int(inputs.dates[day+1]),allocation['cash'],cfg)
                    row['new_order'] = asdict(pending[arm])
                    active_day[arm],active_target[arm] = day,allocation
                line(streams[arm],row)
            if (day-int(inputs.days[0]))%150==0:
                print(f'account day {day-int(inputs.days[0])+1}/{len(inputs.days)}',flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    return dict(complete=True,days=len(inputs.days),arms=cfg['arms'],signals=len(inputs.signal_rows))
