"""先沿实际持仓路径预检全部桶式目标，再独立重放账户。"""
from dataclasses import asdict
import hashlib
import json
import math
import numpy as np
from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from cvar_portfolio.q5_four_bucket.data import write,read,require
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order,mark_weights
from cvar_portfolio.q5_multiasset.risk import weighted_cvar
from cvar_portfolio.q5_hmm_four.engine import line
from .allocation import target,expanded


def fingerprint(state):
    payload=json.dumps(asdict(state),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def baseline_budget(snapshot):
    return weighted_cvar(-(np.asarray(snapshot['returns'])@np.array([snapshot['equity'],1-snapshot['equity'],0.])),np.asarray(snapshot['probabilities']))


def request(inputs,day,state,t,cfg):
    w=expanded(t);codes=sorted(set(w)|set(state.units))
    return freeze_request(state,w,inputs.quotes(day,codes),int(inputs.dates[day+1]),t['upper']['cash'],cfg)


def step(inputs,day,state,pending,cfg):
    codes=sorted(set(state.units)|(set(pending.delta) if pending else set()))
    buys,sells=inputs.flags(day,codes)
    return execute_order(state,pending,inputs.quotes(day,codes),buys,sells,int(inputs.dates[day]),cfg)


def load_gates(folder):
    with (folder/'gate.jsonl').open(encoding='utf-8') as f:
        return {v['date']:v for v in map(json.loads,f)}


def load_targets(folder):
    with (folder/'targets.jsonl').open(encoding='utf-8') as f:
        return {v['date']:v['targets'] for v in map(json.loads,f)}


def check(inputs,folder,cfg):
    with (folder/'gate.jsonl').open('x',encoding='utf-8') as f:
        for day in inputs.potential:
            s=inputs.snapshot(int(day));b=baseline_budget(s)
            if s['date'] in inputs.reference_budgets.index:
                require(abs(b-inputs.reference_budgets.loc[s['date']])<1e-10,'original budget changed')
            line(f,s)
    gates=load_gates(folder);day=int(inputs.signal_rows[0]);date=int(inputs.dates[day])
    states={a:AccountState(date,{},cfg['initial_cash'],cfg['initial_cash']) for a in cfg['arms']}
    ts={a:target(inputs,day,states[a],gates[date],a,cfg,True) for a in cfg['arms']}
    pending={a:request(inputs,day,states[a],ts[a],cfg) for a in cfg['arms']}
    write(folder/'initial_orders.json',{a:asdict(v) for a,v in pending.items()})
    count=1
    with (folder/'targets.jsonl').open('x',encoding='utf-8') as f,(folder/'precheck_path.jsonl').open('x',encoding='utf-8') as path:
        line(f,dict(date=date,targets=ts))
        for day in inputs.days:
            day=int(day);date=int(inputs.dates[day])
            for arm in cfg['arms']:
                states[arm]=step(inputs,day,states[arm],pending[arm],cfg).state
                pending[arm]=None
            line(path,dict(date=date,states={a:fingerprint(s) for a,s in states.items()}))
            if day in inputs.signal_rows:
                ts={a:target(inputs,day,states[a],gates[date],a,cfg) for a in cfg['arms']}
                line(f,dict(date=date,targets=ts));count+=1
                pending={a:request(inputs,day,states[a],ts[a],cfg) for a in cfg['arms']}
            if (day-int(inputs.days[0]))%150==0:print(f'precheck day {day-int(inputs.days[0])+1}/{len(inputs.days)}',flush=True)
    require(count==len(inputs.signal_rows),'all actual signals checked')
    return dict(passed=True,potential_signals=len(inputs.potential),actual_signals=count,stock_targets=2*count,
                path_dependent_precheck=True,days=len(inputs.days))


def diagnostics(inputs,day,state,active_day,t,snapshot):
    codes=sorted(c for c,u in state.units.items() if u>0)
    nav,w=mark_weights(state,inputs.quotes(day,codes));v=np.array([w[c] for c in codes])
    current=weighted_cvar(-(inputs.returns(day,codes)@v),inputs.probabilities(day)) if codes else 0.
    frozen=weighted_cvar(-(inputs.returns(active_day,codes)@v),inputs.probabilities(active_day)) if codes else 0.
    b=baseline_budget(snapshot);a=t['upper']
    cat=[math.fsum(v for c,v in w.items() if c in inputs.stock_positions),w.get('511010.SH',0.),w.get('518880.SH',0.),state.cash/nav]
    return dict(category_weights=cat,current_cvar=current,frozen_cvar=frozen,current_budget=b,frozen_budget=a['budget'],
                current_excess=max(0.,current-b),frozen_excess=max(0.,frozen-a['budget']),stock_target=snapshot['equity'],
                target_deviation_l1=float(np.abs(np.array(cat)-np.r_[a['weights'],a['cash']]).sum()))


def run(inputs,folder,cfg):
    gates=load_gates(folder);targets=load_targets(folder)
    day=int(inputs.signal_rows[0]);date=int(inputs.dates[day])
    states={a:AccountState(date,{},cfg['initial_cash'],cfg['initial_cash']) for a in cfg['arms']}
    active={a:day for a in cfg['arms']};active_t=targets[date].copy()
    pending={a:request(inputs,day,states[a],active_t[a],cfg) for a in cfg['arms']}
    require({a:asdict(v) for a,v in pending.items()}==read(folder/'initial_orders.json'),'initial requests')
    streams={a:(folder/f'{a}.jsonl').open('x',encoding='utf-8') for a in cfg['arms']}
    try:
        with (folder/'precheck_path.jsonl').open(encoding='utf-8') as path:
            for day in inputs.days:
                day=int(day);date=int(inputs.dates[day]);expected=json.loads(next(path))
                require(expected['date']==date,'precheck path dates')
                for arm in cfg['arms']:
                    result=step(inputs,day,states[arm],pending[arm],cfg);states[arm]=result.state
                    require(fingerprint(states[arm])==expected['states'][arm],'path changed after precheck')
                    row=dict(date=date,ledger=result.ledger,units=states[arm].units,orders=list(result.orders),fills=list(result.fills),
                             active_signal_date=int(inputs.dates[active[arm]]),
                             diagnostics=diagnostics(inputs,day,states[arm],active[arm],active_t[arm],gates[date]),new_order=None)
                    pending[arm]=None
                    if day in inputs.signal_rows:
                        t=targets[date][arm]
                        pending[arm]=request(inputs,day,states[arm],t,cfg)
                        row['new_order']=asdict(pending[arm]);active[arm]=day;active_t[arm]=t
                    line(streams[arm],row)
                if (day-int(inputs.days[0]))%150==0:print(f'account day {day-int(inputs.days[0])+1}/{len(inputs.days)}',flush=True)
            require(not path.read().strip(),'extra precheck days')
    finally:
        for f in streams.values():f.close()
    return dict(complete=True,days=len(inputs.days),arms=cfg['arms'],signals=len(inputs.signal_rows),precheck_exact=True)
