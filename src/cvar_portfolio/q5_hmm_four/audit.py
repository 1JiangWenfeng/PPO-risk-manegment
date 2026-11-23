"""不调用配置器或执行器的四类配置、逐股数量现金及风险核验。"""
import json
import math

import numpy as np

from cvar_portfolio.q5_four_bucket.audit import close, compare, independently_fills, tail, truncate
from cvar_portfolio.q5_four_bucket.data import require, read


def probabilities(inputs, day):
    history = inputs.probabilities_array[day-252:day]
    current = inputs.probabilities_array[day]
    uniform = 1/252
    conditional = ((history+uniform)/(history.sum(axis=0)+1))@current
    deviation = conditional-uniform
    blend = min(.5,3*uniform/deviation.max()) if deviation.max()>0 else .5
    return uniform+blend*deviation


def risk_matrix(inputs, day, codes):
    values = inputs.q[day-inputs.first]
    ids = np.flatnonzero(values>0)
    peers = inputs.forward[day-252:day,ids]
    finite = np.isfinite(peers)
    count = finite.sum(axis=1)
    average = np.divide(np.where(finite,peers,0.).sum(axis=1),count,out=np.zeros(252),where=count>0)
    columns = []
    for code in codes:
        if code in inputs.stock_positions:
            stock = inputs.forward[day-252:day,inputs.stock_positions[code]]
            columns.append(np.where(np.isfinite(stock),stock,average))
        else:
            prices = inputs.prices[day-252:day+1,inputs.positions[code]]
            require(np.isfinite(prices).all() and (prices>0).all(),'independent ETF risk prices')
            columns.append(prices[1:]/prices[:-1]-1)
    return np.column_stack(columns) if codes else np.zeros((252,0))


def gate_record(inputs, day, record):
    values = inputs.q[day-inputs.first]
    q = {c:float(w) for c,w in zip(inputs.stocks,values) if w>0}
    codes = [*q,'511010.SH','518880.SH']
    r = risk_matrix(inputs,day,codes)
    categories = np.column_stack((r[:,:len(q)]@np.array(list(q.values())),r[:,-2:]))
    p = probabilities(inputs,day)
    equity = float(inputs.state_index.loc[int(inputs.dates[day]),'hybrid_stock'])
    compare(record['snapshot'],dict(date=int(inputs.dates[day]),q=q,returns=categories.tolist(),
                                   probabilities=p.tolist(),equity=equity),'gate source')
    std = categories[-60:,1:].std(axis=0,ddof=1)
    inv = 1/std
    base = np.r_[equity,(1-equity)*inv/inv.sum()]
    reference = np.array([equity,1-equity,0.])
    budget = tail(-(categories@reference),p)
    for arm, target in record['targets'].items():
        compare(target['base'],base.tolist(),'base')
        compare(target['reference'],reference.tolist(),'reference')
        close(target['budget'],budget,'dynamic budget',1e-12)
        close(target['base_cvar'],tail(-(categories@base),p),'base CVaR',1e-12)
        w = np.asarray(target['weights'])
        require(w.shape==(3,) and w.min()>=0 and abs(w.sum()-1)<1e-12,'target simplex')
        close(w[0],equity,'HMM fixed stock',1e-12)
        close(target['cash'],0.,'minimum cash feasible',1e-12)
        risk = tail(-(categories@w),p)
        close(target['cvar'],risk,'target CVaR',1e-12)
        close(target['objective'],float(np.sum((w-base)**2)),'projection objective',1e-12)
        if arm=='N0' or target['base_cvar']<=budget:
            compare(w.tolist(),base.tolist(),'unconstrained closest target')
        else:
            require(risk<=budget+1e-12 and 0<=w[2]<=base[2],'CVaR feasible adjustment')
            close(risk,budget,'convex feasible interval boundary',1e-10)
        if arm=='C1':
            require(risk<=budget+1e-12,'C1 risk certificate')
    return record


def freeze(inputs, day, units, nav, record, arm, cfg):
    t = record['targets'][arm]
    weights = {c:v*t['weights'][0] for c,v in record['snapshot']['q'].items()}
    weights.update({'511010.SH':t['weights'][1],'518880.SH':t['weights'][2]})
    codes = sorted(set(weights)|set(units))
    prices = inputs.quotes(day,codes)
    delta = {}
    for c in codes:
        d = nav*weights.get(c,0.)/prices[c]-units.get(c,0.)
        quantity = truncate(abs(d),cfg['unit_step'])
        if quantity:
            delta[c] = math.copysign(quantity,d)
    return dict(signal_date=int(inputs.dates[day]),execution_date=int(inputs.dates[day+1]),delta=delta,
                origin='weekly',risk_ref=str(int(inputs.dates[day])),active_cash_target=0.)


def audit(inputs, folder, cfg):
    gates = {}
    with (folder/'gate.jsonl').open(encoding='utf-8') as stream:
        for day in inputs.potential:
            record = gate_record(inputs,int(day),json.loads(next(stream)))
            gates[record['snapshot']['date']] = record
        require(not stream.read().strip(),'extra gate dates')
    results = {}
    initial_day = int(inputs.signal_rows[0])
    initial_date = int(inputs.dates[initial_day])
    initial_orders = read(folder/'initial_orders.json')
    for arm in cfg['arms']:
        units, cash, previous_nav = {},cfg['initial_cash'],cfg['initial_cash']
        active = initial_day
        active_target = gates[initial_date]['targets'][arm]
        pending = freeze(inputs,initial_day,units,previous_nav,gates[initial_date],arm,cfg)
        compare(initial_orders[arm],pending,'initial prior-close order')
        max_cash_error, signals = 0.,1
        with (folder/f'{arm}.jsonl').open(encoding='utf-8') as stream:
            for day in inputs.days:
                day = int(day);date = int(inputs.dates[day])
                row = json.loads(next(stream))
                require(row['date']==date,'account calendar')
                request = {} if pending is None else pending['delta']
                codes = sorted(set(units)|set(request))
                prices = inputs.quotes(day,codes)
                buys,sells = inputs.flags(day,codes)
                pre_nav = math.fsum([cash,*(u*prices[c] for c,u in sorted(units.items()) if u>0)])
                actual,scale = independently_fills(units,cash,request,prices,buys,sells,cfg)
                before = dict(units)
                for c,d in actual.items():
                    if d:
                        units[c] = math.fsum([units.get(c,0.),d])
                fees = math.fsum(abs(d)*prices[c]*cfg['cost_per_side'] for c,d in actual.items())
                cash = math.fsum([cash,*(-d*prices[c] for c,d in actual.items()),-fees])
                require(cash>=-1e-8 and all(v>=0 for v in units.values()),'balance nonnegative')
                require([v['code'] for v in row['orders']]==sorted(request),'all requested codes')
                for order in row['orders']:
                    c = order['code']
                    for key,value in dict(requested_delta=request[c],filled_delta=actual[c],
                        unfilled_delta=request[c]-actual[c],price=prices[c],units_before=before.get(c,0.),
                        units_after=units.get(c,0.),notional=abs(actual[c])*prices[c],
                        gross_cash_flow=-actual[c]*prices[c],fee=abs(actual[c])*prices[c]*cfg['cost_per_side']).items():
                        close(order[key],value,key,max(1e-12,abs(value)*1e-12))
                    require(order['can_buy']==buys[c] and order['can_sell']==sells[c],'trade flags')
                    require(order['signal_date']==pending['signal_date'] and order['date']==date,'fill dates')
                    require(('buy_proxy_blocked' in order['reasons'])==(request[c]>0 and not buys[c]),'buy rejection')
                    require(('sell_proxy_blocked' in order['reasons'])==(request[c]<0 and not sells[c]),'sell rejection')
                    require(('cash_shortfall' in order['reasons'])==(request[c]>0 and buys[c] and scale<1),'funding reason')
                compare(row['fills'],[r for r in row['orders'] if r['filled_delta']!=0],'fills')
                compare(row['units'],units,'actual holdings')
                nav = math.fsum([cash,*(u*prices[c] for c,u in sorted(units.items()) if u>0)])
                for key,value in dict(previous_nav=previous_nav,pretrade_nav=pre_nav,nav=nav,cash=cash,fees=fees,
                                      daily_return=nav/previous_nav-1,buy_scale=scale).items():
                    close(row['ledger'][key],value,'ledger/'+key,max(1e-8,abs(value)*1e-12))
                close(nav,pre_nav-fees,'self financing',max(1e-6,nav*1e-12))
                max_cash_error = max(max_cash_error,abs(row['ledger']['cash']-cash))
                positive = sorted(c for c,u in units.items() if u>0)
                weighted = {c:units[c]*prices[c]/nav for c in positive}
                weights = np.asarray(list(weighted.values()))
                current = tail(-(risk_matrix(inputs,day,positive)@weights),probabilities(inputs,day)) if positive else 0.
                frozen = tail(-(risk_matrix(inputs,active,positive)@weights),probabilities(inputs,active)) if positive else 0.
                now = gates[date]['targets']['C1']
                category = [math.fsum(v for c,v in weighted.items() if c in inputs.stock_positions),
                            weighted.get('511010.SH',0.),weighted.get('518880.SH',0.),cash/nav]
                diag = dict(category_weights=category,current_cvar=current,frozen_cvar=frozen,
                            current_budget=now['budget'],frozen_budget=active_target['budget'],
                            current_excess=max(0.,current-now['budget']),frozen_excess=max(0.,frozen-active_target['budget']),
                            stock_target=gates[date]['snapshot']['equity'],
                            target_deviation_l1=float(np.abs(np.array(category)-np.r_[active_target['weights'],0.]).sum()))
                compare(row['diagnostics'],diag,'independent risk')
                require(row['active_signal_date']==int(inputs.dates[active]),'active scenario signal')
                previous_nav = nav;pending = None
                if day in inputs.signal_rows:
                    pending = freeze(inputs,day,units,nav,gates[date],arm,cfg)
                    compare(row['new_order'],pending,'next frozen quantities')
                    active = day;active_target = gates[date]['targets'][arm];signals+=1
                else:
                    require(row['new_order'] is None,'unexpected rebalance')
            require(not stream.read().strip(),'extra account date')
        results[arm] = dict(passed=True,days=len(inputs.days),signals=signals,max_cash_error=max_cash_error)
    return dict(passed=True,accounts=results,gate_targets=2*len(gates))
