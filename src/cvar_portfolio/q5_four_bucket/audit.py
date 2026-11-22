"""Independent scalar optimization, cash/quantity reconstruction and risk audit.

Does not import allocation, engine or execution. Low-level read-only input axes
and original conditional probability function are shared, never their targets.
"""
from decimal import Decimal, ROUND_DOWN
import json
import math

import numpy as np
import pandas as pd

from .data import require


def close(actual, expected, name, atol=1e-8):
    require(np.isfinite(actual) and np.isfinite(expected) and abs(actual-expected)<=atol, name)


def compare(actual, expected, name):
    if isinstance(expected,dict):
        require(set(actual)==set(expected),name+' keys')
        for key in expected:
            compare(actual[key],expected[key],name+'/'+str(key))
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),name+' shape')
        for i,(a,e) in enumerate(zip(actual,expected)):
            compare(a,e,name+'/'+str(i))
    elif isinstance(expected,float):
        close(actual,expected,name, max(1e-12,abs(expected)*1e-12))
    else:
        require(actual==expected,name)


def tail(loss, p):
    remain, value = .05, 0.
    for index in np.argsort(-np.asarray(loss),kind='stable'):
        take = min(remain,float(p[index]))
        value += take * float(loss[index]) / .05
        remain -= take
        if remain<=1e-16:
            break
    require(remain<1e-12,'risk mass')
    return value


def truncate(value, step):
    quantum = Decimal(str(step))
    ticks = (Decimal(str(value))/quantum).to_integral_value(rounding=ROUND_DOWN)
    result = float(ticks*quantum)
    return float(max(Decimal(0),ticks-1)*quantum) if result>value else result


def independently_target(inputs, day, cfg):
    # Reconstruct directly from bound arrays; no producer snapshot/allocator.
    day_date = int(inputs.dates[day])
    values = np.asarray(inputs.q[inputs.qrows[day_date]],float)
    require(np.isfinite(values).all() and (values>=0).all() and abs(values.sum()-1)<1e-10,'audit q')
    q = {c:float(w) for c,w in zip(inputs.stocks,values) if w>0}
    codes = [*q,'511010.SH','518880.SH']
    prices = inputs.prices[day-252:day+1,[inputs.positions[c] for c in codes]]
    require(prices.shape==(253,len(codes)) and np.isfinite(prices).all() and (prices>0).all(),'audit prices')
    r = prices[1:]/prices[:-1]-1
    categories = np.column_stack((r[:,:len(q)] @ np.asarray(list(q.values())),r[:,-2:]))
    p = inputs.probabilities(day)
    row = inputs.state_index.loc[day_date]
    cap = float(row.hybrid_stock)
    volatility = np.std(categories[-60:],axis=0,ddof=1)
    require((volatility>1e-8).all() and 0<=cap<=1 and cfg['budget']>0,'audit target domain')
    inv = 1/volatility
    base = inv/inv.sum()
    excess = max(0.,base[0]-cap)
    ratio = base[1:]/base[1:].sum()
    base[1:] += excess*ratio
    base[0] -= excess
    risk = tail(-(categories@base),p)
    targets = {}
    for arm in cfg['arms']:
        s = min(1.,cfg['budget']/risk) if arm=='C1' and risk>0 else 1.
        targets[arm] = dict(base=base.tolist(),weights=(s*base).tolist(),cash=1-s,
                            base_cvar=risk,cvar=s*risk,scale=s,objective=(1-s)**2)
        require((s*base>=0).all() and s*base[0]<=cap+2e-6 and
                abs(sum(s*base)+1-s-1)<=2e-6,'audit target feasibility')
        if arm=='C1':
            require(s*risk<=cfg['budget']+cfg['risk_tolerance'],'audit target CVaR')
            # Monotone objective gives the largest feasible s on [0,1].
            require(s==1 or abs(s*risk-cfg['budget'])<1e-12,'audit radial optimality')
    snapshot = dict(date=day_date,q=q,returns=categories.tolist(),probabilities=p.tolist(),
                    cap=cap,single_cap=float(row.single_cap))
    return snapshot, targets


def independently_fills(units, cash, requests, prices, buys, sells, cfg):
    step, fee = cfg['unit_step'],cfg['cost_per_side']
    actual = {c:0. for c in requests}
    for c,d in requests.items():
        if d<0 and sells[c]:
            actual[c] = -truncate(min(-d,units.get(c,0.)),step)
    available = math.fsum([cash,*(-d*prices[c]*(1-fee) for c,d in actual.items() if d<0)])
    allowed = {c:d for c,d in requests.items() if d>0 and buys[c]}
    required = math.fsum(d*prices[c]*(1+fee) for c,d in allowed.items())
    scale = min(1.,max(0.,available)/required) if required else 1.
    quantities = {c:truncate(d*scale,step) for c,d in allowed.items()}
    total = math.fsum(d*prices[c]*(1+fee) for c,d in quantities.items())
    if total>max(0.,available):
        for c in reversed(sorted(quantities)):
            if not quantities[c]:
                continue
            ticks = max(1,math.ceil((total-max(0.,available))/(step*prices[c]*(1+fee))))
            quantities[c] = truncate(max(0.,quantities[c]-ticks*step),step)
            total = math.fsum(d*prices[k]*(1+fee) for k,d in quantities.items())
            if total<=max(0.,available):
                break
    actual.update(quantities)
    require(total<=max(0.,available),'audit funding')
    return actual,scale


def audit_accounts(inputs, folder, cfg):
    count = 0
    with (folder/'gate.jsonl').open(encoding='utf-8') as gates:
        for day in inputs.days:
            snapshot,targets = independently_target(inputs,int(day),cfg)
            compare(json.loads(next(gates)),dict(snapshot=snapshot,targets=targets),'gate')
            count += 1
        require(not gates.read().strip(),'extra gate row')
    result = {}
    stock_set = set(inputs.stocks)
    for arm in cfg['arms']:
        units, cash, previous_nav = {},cfg['initial_cash'],cfg['initial_cash']
        pending,active_day,active_target = None,None,None
        max_cash_error = 0.
        with (folder/f'{arm}.jsonl').open(encoding='utf-8') as stream:
            for day in inputs.days:
                day = int(day)
                rec = json.loads(next(stream))
                date = int(inputs.dates[day])
                require(rec['date']==date,'account date axis')
                request = {} if pending is None else pending['delta']
                require(pending is None or pending['execution_date']==date,'next date execution')
                codes = sorted(set(units)|set(request))
                prices = inputs.quotes(day,codes)
                buys,sells = inputs.flags(day,codes)
                pre_nav = math.fsum([cash,*(u*prices[c] for c,u in sorted(units.items()) if u>0)])
                actual,scale = independently_fills(units,cash,request,prices,buys,sells,cfg)
                require(len(rec['orders'])==len(request),'missing request evidence')
                require([r['code'] for r in rec['orders']]==sorted(request),'request code sequence')
                before = dict(units)
                for c,d in actual.items():
                    if d:
                        units[c] = math.fsum([units.get(c,0.),d])
                fees = math.fsum(abs(d)*prices[c]*cfg['cost_per_side'] for c,d in actual.items())
                cash = math.fsum([cash,*(-d*prices[c] for c,d in actual.items()),-fees])
                require(cash>=-1e-8 and all(u>=0 for u in units.values()),'audit nonnegative balance')
                for row in rec['orders']:
                    c = row['code']
                    close(row['requested_delta'],request[c],'requested delta',1e-12)
                    close(row['filled_delta'],actual[c],'actual fill',1e-12)
                    close(row['unfilled_delta'],request[c]-actual[c],'unfilled delta',1e-12)
                    require(row['can_buy']==buys[c] and row['can_sell']==sells[c],'execution flags')
                    for key,value in dict(price=prices[c],units_before=before.get(c,0.),units_after=units.get(c,0.),
                                          notional=abs(actual[c])*prices[c],gross_cash_flow=-actual[c]*prices[c],
                                          fee=abs(actual[c])*prices[c]*cfg['cost_per_side']).items():
                        close(row[key],value,key,max(1e-10,abs(value)*1e-12))
                    expected_scale = (0. if not buys[c] else scale) if request[c]>0 else 1.
                    close(row['buy_scale'],expected_scale,'fill scale',1e-12)
                    require(('buy_proxy_blocked' in row['reasons'])==(request[c]>0 and not buys[c]),'buy rejection')
                    require(('sell_proxy_blocked' in row['reasons'])==(request[c]<0 and not sells[c]),'sell rejection')
                    require(('cash_shortfall' in row['reasons'])==(request[c]>0 and buys[c] and scale<1),'cash rejection')
                    require(row['date']==date and row['signal_date']==pending['signal_date'],'fill dates')
                compare(rec['fills'],[r for r in rec['orders'] if r['filled_delta']!=0],'fills')
                compare(rec['units'],units,'units')
                nav = math.fsum([cash,*(u*prices[c] for c,u in sorted(units.items()) if u>0)])
                ledger = rec['ledger']
                for key,value in dict(previous_nav=previous_nav,pretrade_nav=pre_nav,nav=nav,cash=cash,fees=fees,
                                      daily_return=nav/previous_nav-1,buy_scale=scale).items():
                    close(ledger[key],value,'ledger/'+key,max(1e-8,abs(value)*1e-12))
                require(ledger['date']==date,'ledger date')
                close(nav,pre_nav-fees,'self financing',max(1e-6,nav*1e-12))
                max_cash_error = max(max_cash_error,abs(ledger['cash']-cash))
                require(rec['active_signal_date']==(None if active_day is None else int(inputs.dates[active_day])), 'active signal')
                positive = sorted(c for c,u in units.items() if u>0)
                weights = np.asarray([units[c]*prices[c]/nav for c in positive])
                def risk(at):
                    p = inputs.prices[at-252:at+1,[inputs.positions[c] for c in positive]]
                    require(np.isfinite(p).all() and (p>0).all(),'audit actual risk prices')
                    return tail(-((p[1:]/p[:-1]-1)@weights),inputs.probabilities(at)) if positive else 0.
                current,frozen = risk(day),risk(active_day) if active_day is not None else 0.
                weighted = dict(zip(positive,weights))
                category = [math.fsum(v for c,v in weighted.items() if c in stock_set),weighted.get('511010.SH',0.),
                            weighted.get('518880.SH',0.),cash/nav]
                state = inputs.state_index.loc[date]
                goal = active_target['weights']+[active_target['cash']] if active_target else [0.,0.,0.,1.]
                diag = dict(current_cvar=current,frozen_cvar=frozen,current_excess=max(0.,current-cfg['budget']),
                            frozen_excess=max(0.,frozen-cfg['budget']),category_weights=category,
                            target_deviation_l1=float(np.abs(np.asarray(category)-goal).sum()),
                            stock_cap_excess=max(0.,category[0]-float(state.hybrid_stock)),
                            single_cap_excess=max(0.,max([v for c,v in weighted.items() if c in stock_set] or [0.])-float(state.single_cap)))
                compare(rec['diagnostics'],diag,'risk diagnostic')
                previous_nav = nav
                pending = None
                week = lambda d: pd.Timestamp(str(int(d))).isocalendar()[:2]
                scheduled = day!=inputs.days[-1] and (day==inputs.days[0] or
                              week(inputs.dates[day])!=week(inputs.dates[day+1]))
                if scheduled:
                    snapshot,targets = independently_target(inputs,day,cfg)
                    t = targets[arm]
                    w = {c:v*t['weights'][0] for c,v in snapshot['q'].items()}
                    w.update({'511010.SH':t['weights'][1],'518880.SH':t['weights'][2]})
                    quotes = inputs.quotes(day,sorted(set(w)|set(units)))
                    delta = {}
                    for c in sorted(set(w)|set(units)):
                        d = nav*w.get(c,0.)/quotes[c]-units.get(c,0.)
                        quantity = truncate(abs(d),cfg['unit_step'])
                        if quantity:
                            delta[c] = math.copysign(quantity,d)
                    expected = dict(signal_date=date,execution_date=int(inputs.dates[day+1]),delta=delta,
                                    origin='weekly',risk_ref=str(date),active_cash_target=t['cash'])
                    # Producer targets can differ from scalar tail summation by
                    # roundoff; deltas may differ by at most one protocol tick.
                    new = rec['new_order']
                    require(new is not None and set(new['delta'])==set(delta),'complete frozen request')
                    for c in delta:
                        close(new['delta'][c],delta[c],'signal delta',cfg['unit_step']*1.01)
                    compare({k:v for k,v in new.items() if k!='delta'},
                            {k:v for k,v in expected.items() if k!='delta'},'order identity')
                    pending = new
                    active_day,active_target = day,t
                else:
                    require(rec['new_order'] is None,'unexpected signal')
            require(not stream.read().strip(),'extra account date')
        result[arm] = {'passed':True,'days':count,'max_cash_error':max_cash_error}
    return {'passed':True,'accounts':result,'gate_targets':count*2}
