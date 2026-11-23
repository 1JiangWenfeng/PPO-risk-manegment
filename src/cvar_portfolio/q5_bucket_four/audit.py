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


def gate_record(inputs,day,record):
    values=inputs.q[day-inputs.first]
    q={c:float(w) for c,w in zip(inputs.stocks,values) if w>0}
    codes=[*q,'511010.SH','518880.SH'];r=risk_matrix(inputs,day,codes)
    categories=np.column_stack((r[:,:len(q)]@np.array(list(q.values())),r[:,-2:]))
    p=probabilities(inputs,day);e=float(inputs.state_index.loc[int(inputs.dates[day]),'hybrid_stock'])
    compare(record,dict(date=int(inputs.dates[day]),q=q,returns=categories.tolist(),probabilities=p.tolist(),equity=e),'raw source gate')
    budget=tail(-(categories@np.array([e,1-e,0.])),p)
    return dict(snapshot=record,targets={'C1':{'upper':{'budget':budget}}})


def verify_target(inputs,day,t,actual,cash_weight,cfg,arm):
    q=inputs.q[day-inputs.first];e=float(inputs.state_index.loc[int(inputs.dates[day]),'hybrid_stock'])
    p=probabilities(inputs,day);s=t['lower'];a=t['upper']
    prior={c:w for c,w in actual.items() if c in inputs.stock_positions and w>0}
    compare(s['previous'],prior,'lower prior actual stocks')
    close(s['previous_defensive'],math.fsum(w for c,w in actual.items() if c not in inputs.stock_positions),'folded defensive prior',1e-12)
    close(s['previous_cash'],cash_weight,'lower prior cash',1e-12)
    require(s['controlled']==(arm=='C1' or cfg['lower_cvar_in_N0']),'lower risk mode')
    allcodes=sorted(set(s['stock_weights'])|set(prior)|set(inputs.basket(day)))
    raww=np.array([s['stock_weights'].get(c,0.) for c in allcodes])
    require(raww.min()>=0 and abs(raww.sum()-e)<2e-6 and s['cash']<=2e-6,'lower nonnegative/fixed equity')
    close(raww.sum()+s['bond']+s['cash'],1.,'lower simplex',2e-6)
    for c,v in s['relative'].items():close(v,s['stock_weights'][c]/raww.sum(),'stock relative',1e-12)
    require(set(s['relative'])==set(s['stock_weights']),'relative axes')
    r=risk_matrix(inputs,day,allcodes+['511010.SH','518880.SH'])
    rawq=np.array([q[inputs.stock_positions[c]] for c in allcodes])
    rawcat=np.column_stack((r[:,:len(allcodes)]@rawq,r[:,-2:]))
    budget=tail(-(rawcat@np.array([e,1-e,0.])),p)
    close(s['budget'],budget,'unchanged raw Q5 budget',1e-12)
    stockrisk=tail(-(r[:,:len(allcodes)]@raww+r[:,-2]*s['bond']),p)
    close(s['target_cvar'],stockrisk,'independent lower risk',1e-10)
    close(s['target_budget_excess'],max(0.,stockrisk-budget),'lower excess',1e-10)
    turnover=.5*math.fsum([*(abs(s['stock_weights'].get(c,0.)-prior.get(c,0.)) for c in allcodes),
                           abs(s['bond']-s['previous_defensive']),abs(s['cash']-cash_weight)])
    close(s['target_turnover'],turnover,'lower target turnover',1e-10)
    require(s['fallback']=='none','no hidden fallback')
    if s['initial']:
        compare(s['stock_weights'],{c:e*v for c,v in inputs.basket(day).items()},'initial original reference')
    else:
        require(s['solver_status'] in ('Solved','AlmostSolved') and turnover<=.5+2e-6,'lower solve status/turnover')
        cap=float(inputs.state_index.loc[int(inputs.dates[day]),'single_cap'])
        close(s['single_cap'],cap,'single cap',1e-12)
        require(raww.max()<=cap+2e-6,'single stock upper bound')
        selected=np.flatnonzero(q>0);score=inputs.ranks[day-inputs.first]
        selected=selected[np.argsort(-score[selected],kind='stable')]
        groups=[([inputs.stocks[i] for i in ids],q[ids]) for ids in np.array_split(selected,min(5,len(selected)))]
        old=sorted(c for c in prior if q[inputs.stock_positions[c]]==0)
        if old:groups.append((old,np.array([prior[c] for c in old])))
        for codes,raw in groups:
            base=raw/raw.sum();targetw=np.array([s['stock_weights'].get(c,0.) for c in codes])
            require(np.max(np.abs(targetw-targetw.sum()*base))<2e-6,'unchanged within-bucket relative weights')
        require(all(s['stock_weights'].get(c,0.)<=prior[c]+2e-6 for c in old),'off Q5 cannot grow')
    if s['controlled']:require(stockrisk<=budget+2e-6,'lower CVaR feasibility')
    rel=np.array([s['relative'].get(c,0.) for c in allcodes])
    categories=np.column_stack((r[:,:len(allcodes)]@rel,r[:,-2:]))
    compare(t['returns'],categories.tolist(),'optimized basket scenarios')
    inv=1/categories[-60:,1:].std(axis=0,ddof=1);base=np.r_[e,(1-e)*inv/inv.sum()]
    w=np.asarray(a['weights']);risk=tail(-(categories@w),p);ref=tail(-(categories@np.array([e,1-e,0.])),p)
    compare(a['base'],base.tolist(),'upper inverse vol base');compare(a['reference'],[e,1-e,0.],'upper reference')
    close(a['budget'],budget,'upper unchanged budget',1e-12);close(a['reference_cvar'],ref,'upper reference risk',1e-10)
    close(a['base_cvar'],tail(-(categories@base),p),'upper base risk',1e-10)
    require(w.shape==(3,) and w.min()>=0 and abs(w.sum()-1)<1e-12,'upper simplex')
    close(w[0],e,'upper HMM fixed stock',1e-12);close(a['cash'],0.,'zero minimum cash',1e-12)
    close(a['cvar'],risk,'upper final CVaR',1e-10)
    close(a['objective'],float(((w-base)**2).sum()),'upper deviation objective',1e-12)
    binding=bool(arm=='C1' and a['base_cvar']>budget)
    require(a['binding']==binding,'binding status')
    if not binding:compare(w.tolist(),base.tolist(),'nonbinding base')
    elif a['numerical_endpoint']:
        require(w[2]==0 and budget<ref<=budget+2e-6,'numerical endpoint tolerance')
    else:
        require(0<=w[2]<=base[2] and ref<=budget+1e-12,'upper feasible interval')
        close(risk,budget,'upper closest feasible boundary',1e-10)
    if arm=='C1':require(risk<=budget+2e-6,'upper CVaR target')


def freeze(inputs, day, units, nav, record, arm, cfg):
    t = record['targets'][arm]
    allocation=t['upper']
    weights={c:v*allocation['weights'][0] for c,v in t['lower']['relative'].items()}
    weights.update({'511010.SH':allocation['weights'][1],'518880.SH':allocation['weights'][2]})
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
    with (folder/'targets.jsonl').open(encoding='utf-8') as stream:
        target_rows=list(map(json.loads,stream))
    require([r['date'] for r in target_rows]==[int(inputs.dates[d]) for d in inputs.signal_rows],'exact target signal dates')
    for row in target_rows:gates[row['date']]['targets']=row['targets']
    results = {}
    initial_day = int(inputs.signal_rows[0])
    initial_date = int(inputs.dates[initial_day])
    initial_orders = read(folder/'initial_orders.json')
    for arm in cfg['arms']:
        units, cash, previous_nav = {},cfg['initial_cash'],cfg['initial_cash']
        active = initial_day
        active_target = gates[initial_date]['targets'][arm]
        verify_target(inputs,initial_day,active_target,{},1.,cfg,arm)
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
                            current_budget=now['upper']['budget'],frozen_budget=active_target['upper']['budget'],
                            current_excess=max(0.,current-now['upper']['budget']),frozen_excess=max(0.,frozen-active_target['upper']['budget']),
                            stock_target=gates[date]['snapshot']['equity'],
                            target_deviation_l1=float(np.abs(np.array(category)-np.r_[active_target['upper']['weights'],0.]).sum()))
                compare(row['diagnostics'],diag,'independent risk')
                require(row['active_signal_date']==int(inputs.dates[active]),'active scenario signal')
                previous_nav = nav;pending = None
                if day in inputs.signal_rows:
                    verify_target(inputs,day,gates[date]['targets'][arm],weighted,cash/nav,cfg,arm)
                    pending = freeze(inputs,day,units,nav,gates[date],arm,cfg)
                    compare(row['new_order'],pending,'next frozen quantities')
                    active = day;active_target = gates[date]['targets'][arm];signals+=1
                else:
                    require(row['new_order'] is None,'unexpected rebalance')
            require(not stream.read().strip(),'extra account date')
        results[arm] = dict(passed=True,days=len(inputs.days),signals=signals,max_cash_error=max_cash_error)
    return dict(passed=True,accounts=results,gate_targets=2*len(target_rows))
