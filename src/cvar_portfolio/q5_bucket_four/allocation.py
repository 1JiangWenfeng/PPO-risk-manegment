"""原股票桶优化；上层只调整债金比例，预算仍来自原始Q5参照。"""
import math
import numpy as np
from cvar_portfolio.q5_four_bucket.data import require
from cvar_portfolio.q5_multiasset.execution import mark_weights
from cvar_portfolio.q5_multiasset.risk import inverse_vol,weighted_cvar


def lower(inputs,day,state,snapshot,*,initial=False,controlled=True):
    from q5risk.allocator import allocate
    n=len(inputs.stocks);q=inputs.q[day-inputs.first];e=snapshot['equity']
    codes=sorted(c for c,u in state.units.items() if u>0)
    nav,actual=mark_weights(state,inputs.quotes(day,codes))
    previous=np.zeros(n+2)
    for c,w in actual.items():
        if c in inputs.stock_positions:previous[inputs.stock_positions[c]]=w
        else:previous[n]+=w
    previous[-1]=state.cash/nav
    ids=np.flatnonzero((q>0)|(previous[:n]>0))
    r=inputs.returns(day,[*[inputs.stocks[i] for i in ids],'511010.SH'])
    p=np.asarray(snapshot['probabilities'])
    budget=weighted_cvar(-(np.asarray(snapshot['returns'])@np.array([e,1-e,0.])),p)
    cap=float(inputs.state_index.loc[int(inputs.dates[day]),'single_cap'])
    if initial:
        full=np.r_[e*q,1-e,0.]
        info=dict(target_cvar=weighted_cvar(-(r@full[np.r_[ids,n]]),p),target_turnover=float(np.abs(full-previous).sum()/2),
                  solver_status='initial_reference',fallback='none',target_budget_excess=0.)
    else:
        full,info=allocate(q,inputs.ranks[day-inputs.first],previous,r,ids,e,cap,budget,.95,
                           'relative_hard' if controlled else 'rank_only',fixed_stock=True,probabilities=p)
        require(info['fallback']=='none','lower allocator fallback: '+str(info))
    stock={c:float(w) for c,w in zip(inputs.stocks,full[:n]) if w>0}
    require(abs(math.fsum(stock.values())-e)<2e-6,'lower fixed HMM equity')
    relative={c:w/math.fsum(stock.values()) for c,w in stock.items()}
    categories=np.column_stack((inputs.returns(day,list(relative))@np.array(list(relative.values())),np.asarray(snapshot['returns'])[:,1:]))
    cert=dict(initial=initial,controlled=controlled,stock_weights=stock,relative=relative,
              bond=float(full[n]),cash=float(full[n+1]),
              previous={c:float(previous[i]) for c,i in inputs.stock_positions.items() if previous[i]>0},
              previous_defensive=float(previous[n]),previous_cash=float(previous[-1]),single_cap=cap,budget=budget,**info)
    require(not controlled or cert['target_cvar']<=budget+2e-6,'lower CVaR certification')
    return cert,categories


def upper(returns,probabilities,equity,budget,controlled):
    r=np.asarray(returns,float);p=np.asarray(probabilities,float)
    require(r.shape==(252,3) and np.isfinite(r).all(),'upper scenarios')
    base=np.r_[equity,(1-equity)*inverse_vol(r[-60:,1:])]
    reference=np.array([equity,1-equity,0.])
    def risk(g):return weighted_cvar(-(r@np.array([equity,1-equity-g,g])),p)
    ref_risk=risk(0.);base_risk=risk(base[2]);gold=float(base[2]);binding=bool(controlled and base_risk>budget)
    require(not controlled or ref_risk<=budget+2e-6,'no feasible defensive endpoint under unchanged stock target')
    numerical_endpoint=False
    if binding:
        if ref_risk>budget:
            gold=0.;numerical_endpoint=True
        else:
            lo,hi=0.,gold
            for _ in range(60):
                mid=(lo+hi)/2
                if risk(mid)<=budget:lo=mid
                else:hi=mid
            gold=lo
    w=np.array([equity,1-equity-gold,gold]);value=risk(gold)
    require(w.min()>=0 and abs(w.sum()-1)<1e-12 and (not controlled or value<=budget+2e-6),'upper target certificate')
    return dict(base=base.tolist(),reference=reference.tolist(),reference_cvar=ref_risk,budget=float(budget),
                weights=w.tolist(),cash=0.,cvar=value,base_cvar=base_risk,binding=binding,
                numerical_endpoint=numerical_endpoint,objective=float(((w-base)**2).sum()))


def target(inputs,day,state,snapshot,arm,cfg,initial=False):
    controlled=arm=='C1' or cfg['lower_cvar_in_N0']
    stock,r=lower(inputs,day,state,snapshot,initial=initial,controlled=controlled)
    allocation=upper(r,snapshot['probabilities'],snapshot['equity'],stock['budget'],arm=='C1')
    return dict(lower=stock,upper=allocation,returns=r.tolist())


def expanded(t):
    a=t['upper']
    return {**{c:v*a['weights'][0] for c,v in t['lower']['relative'].items()},
            '511010.SH':a['weights'][1],'518880.SH':a['weights'][2]}
