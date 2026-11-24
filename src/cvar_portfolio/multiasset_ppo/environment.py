"""Weekly policy decisions with daily individual-security research accounting."""
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from cvar_portfolio.q5_multiasset.contracts import AccountState
from cvar_portfolio.q5_multiasset.execution import execute_order, mark_weights
from cvar_portfolio.q5_multiasset.risk import weighted_cvar

EXECUTION = dict(cost_per_side=.0005, unit_step=1e-8)


def proposal_from_latent(z):
    x = np.r_[np.asarray(z, dtype=float), 0.]
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError('expected three finite raw Gaussian actions')
    y = np.exp(x-x.max())
    return y/y.sum()


def calendar(dates, begin, end, ready):
    dates = np.asarray(dates)
    days = np.flatnonzero((dates>=begin)&(dates<=end))
    if not len(days):
        raise ValueError('empty episode')
    weeks = pd.to_datetime(dates.astype(str)).to_period('W-SUN')
    signals = np.flatnonzero(weeks[:-1]!=weeks[1:])
    # The preceding year's last close can be a legal first signal for next-year execution.
    signals = signals[(signals+1>=days[0]) & (signals+1<=days[-1])]
    signals = np.array([i for i in signals if ready(int(i))], dtype=int)
    if not len(signals):
        raise ValueError('no complete causal weekly signal after warmup')
    return signals, int(days[-1])


class PortfolioEnv:
    def __init__(self, market, begin, end, controlled, *, record_dir=None):
        self.market, self.controlled = market, bool(controlled)
        self.signals, self.end = calendar(market.dates, begin, end, market.ready)
        self.record_dir = Path(record_dir) if record_dir else None
        self.reset_count = 0
        self._exogenous = {}

    def reset(self):
        self.k, self.day = 0, int(self.signals[0])
        self.state = AccountState(int(self.market.dates[self.day]), {}, 1_000_000., 1_000_000.)
        self.peak, self.mdd, self.current_dd = 1_000_000., 0., 0.
        self.total_fees, self.unfilled, self.last_relax = 0., 0., 0.
        self.last_proposal = self.last_target = np.array([0.,0.,0.,1.])
        self.daily, self.decisions = [], []
        self.reset_count += 1
        return self.observation()

    def actual_weights(self):
        codes = sorted(c for c,u in self.state.units.items() if u>0)
        nav, by_code = mark_weights(self.state, self.market.quotes(self.day,codes))
        w = np.zeros(self.market.n+3)
        for c,value in by_code.items():
            w[self.market.positions[c]] = value
        w[-1] = self.state.cash/nav
        return nav, w

    def snapshot(self, day, weights=None):
        m = self.market
        q, ranks = m.signal(day)
        r, probabilities = m.scenarios(day), m.probabilities(day)
        state = m.states.iloc[day]
        equity = float(state.hybrid_stock)
        reference = np.r_[equity*q,1-equity,0.]
        budget = weighted_cvar(-(r@reference),probabilities)
        risk = weighted_cvar(-(r@weights[:-1]), probabilities) if weights is not None else 0.
        return q, ranks, r, probabilities, equity, float(state.single_cap), budget, risk

    def exogenous(self):
        """Fixed observation feature definitions, no fitted full-history preprocessing."""
        if self.day in self._exogenous:
            return self._exogenous[self.day]
        m = self.market
        q,ranks=m.signal(self.day)
        cat,probabilities,equity,cap,budget=m.context(self.day)
        values, names = [], []
        for j, code in enumerate(getattr(m, 'category_names', ('Q5','511010','518880'))):
            for window in (5,20,60):
                values.append(float(np.prod(1+cat[-window:,j])-1))
                names.append(f'{code}_momentum_{window}')
            for window in (20,60):
                values.append(float(np.std(cat[-window:,j],ddof=1)*np.sqrt(252)))
                names.append(f'{code}_volatility_{window}')
            wealth=np.r_[1.,np.cumprod(1+cat[-60:,j])]
            values.append(float((1-wealth/np.maximum.accumulate(wealth)).max()))
            names.append(f'{code}_drawdown_60')
        for a,b in ((0,1),(0,2),(1,2)):
            ra,rb=cat[-60:,a],cat[-60:,b]
            denom=np.std(ra)*np.std(rb)
            values.append(float(np.mean((ra-ra.mean())*(rb-rb.mean()))/denom) if denom>0 else 0.)
            names.append(f'correlation_{a}_{b}_60')
        selected = q>0
        rank = ranks[selected]
        values.extend([float(selected.sum()/m.n),float(np.mean(rank)),float(np.std(rank))])
        names.extend(['q5_fraction','q5_rank_mean','q5_rank_std'])
        order = np.flatnonzero(selected)[np.argsort(-rank,kind='stable')]
        bucket_returns=m.scenarios(self.day,order)[:,:len(order)]
        offset=0
        for i,ids in enumerate(np.array_split(order,min(5,len(order)))):
            a=q[ids]/q[ids].sum()
            values.extend([float(ranks[ids]@a),float(np.std(bucket_returns[-60:,offset:offset+len(ids)]@a)*np.sqrt(252))])
            offset+=len(ids)
            names.extend([f'bucket_{i}_rank',f'bucket_{i}_volatility'])
        if len(order)<5:
            raise ValueError('too few Q5 stocks for agreed five-bucket state')
        amount=np.asarray(m.observation_amount(self.day, selected) if hasattr(m, 'observation_amount')
                          else m.raw['amt'][self.day,selected],float)
        finite=np.isfinite(amount)&(amount>0)
        values.extend([float(np.log1p(amount[finite]).mean()) if finite.any() else 0.,float(finite.mean())])
        names.extend(['q5_log_amount','q5_amount_valid_fraction'])
        values.extend([*map(float,m.probs[self.day]),equity,cap,budget])
        names.extend(['p_low','p_normal','p_stress','reference_equity','single_cap','budget'])
        value=np.asarray(values,dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError('nonfinite causal state features')
        self.exogenous_names=names
        self._exogenous[self.day]=value
        return value

    def observation(self):
        nav,w = self.actual_weights()
        category=np.r_[w[:self.market.n].sum(),w[-3:]]
        budget=self.market.context(self.day)[-1]
        risk=self.market.current_risk(self.day,w)
        account=np.r_[category,self.current_dd,self.mdd,risk,risk/(abs(budget)+1e-6),
                      category-self.last_target,self.unfilled,self.last_relax]
        self.account_names=['actual_stock','actual_bond','actual_gold','actual_cash',
                            'current_drawdown','maximum_drawdown','current_cvar','risk_budget_ratio',
                            'stock_target_deviation','bond_target_deviation','gold_target_deviation',
                            'cash_target_deviation','last_unfilled_fraction','last_turnover_relaxation']
        q,ranks=self.market.signal(self.day)
        selected=np.flatnonzero(q>0)
        ordered=selected[np.argsort(-ranks[selected],kind='stable')]
        buckets=[float(w[ids].sum()) for ids in np.array_split(ordered,5)]
        account=np.r_[account,buckets,float(w[:self.market.n][q==0].sum())]
        self.account_names.extend([f'actual_q5_bucket_{i}' for i in range(5)]+['actual_old_non_q5'])
        result=np.r_[self.exogenous(),account].astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('nonfinite account observation')
        return result

    def allocation(self, z, q, ranks, previous, scenarios, probabilities, equity, cap):
        from .allocation import allocate
        proposal = proposal_from_latent(z)
        target = allocate(q, ranks, previous, scenarios, probabilities, equity, cap, proposal, self.controlled)
        return proposal, target

    def step(self,z):
        if self.k>=len(self.signals):
            raise ValueError('episode already terminated')
        start_nav, previous=self.actual_weights()
        old_mdd=self.mdd
        q,ranks,r,probabilities,e,cap,budget,_=self.snapshot(self.day,previous)
        proposal,target=self.allocation(z,q,ranks,previous,r,probabilities,e,cap)
        weights=np.asarray(target['weights'],float)
        if weights.shape!=(self.market.n+3,):
            raise ValueError('allocator did not return full individual weights')
        expanded={c:float(w) for c,w in zip(self.market.codes,weights[:-1]) if w>0}
        codes=sorted(set(expanded)|set(self.state.units))
        order=freeze_request(self.state,expanded,self.market.quotes(self.day,codes),
                             int(self.market.dates[self.day+1]),float(weights[-1]),EXECUTION)
        stop=int(self.signals[self.k+1]) if self.k+1<len(self.signals) else self.end
        decision=dict(signal_date=int(self.market.dates[self.day]),latent=np.asarray(z).tolist(),
                      proposal=proposal.tolist(),target=target,initial_nav=start_nav,
                      order=asdict(order))
        unfilled_count=request_count=0
        fees=0.
        for day in range(self.day+1,stop+1):
            codes=sorted(set(self.state.units)|(set(order.delta) if order else set()))
            quotes=self.market.quotes(day,codes)
            buy,sell=self.market.flags(day,codes)
            prior=self.state
            result=execute_order(prior,order,quotes,buy,sell,int(self.market.dates[day]),EXECUTION)
            # Independent conservation identity using quantities rather than ledger totals.
            all_codes=set(prior.units)|set(result.state.units)
            cash_delta=math.fsum((result.state.units.get(c,0)-prior.units.get(c,0))*quotes[c] for c in all_codes)
            independent_fee=math.fsum(abs(result.state.units.get(c,0)-prior.units.get(c,0))*quotes[c]*.0005 for c in all_codes)
            if abs(result.state.cash-(prior.cash-cash_delta-independent_fee))>1e-6:
                raise ValueError('independent cash audit failed')
            if order:
                request_count=len(order.delta)
                unfilled_count=sum(abs(result.state.units.get(c,0)-prior.units.get(c,0)-v)>1e-7 for c,v in order.delta.items())
            self.state,self.day=result.state,day
            nav,w=self.actual_weights()
            fees+=independent_fee
            self.peak=max(self.peak,nav)
            self.current_dd=1-nav/self.peak
            self.mdd=max(self.mdd,self.current_dd)
            daily_budget=self.market.context(day)[-1]
            daily_risk=self.market.current_risk(day,w)
            self.daily.append(dict(date=int(self.market.dates[day]),nav=nav,cash=self.state.cash,
                                   fee=independent_fee,return_net=nav/prior.previous_nav-1,
                                   drawdown=self.current_dd,maximum_drawdown=self.mdd,
                                   current_cvar=daily_risk,budget=daily_budget,
                                   excess=max(0.,daily_risk-daily_budget),
                                   categories=np.r_[w[:self.market.n].sum(),w[-3:]].tolist()))
            if self.record_dir:
                self.record_dir.mkdir(parents=True,exist_ok=True)
                with (self.record_dir/f'episode-{self.reset_count:03}-ledger.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(**self.daily[-1],units=self.state.units,ledger=result.ledger,
                                           orders=list(result.orders),fills=list(result.fills)),allow_nan=False)+'\n')
            order=None
        self.unfilled=unfilled_count/request_count if request_count else 0.
        self.last_proposal=proposal
        self.last_target=np.r_[weights[:self.market.n].sum(),weights[-3:]]
        self.last_relax=float(target['certificate']['turnover_relaxation'])
        reward=math.log(nav/start_nav)-.5*(self.mdd-old_mdd)
        self.total_fees+=fees
        self.k+=1
        done=self.k==len(self.signals)
        decision.update(reward=reward,end_nav=nav,fees=fees,end_date=int(self.market.dates[self.day]))
        self.decisions.append(decision)
        if self.record_dir:
            with (self.record_dir/f'episode-{self.reset_count:03}-decisions.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(decision,allow_nan=False)+'\n')
        info=dict(signal_date=decision['signal_date'],end_date=decision['end_date'],nav=nav,
                  reward=reward,fees=fees,maximum_drawdown=self.mdd,steps=self.k,
                  target_cvar=float(target['certificate']['target_cvar']),budget=budget,
                  turnover_relaxation=self.last_relax)
        return self.observation(),reward,done,info


def metrics(daily):
    r=np.array([d['return_net'] for d in daily],float)
    if not len(r):
        raise ValueError('empty account')
    vol=float(r.std(ddof=1)*np.sqrt(252)) if len(r)>1 else 0.
    return dict(days=len(r),start=daily[0]['date'],end=daily[-1]['date'],
                annual_return=float(np.prod(1+r)**(252/len(r))-1),volatility=vol,
                sharpe=float(r.mean()*252/vol) if vol>0 else None,
                cvar95=weighted_cvar(-r,np.full(len(r),1/len(r))),
                maximum_drawdown=max(d['maximum_drawdown'] for d in daily),
                fees=sum(d['fee'] for d in daily),
                risk_breach_days=sum(d['excess']>2e-6 for d in daily),
                average_categories=np.mean([d['categories'] for d in daily],axis=0).tolist())
