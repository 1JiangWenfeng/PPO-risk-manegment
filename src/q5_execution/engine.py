"""费用一致的订单投影与连续/整手执行，风险在费用后净值上验收。"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

TOL = 2e-6


def vector(x, dtype=float):
    a = np.array(x, dtype=dtype, copy=True)
    if a.ndim != 1 or not len(a) or (dtype is not bool and not np.isfinite(a).all()):
        raise ValueError('invalid vector')
    a.setflags(write=False)
    return a


def weighted_cvar(losses, probabilities, alpha=.95):
    x, p = vector(losses), vector(probabilities)
    if x.shape != p.shape or np.any(p<0) or not np.isclose(p.sum(),1.,atol=1e-12,rtol=0.) or not 0<alpha<1:
        raise ValueError('invalid CVaR distribution')
    order = np.argsort(x)[::-1]
    mass = np.diff(np.minimum(np.r_[0.,np.cumsum(p[order])],1-alpha))
    return float(mass @ x[order]/(1-alpha))


@dataclass(frozen=True)
class Book:
    session: int
    units: np.ndarray
    cash: float
    sellable: np.ndarray

    def __post_init__(self):
        q, s = vector(self.units), vector(self.sellable)
        if s.shape!=q.shape or np.any(q<0) or np.any(s<0) or np.any(s>q+1e-8) or not np.isfinite(self.cash) or self.cash<0:
            raise ValueError('invalid holdings/cash/sellable')
        object.__setattr__(self,'units',q)
        object.__setattr__(self,'sellable',s)

    def advance(self, session):
        if session<self.session:
            raise ValueError('session backwards')
        return self if session==self.session else Book(session,self.units,self.cash,self.units)

    def fingerprint(self):
        return hashlib.sha256(self.units.tobytes()+np.float64(self.cash).tobytes()).hexdigest()


@dataclass(frozen=True)
class Market:
    session: int
    prices: np.ndarray
    can_buy: np.ndarray
    can_sell: np.ndarray
    fees: np.ndarray
    lots: np.ndarray
    equity: np.ndarray
    t_plus_one: np.ndarray

    def __post_init__(self):
        for name in ('prices','can_buy','can_sell','fees','lots','equity','t_plus_one'):
            raw=getattr(self,name)
            boolean=name in ('can_buy','can_sell','equity','t_plus_one')
            if boolean and np.asarray(raw).dtype!=bool:
                raise ValueError('masks must be bool')
            object.__setattr__(self,name,vector(raw,bool if boolean else float))
        if any(getattr(self,k).shape!=self.prices.shape for k in ('can_buy','can_sell','fees','lots','equity','t_plus_one')):
            raise ValueError('market axes differ')
        if np.any(self.prices<=0) or np.any(self.fees<0) or np.any(self.fees>=.5) or np.any(self.lots<0):
            raise ValueError('invalid market values')


@dataclass(frozen=True)
class Risk:
    asof: int
    returns: np.ndarray
    probabilities: np.ndarray
    budget: float
    buffer: float = 0.
    alpha: float = .95

    def __post_init__(self):
        r=np.array(self.returns,dtype=float,copy=True)
        p=vector(self.probabilities)
        if r.ndim!=2 or len(r)!=len(p) or not r.shape[1] or not np.isfinite(r).all() or np.any(r < -1):
            raise ValueError('invalid risk scenarios')
        if not np.isfinite([self.budget,self.buffer]).all() or self.budget<0 or self.buffer<0 or self.buffer>self.budget:
            raise ValueError('invalid original budget/buffer')
        weighted_cvar(np.zeros(len(p)),p,self.alpha)
        r.setflags(write=False)
        object.__setattr__(self,'returns',r)
        object.__setattr__(self,'probabilities',p)

    def measure(self, weights):
        return weighted_cvar(-(self.returns @ weights),self.probabilities,self.alpha)


@dataclass(frozen=True)
class Plan:
    signal_session: int
    execution_session: int
    origin: str
    units: np.ndarray
    orders: np.ndarray
    weights: np.ndarray
    predicted_nav: float
    predicted_fee: float
    predicted_risk: float | None
    risk_contract: Risk | None
    status: str
    minimum_feasible_risk: float | None
    initial: bool
    turnover_cap: float
    equity_cap: float
    single_cap: float
    reason: str


@dataclass(frozen=True)
class Fill:
    book: Book
    nav: float
    fee: float
    weights: np.ndarray
    risk: float | None
    status: str
    unfilled_buy: float
    unfilled_sell: float
    buy_value: float
    sell_value: float
    accounting_error: float


def _round(q, lots, *, full=None):
    out=np.array(q,copy=True)
    discrete=lots>0
    out[discrete]=np.floor((out[discrete]+1e-9)/lots[discrete])*lots[discrete]
    if full is not None:
        # 完全退出可卖零股；非整手资产lot=0。
        all_out=np.abs(q-full)<=1e-8
        out[all_out]=full[all_out]
    return out


def _fill(book, orders, market, risk, cap, initial):
    if len(book.units)!=len(market.prices):
        raise ValueError('asset axes differ')
    current=book.advance(market.session)
    prices=market.prices
    pre_nav=float(book.cash+book.units @ prices)
    if pre_nav<=0:
        raise ValueError('nonpositive NAV')
    requested_sell=np.maximum(-orders,0.)
    sell=np.minimum(requested_sell,current.sellable)
    sell=np.where(market.can_sell,sell,0.)
    sell=_round(sell,market.lots,full=current.units)
    limit=np.inf if initial else cap*pre_nav
    notional=float(sell @ prices)
    if notional>limit:
        sell=_round(sell*(limit/notional),market.lots)
    sell_value=float(sell @ prices)
    available=book.cash+float((sell*prices*(1-market.fees)).sum())
    requested_buy=np.maximum(orders,0.)
    buy=np.where(market.can_buy,requested_buy,0.)
    buy=_round(buy,market.lots)
    wanted=float((buy*prices*(1+market.fees)).sum())
    gross=float(buy @ prices)
    sell_fee=float((sell*prices*market.fees).sum())
    buy_fee=float((buy*prices*market.fees).sum())
    # 半边总换手包含现金变化：买入侧还须容纳一半交易费用。
    # 卖出已限制在limit内，另一侧不等式自动成立。
    buy_limit=max(0.,limit-.5*sell_fee)
    scale=min(1.,available/wanted if wanted else 1.,
              buy_limit/(gross+.5*buy_fee) if gross else 1.)
    buy=_round(buy*max(scale,0.),market.lots)
    buy_value=float(buy @ prices)
    fee=float(((buy+sell)*prices*market.fees).sum())
    cash=book.cash+sell_value-buy_value-fee
    if cash < -max(1e-8,1e-12*pre_nav):
        raise ValueError('cash overdraft')
    cash=max(cash,0.)
    units=book.units+buy-sell
    # 卖出绝不超过期初可售；当日新买股票不进入可售库存。
    sellable=current.sellable-sell+np.where(market.t_plus_one,0.,buy)
    result=Book(market.session,units,cash,np.maximum(sellable,0.))
    nav=float(cash+units @ prices)
    weights=units*prices/nav
    cv=risk.measure(weights) if risk else None
    error=nav+fee-pre_nav
    if abs(error)>max(1e-7,pre_nav*1e-10):
        raise ValueError('self financing identity failed')
    return Fill(result,nav,fee,vector(weights),cv,
                'passed' if risk is None or cv<=risk.budget+TOL else 'breach',
                float((requested_buy-buy) @ prices),float((requested_sell-sell) @ prices),
                buy_value,sell_value,float(error))


def execute(book, plan, observed):
    if book.fingerprint()!=plan.origin:
        raise ValueError('stale order: holdings/cash已变化')
    if observed.session!=plan.execution_session or observed.session<=plan.signal_session:
        raise ValueError('execution must be at a later 后续 scheduled session')
    if plan.status=='constraints_infeasible':
        raise ValueError('structurally infeasible plan cannot be submitted')
    return _fill(book,plan.orders,observed,plan.risk_contract,plan.turnover_cap,plan.initial)


class _Rows:
    def __init__(self, n):
        self.n=n
        self.rows=[]
        self.bounds=[]

    def add(self, values, rhs):
        self.rows.append(values)
        self.bounds.append(rhs)

    def matrix(self):
        ii,jj,v=[],[],[]
        for i,row in enumerate(self.rows):
            for j,x in row.items():
                if x:
                    ii.append(i);jj.append(j);v.append(x)
        return sparse.csr_matrix((v,(ii,jj)),shape=(len(self.rows),self.n))


def plan_orders(book, known, desired_weights, risk, equity_cap, single_cap, execution_session,
                *, initial=False, turnover_cap=.5, trade_penalty=.0001):
    """独立执行投影LP：跟踪上游冻结目标；不重新训练/替换Alpha。"""
    if known.session!=book.session or (risk is not None and risk.asof>book.session):
        raise ValueError('future information / 信息时点不一致')
    if execution_session<=book.session:
        raise ValueError('orders require later 后续 execution')
    q=vector(desired_weights)
    n=len(q)
    if q.shape!=book.units.shape or q.shape!=known.prices.shape or np.any(q<0) or q.sum()>1+1e-10:
        raise ValueError('invalid target axis/weights')
    if not 0<=equity_cap<=1 or not 0<single_cap<=1 or not 0<turnover_cap<=1 or not np.isfinite(trade_penalty) or trade_penalty<=0:
        raise ValueError('invalid caps/penalty')
    if risk is not None and risk.returns.shape[1]!=n:
        raise ValueError('risk asset axes differ')
    nav=float(book.cash+book.units @ known.prices)
    if nav<=0:
        raise ValueError('nonpositive NAV')
    h=book.units*known.prices/nav
    available=book.advance(execution_session).sellable*known.prices/nav
    # x持仓金额, b买金额, s卖金额, tracking, fee, cash, cash-change, eta, u。
    f,k,d,eta=4*n,4*n+1,4*n+2,4*n+3
    S=0 if risk is None else len(risk.probabilities)
    count=4*n+4+S
    eq,ub=_Rows(count),_Rows(count)
    bounds=[(0.,None)]*count
    bounds[f]=(0.,.5)
    bounds[eta]=(None,None) if risk else (0.,0.)
    for i in range(n):
        eq.add({i:1,n+i:-1,2*n+i:1},h[i])
        bounds[n+i]=(0.,None if known.can_buy[i] else 0.)
        bounds[2*n+i]=(0.,float(available[i]) if known.can_sell[i] else 0.)
        ub.add({i:1,f:q[i],3*n+i:-1},q[i])
        ub.add({i:-1,f:-q[i],3*n+i:-1},-q[i])
        if known.equity[i]:
            ub.add({i:1,f:single_cap},single_cap)
    eq.add({f:1,**{n+i:-float(known.fees[i]) for i in range(n)},
            **{2*n+i:-float(known.fees[i]) for i in range(n)}},0.)
    eq.add({k:1,f:1,**{n+i:1 for i in range(n)},**{2*n+i:-1 for i in range(n)}},book.cash/nav)
    ub.add({**{i:1 for i in np.flatnonzero(known.equity)},f:equity_cap},equity_cap)
    if not initial:
        ub.add({k:1,d:-1},book.cash/nav)
        ub.add({k:-1,d:-1},-book.cash/nav)
        ub.add({d:1,**{n+i:1 for i in range(n)},**{2*n+i:1 for i in range(n)}},2*turnover_cap)
    if risk:
        for s,row in enumerate(risk.returns):
            ub.add({**{i:-float(v) for i,v in enumerate(row)},eta:-1,eta+1+s:-1},0.)
    objective=np.zeros(count)
    objective[3*n:4*n]=1.
    objective[n:3*n]=trade_penalty
    objective[f]=.001
    Aeq,beq=eq.matrix(),np.array(eq.bounds)
    base,rhs=ub.matrix(),np.array(ub.bounds)

    def solve(bound):
        matrix, limits=base,rhs
        if risk is not None and bound is not None:
            tail=sparse.csr_matrix((np.r_[bound,1.,risk.probabilities/(1-risk.alpha)],
                (np.zeros(S+2,dtype=int),np.r_[f,eta,np.arange(eta+1,count)])),shape=(1,count))
            matrix=sparse.vstack((base,tail),format='csr')
            limits=np.r_[rhs,bound]
        return linprog(objective,A_ub=matrix,b_ub=limits,A_eq=Aeq,b_eq=beq,bounds=bounds,
                       method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})

    limit=None if risk is None else risk.budget-risk.buffer
    result=solve(limit)
    status,reason,minimum='feasible','projected_with_costs',None
    if not result.success:
        if result.status!=2:
            raise RuntimeError('LP solver failure: '+result.message)
        structural=solve(None)
        if not structural.success:
            units=book.units.copy()
            pred=_fill(book,np.zeros(n),replace(known,session=execution_session),risk,turnover_cap,initial)
            return Plan(book.session,execution_session,book.fingerprint(),vector(units),vector(np.zeros(n)),pred.weights,
                        pred.nav,pred.fee,pred.risk,risk,'constraints_infeasible',None,initial,
                        turnover_cap,equity_cap,single_cap,'frozen_inventory_or_caps_conflict')
        # 不抬高原预算；以可达风险二分给出明确的risk_infeasible诊断。
        radius=max(1e-8,float(np.max(np.abs(risk.returns))))
        lo,hi=-radius,radius
        result=solve(hi)
        if not result.success:
            raise RuntimeError('minimum-risk bracket failed')
        for _ in range(30):
            mid=(lo+hi)/2
            candidate=solve(mid)
            if candidate.success:
                hi,result=mid,candidate
            elif candidate.status==2:
                lo=mid
            else:
                raise RuntimeError('minimum-risk solver failure')
        minimum=hi
        status,reason='risk_infeasible','budget_preserved_minimum_risk_candidate'
    if np.max(np.minimum(result.x[n:2*n],result.x[2*n:3*n]))>1e-7:
        raise RuntimeError('simultaneous buy and sell rejected')
    raw_orders=(result.x[n:2*n]-result.x[2*n:3*n])*nav/known.prices
    buy=_round(np.maximum(raw_orders,0.),known.lots)
    sell=_round(np.minimum(np.maximum(-raw_orders,0.),book.units),known.lots,full=book.units)
    orders=buy-sell
    pred=_fill(book,orders,replace(known,session=execution_session),risk,turnover_cap,initial)
    # 以执行后的实际费用/舍入重新验收，不把LP可行直接当成交可行。
    violations=[]
    if risk and pred.risk>limit+TOL:
        violations.append('risk')
    if pred.weights[known.equity].sum()>equity_cap+TOL:
        violations.append('equity_cap')
    if np.any(pred.weights[known.equity]>single_cap+TOL):
        violations.append('single_cap')
    if status=='feasible' and violations:
        status,reason='rounding_or_execution_breach',','.join(violations)
    return Plan(book.session,execution_session,book.fingerprint(),vector(pred.book.units),vector(orders),pred.weights,
                pred.nav,pred.fee,pred.risk,risk,status,minimum,initial,turnover_cap,equity_cap,single_cap,reason)
