"""B6: maximize feasible common equity scaling; all released weight to bonds."""
from decimal import Decimal
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
from .cvar_only import CvarOnlyTargets
from .risk_policy import decimal_weights
from .risk_overlay import tail_loss


def radial_projection(R, base, bond_index, equity_mask, lower, upper, groups,
                      budget, alpha=.95, tolerance=1e-6):
    """LP in scalar s, VaR eta, excess z; no monotonicity assumption."""
    R=np.asarray(R,dtype=float); base=np.asarray(base,dtype=float)
    eq=np.asarray(equity_mask,dtype=float); lo=np.asarray(lower,dtype=float); hi=np.asarray(upper,dtype=float)
    m,n=R.shape
    if (m<1 or any(len(v)!=n for v in [base,eq,lo,hi]) or not 0<=bond_index<n
        or not all(np.isfinite(v).all() for v in [R,base,eq,lo,hi])
        or not np.isfinite(budget) or budget<=0 or not 0<alpha<1
        or np.any(base<0) or abs(base.sum()-1)>1e-10 or np.any(lo<0)
        or np.any(hi<lo) or not np.isin(eq,[0,1]).all() or eq[bond_index]):
        raise ValueError('invalid radial projection contract')
    a=base*eq; E=float(a.sum()); a[bond_index]=-E
    b=base-a
    def residual(w):
        return max(abs(w.sum()-1),float(np.max(lo-w)),float(np.max(w-hi)),
                   float(eq@w-E),tail_loss(-R@w,alpha)-budget,
                   max((float(w[idx].sum()-.5) for idx in groups.values()),default=0))
    if residual(base)<=tolerance:
        return base.copy(), dict(scale=1.,identity=True,solver_status='identity_feasible',max_residual=residual(base))
    # -R(b+a*s)-eta-z <= 0; eta+mean(z)/(1-alpha) <= budget.
    mat=sparse.hstack([sparse.csr_matrix((-R@a)[:,None]),-np.ones((m,1)),-sparse.eye(m)],format='csr')
    risk=sparse.csr_matrix(np.r_[0.,1.,np.full(m,1/(m*(1-alpha)))][None,:])
    coefficients=list(a)+list(-a)
    bounds=list(hi-b)+list(b-lo)
    for idx in groups.values():
        coefficients.append(float(a[idx].sum())); bounds.append(.5-float(b[idx].sum()))
    limits=sparse.hstack([np.asarray(coefficients)[:,None],sparse.csr_matrix((len(coefficients),m+1))],format='csr')
    A=sparse.vstack([mat,risk,limits],format='csr'); rhs=np.r_[R@b,budget,bounds]
    fit=linprog(np.r_[-1.,np.zeros(m+1)],A_ub=A,b_ub=rhs,
                bounds=[(0.,1.),(None,None)]+[(0.,None)]*m,method='highs')
    if not fit.success:
        raise ValueError('radial_projection_infeasible: '+fit.message)
    s=float(fit.x[0]); w=b+a*s
    if residual(w)>tolerance:
        raise ValueError('independent_radial_residual')
    return w,dict(scale=s,identity=False,solver_status='optimal',max_residual=residual(w))


class RadialTargets(CvarOnlyTargets):
    def __init__(self,base,cfg,history,treasury,budgets,days,schedule,market,initial,cost,step,next_date,account_id):
        if cfg['arm']!='B6': raise ValueError('B6 contract required')
        super().__init__(base,dict(cfg,arm='B5'),history,treasury,budgets,days,schedule,market,
                         initial,cost,step,next_date,account_id)
        self.cfg,self.arm=cfg,'B6'

    def decide(self,day,current,positions,nav):
        cfg=self.cfg; base=self.base[day]
        weights={c:float(w) for c,w in base.items() if w>0}
        codes=sorted(set(weights)|{self.treasury}|{c for c,w in current.items() if c!='__cash__' and w>0})
        R,dates=self.history.joint(codes,day,cfg['risk_window'],cfg['min_joint_scenarios'])
        if max(dates)>day: raise ValueError('future scenario forbidden')
        codes+=['__cash__']; R=np.column_stack([R,np.zeros(len(R))])
        target=np.array([weights.get(c,0.) for c in codes]); target[-1]=float(1-sum(base.values(),Decimal(0)))
        actual=np.array([current.get(c,0.) for c in codes]); lo,hi=np.zeros(len(codes)),np.ones(len(codes))
        group_map={p['ts_code']:p['group_id'] for p in positions if p['asset_type']=='equity'}
        for c in weights:
            if c!=self.treasury:
                group=self.market.get(day,{}).get(c,{}).get('group_id')
                if not group: raise ValueError('selected equity group missing')
                group_map[c]=group
        for i,c in enumerate(codes[:-1]):
            quote=self.market.get(day,{}).get(c,{})
            if not (quote.get('observed') and quote.get('valid') and quote.get('tradable')):
                lo[i]=hi[i]=actual[i]
        for p in positions:
            i=codes.index(p['ts_code'])
            locked=max(0.,float(p['units'])-float(p['sellable']))*float(p['price'])/nav
            lo[i]=max(lo[i],locked)
        for i,c in enumerate(codes[:-1]):
            if c not in weights and c!=self.treasury:
                hi[i]=lo[i]  # Nonselected frozen holdings may make radial targets infeasible.
        groups={}
        for i,c in enumerate(codes):
            if c in group_map: groups.setdefault(group_map[c],[]).append(i)
        eq=np.array([int(c in group_map) for c in codes]); equity=float(eq@target)
        budget=self.budgets[self.execution[day].year]; bond_index=codes.index(self.treasury)
        w,detail=radial_projection(R,target,bond_index,eq,lo,hi,groups,budget,cfg['alpha'],cfg['tolerance'])
        if detail['identity']:
            stored=dict(base)
        else:
            stored=decimal_weights(dict(zip(codes,w)))
        serialized=np.array([float(stored.get(c,0)) for c in codes]); serialized[-1]=float(1-sum(stored.values(),Decimal(0)))
        residual=max(abs(serialized.sum()-1),float(np.max(lo-serialized)),float(np.max(serialized-hi)),
            float(eq@serialized-equity),tail_loss(-R@serialized,cfg['alpha'])-budget,
            max((float(serialized[idx].sum()-.5) for idx in groups.values()),default=0))
        if residual>cfg['tolerance']: raise ValueError('serialized_radial_violation')
        if np.max(np.abs(serialized-w))>1e-12: raise ValueError('radial_serialization_drift')
        self.risks[day]=dict(codes=codes,returns=R,dates=dates,budget=budget,target=serialized,actual=actual,
            lower=lo,upper=hi,equity_mask=eq.tolist(),equity_cap=equity,groups=groups)
        detail.update(base_cvar=tail_loss(-R@target,cfg['alpha']),cvar=tail_loss(-R@serialized,cfg['alpha']),
            budget=budget,max_residual=residual,scenarios=len(R),equity_cap=equity,
            selected_codes=sorted(c for c in weights if c!=self.treasury),
            target_distance=float(np.abs(serialized-target).sum()))
        return dict(zip(codes,w)),detail
