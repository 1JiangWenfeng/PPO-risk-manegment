"""Predeclared category preferences using only the supplied past scenarios."""
import numpy as np

def weighted_covariance(returns, probabilities):
    r,p=np.asarray(returns,float),np.asarray(probabilities,float)
    if r.ndim!=2 or r.shape[1]!=3 or p.shape!=(len(r),) or not np.isfinite(r).all() or not np.isfinite(p).all() or np.any(p<0) or abs(p.sum()-1)>1e-12:
        raise ValueError('invalid historical category scenarios')
    centered=r-p@r
    cov=centered.T@(p[:,None]*centered)
    if np.any(np.diag(cov)<=0):raise ValueError('zero historical risky-asset variance')
    return cov

def equal_risk_weights(cov):
    cov=np.asarray(cov,float)
    if cov.shape!=(3,3) or not np.isfinite(cov).all() or not np.allclose(cov,cov.T) or np.min(np.linalg.eigvalsh(cov))<-1e-12 or np.any(np.diag(cov)<=0):
        raise ValueError('invalid covariance')
    # Scale normalization does not alter ERC weights. Tiny diagonal ridge is
    # numerical only and is fixed ex ante, not tuned using backtest outcomes.
    matrix=cov/np.trace(cov)+np.eye(3)*1e-10
    x=1/np.sqrt(np.diag(matrix));budget=np.ones(3)/3
    def objective(v):return .5*v@matrix@v-budget@np.log(v)
    for _ in range(100):
        gradient=matrix@x-budget/x
        if np.max(np.abs(x*(matrix@x)-budget))<1e-11:break
        direction=np.linalg.solve(matrix+np.diag(budget/x**2),gradient)
        step=1.
        while np.any(x-step*direction<=0) or objective(x-step*direction)>objective(x)-1e-4*step*(gradient@direction):
            step*=.5
            if step<1e-14:raise RuntimeError('ERC line search failed')
        x-=step*direction
    w=x/x.sum();contributions=w*(matrix@w)/(w@matrix@w)
    if np.max(np.abs(contributions-budget))>1e-7:raise RuntimeError('ERC not certified')
    return w,contributions

def rule_preference(kind,returns,probabilities):
    if kind=='fixed25':return np.full(4,.25),dict(method=kind)
    cov=weighted_covariance(returns,probabilities)
    if kind=='inverse_vol':
        w=1/np.sqrt(np.diag(cov));w/=w.sum()
    elif kind=='risk_parity':w,_=equal_risk_weights(cov)
    else:raise ValueError('unknown rule')
    rc=w*(cov@w)/(w@cov@w)
    if kind=='risk_parity' and np.max(np.abs(rc-1/3))>1e-5:raise RuntimeError('raw covariance ERC residual too large')
    return np.r_[.75*w,.25],dict(method=kind,covariance=cov.tolist(),risky_weights=w.tolist(),risk_contribution_shares=rc.tolist(),cash_preference=.25)
