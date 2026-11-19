"""Frozen-score risk overlays. No fitting, price loading or future lookups."""
import numpy as np
from scipy.optimize import linprog
from scipy import sparse


def tail_loss(losses, alpha=.95):
    """Fractional empirical upper tail, including the boundary observation."""
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    if not len(x) or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError('invalid losses/alpha')
    mass = len(x) * (1-alpha)
    full = int(np.floor(mass))
    return float((x[:full].sum() + (mass-full)*x[min(full, len(x)-1)]) / mass)


def buffered_groups(ranked, held, top_k=3, retain_rank=5):
    """ranked already passes the original eligibility and positive-momentum gate."""
    retained = [g for g in ranked[:retain_rank] if g in held][:top_k]
    return retained + [g for g in ranked if g not in retained][:top_k-len(retained)]


def volatility_budget(equity, relative_weights, returns, target=.10):
    values = np.asarray(returns, dtype=float)
    if len(values) != 60 or not np.isfinite(values).all():
        return 0., None
    sigma = float(np.std(values @ relative_weights, ddof=1)*np.sqrt(252))
    return min(equity, target/sigma) if sigma > 0 else equity, sigma


def project_cvar(returns, target, actual, lower, upper, equity_mask, equity_cap,
                 groups, budget, alpha=.95, penalty=.1, tolerance=1e-6):
    """LP in w, VaR, positive loss excess, target L1 and actual-weight L1.

    The final asset is cash with a zero scenario column. Bounds encode locks
    and sell-only old assets. All constraints are independently re-evaluated.
    """
    R = np.asarray(returns, dtype=float)
    t, p, lo, hi = [np.asarray(v, dtype=float) for v in (target, actual, lower, upper)]
    m, n = R.shape
    eq = np.asarray(equity_mask, dtype=float)
    if (m < 1 or n != len(t) or any(len(v) != n for v in (p, lo, hi, eq))
        or not all(np.isfinite(v).all() for v in (R, t, p, lo, hi, eq))
        or not np.isfinite(budget) or budget <= 0 or not 0 < alpha < 1
        or np.any(lo < 0) or np.any(hi < lo)):
        raise ValueError('invalid projection contract')
    # offsets: weights [0:n], eta[n], z[n+1:n+1+m], d and q each n.
    z0, d0, q0 = n+1, n+1+m, n+1+m+n
    size = q0+n
    rows, rhs = [], []
    def add(entries, bound):
        rows.append(entries); rhs.append(float(bound))
    for j in range(m):
        add(dict([(i, -R[j,i]) for i in range(n)] + [(n,-1), (z0+j,-1)]), 0)
    add(dict([(n,1)] + [(z0+j,1/(m*(1-alpha))) for j in range(m)]), budget)
    for i in range(n):
        add({i:1, d0+i:-1}, t[i]); add({i:-1, d0+i:-1}, -t[i])
        add({i:1, q0+i:-1}, p[i]); add({i:-1, q0+i:-1}, -p[i])
    add({i:v for i,v in enumerate(eq) if v}, equity_cap)
    for indices in groups.values():
        add({i:1 for i in indices}, .5)
    rr, cc, vv = [], [], []
    for j,row in enumerate(rows):
        for i,v in row.items():
            rr.append(j); cc.append(i); vv.append(v)
    matrix = sparse.csr_matrix((vv,(rr,cc)), shape=(len(rows),size))
    objective = np.zeros(size); objective[d0:q0] = 1; objective[q0:] = penalty
    equality = sparse.csr_matrix(([1.]*n, ([0]*n,list(range(n)))), shape=(1,size))
    bounds = list(zip(lo,hi)) + [(None,None)] + [(0,None)]*(m+2*n)
    fit = linprog(objective, A_ub=matrix, b_ub=rhs, A_eq=equality, b_eq=[1.],
                  bounds=bounds, method='highs')
    if not fit.success:
        raise ValueError('risk_projection_failed: '+fit.message)
    w = fit.x[:n]
    cvar = tail_loss(-R@w, alpha)
    residual = max(abs(w.sum()-1), float(np.max(lo-w)), float(np.max(w-hi)),
                   float(eq@w-equity_cap), cvar-budget,
                   max((float(w[ids].sum()-.5) for ids in groups.values()),default=0))
    if residual > tolerance:
        raise ValueError('independent_risk_residual: '+str(residual))
    # Only floating point negative noise may be clipped; caller rechecks serialized weights.
    return np.maximum(w,0), dict(cvar=cvar, budget=budget, max_residual=residual,
                                 objective=float(fit.fun), scenarios=m)
