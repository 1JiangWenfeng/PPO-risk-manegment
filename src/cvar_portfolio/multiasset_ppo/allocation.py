"""Unified bucket allocation with lexicographic preferences and asset-level audit.

The HMM equity is used only for the exogenous reference budget. Cash, bond,
gold and all stock buckets share one problem; no defensive holdings folding.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, linprog, minimize

TOL = 2e-6
OPTIMALITY_TOL = 1e-7
ALPHA = .95
TURNOVER_CAP = .5


class AllocationError(RuntimeError):
    """An allocation cannot be certified; callers must stop, not silently hold."""


def weighted_cvar(losses, probabilities):
    """Independent discrete tail integration, including fractional boundary mass."""
    losses, p = np.asarray(losses, float), np.asarray(probabilities, float)
    if (losses.ndim != 1 or losses.shape != p.shape or not np.isfinite(losses).all()
            or not np.isfinite(p).all() or np.any(p < 0)
            or abs(p.sum()-1) > 1e-12):
        raise ValueError('Invalid CVaR inputs')
    order = np.argsort(-losses, kind='stable')
    mass = np.diff(np.minimum(np.r_[0., np.cumsum(p[order])], 1-ALPHA))
    return float(mass @ losses[order] / (1-ALPHA))


def _profile(q, ranks, previous, cap, bond, retain_old_bonds=False):
    n = len(q)
    selected = np.flatnonzero(q > 0)
    selected = selected[np.argsort(-ranks[selected], kind='stable')]
    groups = list(np.array_split(selected, min(5, len(selected))))
    old = np.flatnonzero((q == 0) & (previous[:n] > 0))
    if len(old):
        groups.append(old)
    groups.append(n + np.flatnonzero(bond > 0))
    old_bonds = n + np.flatnonzero((bond == 0) & (previous[n:n+len(bond)] > 0))
    if retain_old_bonds and len(old_bonds):
        groups.append(old_bonds)
    groups.extend(np.array([i]) for i in range(n + len(bond), n + len(bond) + 2))
    profile = np.zeros((len(previous), len(groups)))
    limits = np.ones(len(groups))
    for j, ids in enumerate(groups):
        if n <= ids[0] < n + len(bond):
            raw = bond[ids - n] if bond[ids[0]-n] > 0 else previous[ids]
            if bond[ids[0]-n] == 0:
                limits[j] = min(1., raw.sum())
        elif ids[0] >= n:
            raw = np.ones(1)
        else:
            raw = q[ids] if q[ids[0]] > 0 else previous[ids]
        profile[ids, j] = raw / raw.sum()
        if ids[0] < n:
            limits[j] = min(1., cap / profile[ids, j].max())
            if q[ids[0]] == 0:
                limits[j] = min(limits[j], raw.sum())
    return profile, limits, groups


def _qp(P, c, A, b, E, f):
    """Two finite numerical attempts. Infeasibility here never relaxes constraints."""
    import clarabel
    matrix = sparse.vstack((E, A), format='csc')
    rhs = np.r_[f, b]
    statuses = []
    for attempt in range(2):
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 200 if attempt == 0 else 400
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-9
        if attempt:
            settings.equilibrate_enable = False
        try:
            solver = clarabel.DefaultSolver(sparse.triu(P, format='csc'), c, matrix, rhs,
                [clarabel.ZeroConeT(E.shape[0]), clarabel.NonnegativeConeT(A.shape[0])], settings)
            result = solver.solve()
            info = solver.get_info()
            status = str(result.status)
            x = np.asarray(result.x, float)
            precision = dict(status=status, gap_abs=float(info.gap_abs),
                gap_rel=float(info.gap_rel), r_dual=float(result.r_dual),
                r_prim=float(result.r_prim), primal_objective=float(result.obj_val),
                dual_objective=float(result.obj_val_dual))
            errors = [precision[k] for k in ('gap_abs', 'gap_rel', 'r_dual', 'r_prim')]
            statuses.append({k: (v if isinstance(v, str) or np.isfinite(v) else None)
                             for k, v in precision.items()})
            if (status in ('Solved', 'AlmostSolved') and np.isfinite(x).all()
                    and all(np.isfinite(v) and 0 <= v <= OPTIMALITY_TOL for v in errors)
                    and np.isfinite([result.obj_val, result.obj_val_dual]).all()
                    and np.max(A @ x-b, initial=0.) <= TOL
                    and np.max(np.abs(E @ x-f), initial=0.) <= TOL):
                return x, statuses
        except Exception as exc:
            statuses.append(dict(status=type(exc).__name__))
    raise AllocationError('Numerical QP failure (no relaxation): '+str(statuses))


def _lp(c, A, b, E, f):
    for attempt in range(2):
        try:
            result = linprog(c, A_ub=A, b_ub=b, A_eq=E, b_eq=f,
                             bounds=[(None, None)]*len(c), method='highs',
                             options={'presolve': not bool(attempt),
                                      'primal_feasibility_tolerance': 1e-9,
                                      'dual_feasibility_tolerance': 1e-9})
            if result.status == 2:
                return result
            if (result.status == 0 and result.success and np.isfinite(result.x).all()
                    and np.max(A @ result.x-b, initial=0.) <= TOL
                    and np.max(np.abs(E @ result.x-f), initial=0.) <= TOL):
                return result
        except Exception:
            pass
    raise AllocationError('Numerical feasibility failure (no relaxation)')


def _certified_small_qp(P, c, A, b, E, f, anchor, roundoff):
    """Independent small-QP recovery, certified by a linearized lower bound."""
    try:
        return _qp(P, c, A, b, E, f)
    except AllocationError as original:
        dense = P.toarray()
        bounds = b + roundoff
        constraints = [LinearConstraint(A, -np.inf, bounds), LinearConstraint(E, f, f)]
        lp = dict(A_ub=A, b_ub=bounds, A_eq=E, b_eq=f, bounds=[(None, None)]*len(c),
                  method='highs', options={'primal_feasibility_tolerance': 1e-10,
                                           'dual_feasibility_tolerance': 1e-10})
        start = anchor
        residual = gap = np.inf
        for attempt in range(2):
            if attempt:
                # A boundary iterate can make SLSQP report success or stall
                # outside its tolerance. Restart on the same feasible region.
                feasible = linprog(np.zeros_like(c), **lp)
                if not feasible.success:
                    break
                start = feasible.x
            x = minimize(lambda v: .5*v @ dense @ v + c @ v, start,
                         jac=lambda v: dense @ v + c, method='SLSQP',
                         constraints=constraints, options={'ftol': 1e-12, 'maxiter': 400}).x
            if not np.isfinite(x).all():
                continue
            residual = float(max(np.max(A @ x-b), np.max(np.abs(E @ x-f))))
            if residual > roundoff+1e-9:
                continue
            grad = dense @ x + c
            certificate = linprog(grad, **lp)
            raw_gap = float(grad @ x-certificate.fun) if certificate.success else np.inf
            if not np.isfinite(raw_gap) or abs(raw_gap) > OPTIMALITY_TOL:
                gap = raw_gap
                continue
            gap = max(0., raw_gap)
            value = float(.5*x @ dense @ x+c @ x)
            return x, [dict(status='CertifiedSLSQP', gap_abs=gap,
                            gap_rel=gap/max(1., abs(value)), r_prim=residual,
                            primal_objective=value, dual_objective=value-gap,
                            numerical_roundoff=roundoff, feasible_restart=bool(attempt))]
        raise AllocationError(f'Joint QP recovery not certified: residual={residual}, '
                              f'objective gap bound={gap}') from original


def _compact_qp(P, c, E, f, profile, limits, previous, returns, probabilities,
                turnover_cap, budget, controlled, *, anchor, roundoff):
    """Optimize bucket weights with exact supporting cuts for the two hard limits."""
    m = profile.shape[1]
    eye = np.eye(m)
    inequalities = [*eye, *(-eye)]
    upper = [*limits, *np.zeros(m)]
    # Scale the risk half-spaces the same way as the original VaR epigraph.
    loss_rows = -100. * (returns @ profile[:-1]) if controlled else None
    tolerance = roundoff+1e-9

    def check(x, *, seed=False):
        changes = profile @ x - previous
        direction = np.sign(changes)
        turnover = np.abs(changes).sum()/2
        if seed or turnover > turnover_cap+tolerance:
            inequalities.append(.5 * direction @ profile)
            upper.append(turnover_cap + .5 * float(direction @ previous))
        risk = 0.
        if controlled:
            loss = loss_rows @ x
            order = np.argsort(-loss, kind='stable')
            mass = np.diff(np.minimum(np.r_[0., np.cumsum(probabilities[order])],
                                      1-ALPHA))/(1-ALPHA)
            risk = float(mass @ loss[order])
            if seed or risk > 100.*budget+tolerance:
                inequalities.append(mass @ loss_rows[order])
                upper.append(100.*budget)
        return turnover <= turnover_cap+tolerance and (not controlled or
                                                       risk <= 100.*budget+tolerance)

    check(anchor, seed=True)
    start = anchor
    for iteration in range(1, 257):
        x, statuses = _certified_small_qp(P, c, sparse.csc_matrix(inequalities),
                                          np.asarray(upper), E, f, start, roundoff)
        if check(x):
            statuses[-1].update(formulation='bucket_supporting_cuts',
                                cut_iterations=iteration, constraint_count=len(upper))
            return x, statuses
        start = x
    raise AllocationError('Bucket supporting cuts did not certify the original limits')


def allocate(q, ranks, previous, scenarios, probabilities, equity_reference,
             single_cap, proposal, controlled, *, bond_weights=None, reference_bond=None,
             cvar_buffer=0., retain_old_bonds=False, allow_turnover_relaxation=True):
    """Return ``weights`` (N stocks, bond, gold, cash) and JSON certificate.

    Q5 weights must sum to one. Non-Q5 ranks may be missing; their objective
    coefficient is zero, matching the original stock score convention.
    A CVaR buffer reduces the solver's limit while retaining the reference
    budget in the decision certificate for post-trade evaluation.
    """
    q, ranks, previous, r, p, proposal = [np.asarray(v, float) for v in
        (q, ranks, previous, scenarios, probabilities, proposal)]
    n = len(q)
    bond = np.ones(1) if bond_weights is None else np.asarray(bond_weights, float)
    if (bond.ndim != 1 or not bond.size or not np.isfinite(bond).all()
            or np.any(bond < 0) or abs(bond.sum() - 1.) > 1e-10):
        raise ValueError('invalid fixed bond basket')
    nb = len(bond)
    if (q.shape != (n,) or n == 0 or ranks.shape != (n,)
            or previous.shape != (n+nb+2,) or r.shape != (252, n+nb+1)
            or p.shape != (252,) or proposal.shape != (4,)
            or any(not np.isfinite(v).all() for v in (q, previous, r, p, proposal))
            or not np.isfinite(ranks[q > 0]).all()
            or any(np.any(v < 0) for v in (q, previous, p, proposal))
            or any(abs(v.sum()-1) > 1e-10 for v in (q, previous, proposal))
            or abs(p.sum()-1) > 1e-12
            or not 0 <= equity_reference <= 1 or not 0 < single_cap <= 1
            or not isinstance(controlled, (bool, np.bool_))):
        raise ValueError('Invalid unified allocation inputs')
    reference = np.r_[equity_reference*q, (1-equity_reference)*bond, 0., 0.]
    if not np.isfinite(cvar_buffer) or cvar_buffer < 0 or (cvar_buffer and not controlled):
        raise ValueError('invalid CVaR buffer')
    if reference_bond is None:
        if bond_weights is not None:
            raise ValueError('joint basket requires a common reference bond series')
        budget = weighted_cvar(-(r @ reference[:-1]), p)
    else:
        reference_bond = np.asarray(reference_bond, float)
        if reference_bond.shape != (252,) or not np.isfinite(reference_bond).all():
            raise ValueError('invalid common reference bond series')
        budget = weighted_cvar(-(r[:, :n] @ reference[:n] +
                                 (1-equity_reference)*reference_bond), p)
    optimization_budget = budget - cvar_buffer
    profile, limits, groups = _profile(q, ranks, previous, single_cap, bond, retain_old_bonds)
    # Securities outside the proposed baskets have zero target, so their
    # planned sale contributes a constant to the asset-level L1 turnover.
    fixed_turnover = float(previous[profile.sum(axis=1) == 0].sum()/2)
    m = profile.shape[1]
    # Bucket weights, one exact L1 epigraph per bucket, scaled VaR and excesses.
    total = 2*m + (253 if controlled else 0)
    rows, rhs = [], []
    def add(row, bound):
        rows.append(row)
        rhs.append(bound)
    for j in range(m):
        row = np.zeros(total); row[j] = -1; add(row, 0.)
        row = np.zeros(total); row[j] = 1; add(row, limits[j])
        ids = groups[j]; w = profile[ids, j]; prior = previous[ids]
        order = np.argsort(prior/w, kind='stable')
        w, prior = w[order], prior[order]
        slopes = -1 + 2*np.r_[0., np.cumsum(w)]
        offsets = prior.sum() - 2*np.r_[0., np.cumsum(prior)]
        for slope, offset in zip(slopes, offsets):
            row = np.zeros(total); row[j] = slope; row[m+j] = -1
            add(row, -offset)
    if controlled:
        reduced = r @ profile[:-1]
        for k in range(252):
            row = np.zeros(total); row[:m] = -100*reduced[k]
            row[2*m] = -1; row[2*m+1+k] = -1; add(row, 0.)
            row = np.zeros(total); row[2*m+1+k] = -1; add(row, 0.)
        row = np.zeros(total); row[2*m] = 1; row[2*m+1:] = p/(1-ALPHA)
        add(row, optimization_budget*100)
    A, b = sparse.csc_matrix(np.asarray(rows)), np.asarray(rhs)
    E = sparse.csc_matrix(np.r_[np.ones(m), np.zeros(total-m)][None, :])
    f = np.ones(1)
    turnover_row = np.r_[np.zeros(m), np.full(m, .5), np.zeros(total-2*m)]
    normal_A = sparse.vstack((A, turnover_row[None, :]), format='csc')
    feasibility = _lp(np.zeros(total), normal_A, np.r_[b, TURNOVER_CAP-fixed_turnover], E, f)
    relaxed = feasibility.status == 2
    minimum = None
    cap = TURNOVER_CAP
    if relaxed:
        minimum_result = _lp(turnover_row, A, b, E, f)
        if minimum_result.status == 2:
            raise AllocationError('Hard constraints infeasible even without turnover limit')
        minimum = float(turnover_row @ minimum_result.x) + fixed_turnover
        actual_min = float(np.abs(profile @ minimum_result.x[:m]-previous).sum()/2)
        if abs(actual_min-minimum) > TOL or minimum <= TURNOVER_CAP-TOL:
            raise AllocationError('Minimum turnover certificate inconsistent')
        if not allow_turnover_relaxation:
            raise AllocationError(f'Strict turnover cap infeasible: minimum={minimum:.12f}, cap={TURNOVER_CAP}')
        cap = max(TURNOVER_CAP, minimum) + 1e-9
    A, b = normal_A, np.r_[b, cap-fixed_turnover]
    category = np.zeros((4, total))
    category[0, :m] = profile[:n].sum(axis=0)
    category[1, :m] = profile[n:n+nb].sum(axis=0)
    category[2:, :m] = profile[n+nb:]
    stock = sparse.csc_matrix(profile[:n])
    stock_hessian = 200*(stock.T @ stock)
    signal = np.where((q > 0) & np.isfinite(ranks), ranks, 0.)
    stock_objective = -profile[:n].T @ signal
    if reference_bond is not None:
        categories = category[:, :m]
        C = sparse.csc_matrix(categories)
        arguments = (profile, limits, previous, r, p, cap, optimization_budget, controlled)
        x, statuses1 = _compact_qp(2*(C.T @ C), -2*categories.T @ proposal,
                                   E[:, :m], f, *arguments, anchor=feasibility.x[:m]
                                   if not relaxed else minimum_result.x[:m], roundoff=1e-8)
        preferred = categories @ x
        # The four category rows already imply the funds equality.
        x, statuses2 = _compact_qp(stock_hessian, stock_objective, C, preferred,
                                   *arguments, anchor=x, roundoff=3e-8)
    else:
        C = sparse.csc_matrix(category)
        x, statuses1 = _qp(2*(C.T @ C), -2*category.T @ proposal, A, b, E, f)
        preferred = category @ x
        E2 = sparse.vstack((E, C), format='csc')
        f2 = np.r_[f, preferred]
        P = sparse.block_diag((stock_hessian, sparse.csc_matrix((total-m, total-m))), format='csc')
        objective = np.r_[stock_objective, np.zeros(total-m)]
        x, statuses2 = _qp(P, objective, A, b, E2, f2)
    # Remove only solver roundoff; all economic constraints are rechecked below.
    buckets = np.maximum(x[:m], 0.)
    buckets /= buckets.sum()
    if retain_old_bonds:
        for j, ids in enumerate(groups):
            if n <= ids[0] < n+nb and bond[ids[0]-n] == 0:
                # Remove solver roundoff at the reduce-only boundary before orders.
                excess = max(0., buckets[j]-float(previous[ids].sum()))
                buckets[j] -= excess
                buckets[-1] += excess
    weights = profile @ buckets
    risk = weighted_cvar(-(r @ weights[:-1]), p)
    turnover = float(np.abs(weights-previous).sum()/2)
    classes = np.r_[weights[:n].sum(), weights[n:n+nb].sum(), weights[-2:]]
    residuals = dict(funds=abs(weights.sum()-1), nonnegative=max(0., -weights.min()),
        single_cap=max(0., float(weights[:n].max()-single_cap)),
        old_increase=max(0., float(np.max((weights[:n]-previous[:n])[q == 0], initial=0.))),
        turnover=max(0., turnover-cap), cvar=max(0., risk-optimization_budget) if controlled else 0.,
        preference_lock=float(np.max(np.abs(classes-preferred))))
    if max(residuals.values()) > TOL:
        raise AllocationError('Independent asset audit failed: '+str(residuals))
    old_bonds = n + np.flatnonzero(bond == 0)
    if retain_old_bonds and np.max(weights[old_bonds]-previous[old_bonds], initial=0.) > TOL:
        raise AllocationError('Retained bond target increased')
    certificate = dict(schema='multiasset-ppo-allocation-v1', controlled=bool(controlled),
        budget=budget, reference_weights=reference.tolist(), target_cvar=risk,
        target_turnover=turnover, turnover_cap=cap, turnover_relaxed=relaxed,
        minimum_turnover=minimum, turnover_relaxation=cap-TURNOVER_CAP,
        feasibility_status='HiGHS infeasible' if relaxed else 'HiGHS optimal',
        proposal=proposal.tolist(), preferred_categories=preferred.tolist(),
        category_weights=classes.tolist(), bucket_weights=buckets.tolist(),
        groups=[ids.tolist() for ids in groups], single_cap=float(single_cap),
        preference_distance_squared=float(np.sum((classes-proposal)**2)),
        stock_objective=float(signal @ weights[:n]-100*(weights[:n] @ weights[:n])),
        solver_statuses=[[s['status'] for s in attempt] for attempt in (statuses1, statuses2)],
        solver_precision=[statuses1, statuses2], optimality_tolerance=OPTIMALITY_TOL,
        residuals={k: float(v) for k,v in residuals.items()})
    if cvar_buffer:
        certificate.update(optimization_budget=float(optimization_budget), cvar_buffer=float(cvar_buffer))
    if retain_old_bonds:
        selected_bonds = n + np.flatnonzero(bond > 0)
        certificate.update(bond_transition='old_holdings_reduce_only',
            selected_bond_weight=float(weights[selected_bonds].sum()),
            retained_bond_weight=float(weights[old_bonds].sum()),
            old_bond_indices=old_bonds.tolist(),
            old_bond_previous_weights=previous[old_bonds].tolist())
    if reference_bond is not None:
        certificate['budget_reference_bond'] = '511010.SH'
        certificate['reference_weights'] = np.r_[reference[:n], 1-equity_reference, 0., 0.].tolist()
        certificate['fixed_turnover_from_exclusions'] = fixed_turnover
    return dict(weights=weights.tolist(), certificate=certificate)
