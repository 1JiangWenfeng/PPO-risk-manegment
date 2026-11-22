"""Exact three-category QP assembly and bounded Clarabel solves with evidence."""
import numpy as np
from scipy import sparse
import clarabel

from .contracts import AllocationProblem, ResearchError
from .risk import weighted_cvar

TOL = 2e-6
CASH_TOL = 1e-8


def category_matrix(problem):
    return np.array([[c == kind for c in problem.classes]
                     for kind in ('stock', 'treasury', 'gold')], dtype=np.float64)


def validate_problem(problem):
    """Validate the economic mapping in addition to the shared shape contract."""
    if not isinstance(problem, AllocationProblem):
        raise ResearchError('DATA_ERROR', 'AllocationProblem required')
    try:
        # Recheck defensively: frozen dataclass dictionaries/arrays are not a trust boundary.
        AllocationProblem(**{k: getattr(problem, k) for k in problem.__dataclass_fields__})
        c = category_matrix(problem)
        if not np.isclose(problem.base.sum(), 1., atol=1e-10, rtol=0):
            raise ValueError('base must sum to one')
        if problem.scenarios.shape[0] != 252:
            raise ValueError('252 complete scenarios required')
        p = problem.probabilities
        if (p < .5/252-1e-12).any() or (p > 4/252+1e-12).any():
            raise ValueError('scenario probability floor/cap violated')
        for j, active in enumerate(problem.active_categories):
            column = problem.mapping[:, j]
            if np.any(column[c[j] == 0] != 0):
                raise ValueError('mapping crosses asset classes')
            if active and not np.isclose(column.sum(), 1., atol=1e-10, rtol=0):
                raise ValueError('active mapping column must sum to one')
            if not active and (column.any() or problem.base[j] != 0):
                raise ValueError('inactive category has mapping or base')
            if not active and np.any(problem.fixed[c[j] == 1] != 0):
                raise ValueError('holdings in inactive category')
    except (ValueError, TypeError, AttributeError) as error:
        raise ResearchError('DATA_ERROR', str(error)) from error


def assemble_qp(problem: AllocationProblem, phase: str, cash_bound=None) -> dict:
    """Ax+s=b, equality rows first; x=(v[3],cash[,eta,u[252]]).

    P is full symmetric CSC for independent reconstruction; Clarabel receives
    its upper triangle. Objective omits the known squared constant offset.
    """
    validate_problem(problem)
    if phase not in ('full', 'min_cash', 'deviation'):
        raise ResearchError('DATA_ERROR', 'unknown allocation phase')
    if phase == 'deviation' and (cash_bound is None or not np.isfinite(cash_bound)
                                or not 0 <= cash_bound <= 1+CASH_TOL):
        raise ResearchError('DATA_ERROR', 'deviation requires finite minimum-cash bound')
    m, f = problem.mapping, problem.fixed
    c = category_matrix(problem)
    n = 4 if problem.budget is None else 257
    P, q = np.zeros((n,n)), np.zeros(n)
    d, offset = c @ m, c @ f - problem.base
    if phase == 'min_cash':
        q[3] = 1.
    else:
        P[:3,:3] = 2 * d.T @ d
        q[:3] = 2 * d.T @ offset
    eq, eb, rows, bounds = [], [], [], []

    def add(coeff, rhs, equality=False):
        (eq if equality else rows).append(coeff)
        (eb if equality else bounds).append(float(rhs))

    row = np.zeros(n); row[:3] = m.sum(axis=0); row[3] = 1
    add(row, 1-f.sum(), True)
    if phase == 'full':
        row = np.zeros(n); row[3] = 1
        add(row, 0., True)
    for j, active in enumerate(problem.active_categories):
        if not active:
            row = np.zeros(n); row[j] = 1
            add(row, 0., True)
    for j in range(4):
        row = np.zeros(n); row[j] = -1
        add(row, 0.)
    if phase == 'deviation':
        row = np.zeros(n); row[3] = 1
        add(row, cash_bound)
    for i in range(len(f)):
        row = np.zeros(n); row[:3] = m[i]
        add(row, problem.upper[i]-f[i])
        add(-row, f[i]-problem.lower[i])
        if problem.classes[i] == 'stock':
            add(row.copy(), problem.single_cap-f[i])
    row = np.zeros(n); row[:3] = c[0] @ m
    add(row, problem.equity_cap-c[0] @ f)
    if problem.budget is not None:
        for s, returns in enumerate(problem.scenarios):
            row = np.zeros(n); row[:3] = -returns @ m
            row[4] = -1.; row[5+s] = -1.
            add(row, returns @ f)
            row = np.zeros(n); row[5+s] = -1.
            add(row, 0.)
        row = np.zeros(n); row[4] = 1.; row[5:] = problem.probabilities/.05
        add(row, problem.budget)
    return dict(P=sparse.csc_matrix(P, dtype=np.float64), q=q,
                A=sparse.csc_matrix(np.array(eq+rows), dtype=np.float64),
                b=np.asarray(eb+bounds, dtype=np.float64), equality_rows=len(eq),
                phase=phase, cash_bound=cash_bound, problem=problem,
                objective_constant=0. if phase == 'min_cash' else float(offset @ offset))


def farkas_evidence(A, b, z, equality_rows, tolerance=TOL):
    z = np.asarray(z, dtype=float)
    if z.shape != b.shape or not np.isfinite(z).all():
        return dict(verified=False, reason='invalid certificate shape/values')
    scale = float(np.linalg.norm(z))
    if not np.isfinite(scale) or scale == 0:
        return dict(verified=False, reason='zero/nonfinite certificate norm')
    normalized = z / scale
    stationarity = float(np.max(np.abs(A.T @ normalized), initial=0.))
    cone = float(max(0., -np.min(normalized[equality_rows:], initial=0.)))
    separation = float(b @ normalized)
    return dict(verified=bool(stationarity <= tolerance and cone <= tolerance
                              and separation < -tolerance), normalization=scale,
                stationarity=stationarity, cone_violation=cone, b_dot_z=separation,
                normalized_z=normalized.tolist(), tolerance=tolerance)


def verified_farkas(A, b, z, equality_rows, tolerance=TOL):
    return farkas_evidence(A, b, z, equality_rows, tolerance)['verified']


def primal_evidence(model, x, z):
    """Recompute primal/dual residuals and fractional-tail risk outside solver."""
    A,b,P,q,k = (model[t] for t in ('A','b','P','q','equality_rows'))
    if x.shape != q.shape or z.shape != b.shape or not np.isfinite(x).all() or not np.isfinite(z).all():
        return dict(verified=False, reason='invalid solution vectors')
    residual = A @ x - b
    feasibility = float(max(np.max(np.abs(residual[:k]), initial=0),
                            np.max(residual[k:], initial=0)))
    dual_cone = float(max(0, -np.min(z[k:], initial=0)))
    stationarity = float(np.max(np.abs(P @ x + q + A.T @ z), initial=0))
    primal = float(.5*x @ (P @ x) + q @ x)
    dual = float(-.5*x @ (P @ x) - b @ z)
    gap = abs(primal-dual)
    problem = model['problem']
    weights = problem.mapping @ x[:3] + problem.fixed
    stocks = np.array(problem.classes) == 'stock'
    # Check economic inequalities directly as well as the assembled matrix.
    economic_violation = float(max(
        abs(weights.sum()+x[3]-1.),
        np.max(problem.lower-weights, initial=0.),
        np.max(weights-problem.upper, initial=0.),
        np.max(weights[stocks]-problem.single_cap, initial=0.),
        weights[stocks].sum()-problem.equity_cap,
        np.max(-x[:4], initial=0.),
        np.max(np.abs(x[:3][~np.array(problem.active_categories)]), initial=0.)))
    risk = weighted_cvar(-problem.scenarios @ weights, problem.probabilities)
    risk_excess = 0. if problem.budget is None else max(0., risk-problem.budget)
    # Minimum cash must be established more tightly than the lexicographic band.
    optimality_tol = 1e-9 if model['phase'] == 'min_cash' else TOL
    cash_band_excess = (max(0., float(x[3]-model['cash_bound']))
                        if model['phase'] == 'deviation' else 0.)
    verified = (feasibility <= optimality_tol and dual_cone <= optimality_tol
                and stationarity <= optimality_tol and gap <= optimality_tol
                and economic_violation <= TOL and risk_excess <= TOL
                and cash_band_excess <= 1e-10)
    return dict(verified=bool(verified), feasibility=feasibility, dual_cone=dual_cone,
                stationarity=stationarity, primal_objective=primal, dual_objective=dual,
                absolute_gap=gap, weighted_cvar=risk, risk_excess=risk_excess,
                cash_band_excess=cash_band_excess,
                economic_violation=economic_violation,
                optimality_tolerance=optimality_tol)


def _matrix_payload(matrix):
    return dict(shape=list(matrix.shape), data=matrix.data.tolist(),
                indices=matrix.indices.tolist(), indptr=matrix.indptr.tolist())


def _json_evidence(value):
    """Preserve unavailable solver numbers as null with explicit field paths."""
    nonfinite = []

    def clean(item, path):
        if isinstance(item, dict):
            return {key: clean(val, f'{path}.{key}') for key, val in item.items()}
        if isinstance(item, list):
            return [clean(val, f'{path}[{i}]') for i, val in enumerate(item)]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            nonfinite.append(path)
            return None
        return item

    cleaned = clean(value, 'solve')
    cleaned['nonfinite_fields'] = nonfinite
    cleaned['nonfinite_reason'] = 'solver did not provide a finite value' if nonfinite else None
    return cleaned


def _exact_inequality_rows(A, b, equality_rows):
    """Keep original equalities and only remove provably redundant inequalities.

    No rounding, norm threshold, proportional-row scaling or bound tolerance is
    used. For identical coefficient rows, the first tightest original row is
    retained. A constant row is discarded only when it says exactly 0 <= b>=0.
    The original model remains the only certification coordinate system.
    """
    rows = A.tocsr(copy=True)
    rows.sum_duplicates()
    rows.eliminate_zeros()
    rows.sort_indices()
    tightest = {}
    for i in range(equality_rows, len(b)):
        start, end = rows.indptr[i:i+2]
        if start == end and b[i] >= 0:
            continue
        key = (rows.indices[start:end].tobytes(), rows.data[start:end].tobytes())
        previous = tightest.get(key)
        if previous is None or b[i] < b[previous]:
            tightest[key] = i
    return np.asarray([*range(equality_rows), *sorted(tightest.values())], dtype=int)


def solve_qp(model: dict) -> dict:
    """Exact row subsystem, then one deterministic retry; no relaxed constraints.

    An unverified primal candidate keeps the original tighter retry, needed
    for minimum-cash KKT accuracy. Failed infeasibility/numerical attempts use
    exact row reduction without equilibration as the fixed alternative scaling.
    Solver status selects representation only, never the economic conclusion.
    """
    attempts = []
    status = 'NUMERICAL_FAILURE'
    for maximum, tolerance in ((200,1e-9),(400,1e-10)):
        reduce = not attempts or attempts[0]['status'] not in ('Solved','AlmostSolved')
        mode = 'exact_rows' if reduce else 'original'
        selected = (_exact_inequality_rows(model['A'], model['b'], model['equality_rows'])
                    if reduce else np.arange(len(model['b'])))
        A, b = model['A'][selected].tocsc(), model['b'][selected]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = maximum
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tolerance
        settings.equilibrate_enable = not attempts or not reduce
        attempt = dict(max_iter=maximum, tolerance=tolerance,
                       equilibrate_enable=settings.equilibrate_enable, retry_mode=mode)
        if reduce:
            attempt['row_reduction'] = dict(selected_rows=selected.tolist(),
                                           omitted_slack='b_minus_Ax')
        try:
            cones = [clarabel.ZeroConeT(model['equality_rows']),
                     clarabel.NonnegativeConeT(len(b)-model['equality_rows'])]
            result = clarabel.DefaultSolver(sparse.triu(model['P'], format='csc'), model['q'],
                                            A, b, cones, settings).solve()
            x = np.asarray(result.x)
            # Duals on omitted rows are exactly zero. Original solver slacks
            # remain on selected rows; omitted slacks are affine reconstruction.
            if reduce:
                z = np.zeros(len(model['b'])); z[selected] = result.z
                slack = model['b'] - model['A'] @ x
                slack[selected] = result.s
            else:
                z, slack = np.asarray(result.z), np.asarray(result.s)
            attempt.update(status=str(result.status), x=x.tolist(), z=z.tolist(),
                           s=slack.tolist(), primal_objective=float(result.obj_val),
                           dual_objective=float(result.obj_val_dual),
                           primal_residual=float(result.r_prim), dual_residual=float(result.r_dual),
                           iterations=int(result.iterations))
            if str(result.status) in ('Solved', 'AlmostSolved'):
                attempt['validation'] = primal_evidence(model,x,z)
                if attempt['validation']['verified']:
                    status = 'Solved'
            elif str(result.status) == 'PrimalInfeasible':
                attempt['certificate'] = farkas_evidence(model['A'],model['b'],z,model['equality_rows'])
                if attempt['certificate']['verified']:
                    status = 'PrimalInfeasible'
        except Exception as error:
            attempt.update(status='EXCEPTION', error=f'{type(error).__name__}: {error}')
        attempts.append(attempt)
        if status != 'NUMERICAL_FAILURE':
            break
    last = attempts[-1]
    return _json_evidence(dict(status=status, x=last.get('x'), z=last.get('z'),
                numerical_protocol='exact-rows-verified-retry-v1',
                primal_objective=last.get('primal_objective'), dual_objective=last.get('dual_objective'),
                primal_residual=last.get('primal_residual'), dual_residual=last.get('dual_residual'),
                attempts=attempts, phase=model['phase'], cash_bound=model['cash_bound'],
                model=dict(P=_matrix_payload(model['P']), A=_matrix_payload(model['A']),
                           q=model['q'].tolist(), b=model['b'].tolist(),
                           equality_rows=model['equality_rows'],
                           objective_constant=model['objective_constant'])))
