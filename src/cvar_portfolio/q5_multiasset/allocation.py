"""Snapshot-to-problem adapter and certified full-investment/cash projection."""
import numpy as np

from .contracts import AccountState, AllocationProblem, AllocationResult, ResearchError, RiskWindow, validate_config
from .solver import assemble_qp, solve_qp, category_matrix, CASH_TOL

_ARM_CATEGORIES = {'T': (False,True,False), 'G': (False,False,True),
                   'S': (True,False,False), 'B0': (True,True,False),
                   'B1': (True,True,False), 'R0': (True,True,True),
                   'R1': (True,True,True), 'R2': (True,True,True)}


def make_problem(snapshot: dict, window: RiskWindow, state: AccountState,
                 cfg: dict, arm: str) -> AllocationProblem:
    """Build weights from actual units marked at signal-time prices.

    Required snapshot keys: date (YYYYMMDD), q (stock-code -> basket weight),
    base (stock/treasury/gold), active_categories (three bools), prices,
    can_buy/can_sell (code -> bool), equity_cap, single_cap, budget.
    budget is the fixed calibrated float for R1/R2, otherwise None. The
    controller owns base/inverse-vol computation; inactive gold never enters
    inverse_vol. Window code order is preserved. Every positive holding must
    appear in window and prices; previous_nav is deliberately not a mark.
    """
    validate_config(cfg)
    try:
        if arm not in _ARM_CATEGORIES or not isinstance(window, RiskWindow) or not isinstance(state, AccountState):
            raise ValueError('unknown arm or invalid shared contract')
        if snapshot['date'] != state.date or snapshot['date'] != int(window.end_dates[-1]):
            raise ValueError('snapshot, current account mark and risk endpoint must agree')
        active = tuple(snapshot['active_categories'])
        if any(type(x) is not bool for x in active) or active != _ARM_CATEGORIES[arm]:
            raise ValueError('active categories differ from frozen arm')
        budget = snapshot['budget']
        if (arm in ('R1','R2')) != (budget is not None):
            raise ValueError('risk arms require fixed budget; nonrisk arms require None')
        codes = window.codes
        q = dict(snapshot['q'])
        if not set(q) <= set(codes) or any(not np.isfinite(v) or v <= 0 for v in q.values()):
            raise ValueError('basket codes/weights invalid; omit zero constituents')
        if active[0]:
            if not q or not np.isclose(sum(q.values()),1.,atol=1e-10,rtol=0):
                raise ValueError('active stock basket must sum to one')
        elif q:
            raise ValueError('inactive stock category has basket')
        if any(c not in codes for c,u in state.units.items() if u > 0):
            raise ValueError('risk window omitted positive actual holdings')
        treasury = 'CBA00621' if arm == 'B0' else '511010.SH'
        forbidden = '511010.SH' if arm == 'B0' else 'CBA00621'
        if forbidden in codes or '510300.SH' in codes:
            raise ValueError('forbidden treasury vehicle or calibration asset')
        if any(c in q for c in ('CBA00621','511010.SH','518880.SH','510300.SH')):
            raise ValueError('stock basket contains nonstock instrument')
        if (active[1] and treasury not in codes) or (active[2] and '518880.SH' not in codes):
            raise ValueError('active defensive instrument omitted')
        prices = np.array([snapshot['prices'][c] for c in codes],dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError('positive finite current prices required')
        for flag in ('can_buy','can_sell'):
            if any(type(snapshot[flag][c]) not in (bool,np.bool_) for c in codes):
                raise ValueError('availability flags must be booleans')
        quantities = np.array([state.units.get(c,0.) for c in codes])
        values = quantities * prices
        nav = float(values.sum()+state.cash)
        if not np.isfinite(nav) or nav <= 0:
            raise ValueError('invalid current marked NAV')
        actual = values/nav
        classes = tuple('treasury' if c == treasury else 'gold' if c == '518880.SH' else 'stock'
                        for c in codes)
        m, fixed, lower, upper = np.zeros((len(codes),3)),np.zeros(len(codes)),np.zeros(len(codes)),np.ones(len(codes))
        for i,c in enumerate(codes):
            if c in q:
                m[i,0] = q[c]
            elif c == treasury and active[1]:
                m[i,1] = 1.
            elif c == '518880.SH' and active[2]:
                m[i,2] = 1.
            if m[i].any():
                if not snapshot['can_sell'][c]:
                    lower[i] = actual[i]
                if not snapshot['can_buy'][c]:
                    upper[i] = actual[i]
            else:
                # Old off-basket holdings cannot be enlarged, even if buyable.
                fixed[i] = actual[i] if not snapshot['can_sell'][c] else 0.
                lower[i] = upper[i] = fixed[i]
        p = AllocationProblem(codes, classes, snapshot['base'],m,fixed,lower,upper,
                              window.returns,window.probabilities,
                              1. if arm in ('T','G','S') else snapshot['equity_cap'],
                              1. if arm in ('T','G','S') else snapshot['single_cap'],budget,active)
        # Validate before returning; callers may persist rather than immediately project.
        from .solver import validate_problem
        validate_problem(p)
        return p
    except (KeyError,ValueError,TypeError,OverflowError) as error:
        raise ResearchError('DATA_ERROR',str(error)) from error


def project(problem: AllocationProblem) -> AllocationResult:
    """Minimize category distance; verified full infeasibility opens cash only."""
    records = []
    full_infeasible = False

    def run(phase, bound=None):
        record = solve_qp(assemble_qp(problem,phase,bound))
        records.append(record)
        return record

    def fail(code, message):
        error = ResearchError(code,message)
        error.diagnostics = dict(status=code, full_infeasible_verified=full_infeasible, solves=records)
        raise error

    result = run('full')
    if result['status'] == 'NUMERICAL_FAILURE':
        fail('NUMERICAL_FAILURE','full-investment solve not verified; cash branch prohibited')
    if result['status'] == 'PrimalInfeasible':
        full_infeasible = True
        result = run('min_cash')
        if result['status'] == 'PrimalInfeasible':
            fail('CASH_INFEASIBLE','verified infeasibility remains with cash available')
        if result['status'] != 'Solved':
            fail('NUMERICAL_FAILURE','minimum cash not verified')
        minimum_cash = float(result['x'][3])
        # Numerical near-zero solutions are not a license to choose a wider band.
        bound = minimum_cash+CASH_TOL
        result = run('deviation',bound)
        if result['status'] != 'Solved':
            fail('NUMERICAL_FAILURE','minimum-cash deviation problem not verified')
    x = np.asarray(result['x'])
    weights = problem.mapping @ x[:3] + problem.fixed
    diagnostics = dict(schema_version=1, status='FULL_INFEASIBLE' if full_infeasible else 'SOLVED',
                       full_infeasible_verified=full_infeasible, solves=records,
                       minimum_cash=minimum_cash if full_infeasible else None,
                       cash_tolerance=CASH_TOL, category_objective=float(np.sum(
                           (category_matrix(problem) @ weights-problem.base)**2)))
    # The normal problem has an exact cash=0 equality. Preserve raw numerical
    # x in diagnostics while exposing that semantic target to FrozenOrder.
    cash = float(x[3]) if full_infeasible else 0.
    return AllocationResult(problem.codes,weights,category_matrix(problem) @ weights,cash,diagnostics)
