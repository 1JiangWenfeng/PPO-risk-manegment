"""B5: frozen B4 targets projected onto CVaR feasibility, without buffering."""
from decimal import Decimal
import numpy as np
from .risk_policy import OnlineTargets, decimal_weights
from .risk_overlay import project_cvar, tail_loss


class CvarOnlyTargets(OnlineTargets):
    """Reuse causal prefix replay, overriding all score/selection logic."""
    def __init__(self, base, cfg, history, treasury, budgets, days, schedule,
                 market, initial, cost, step, next_date, account_id):
        dict.__init__(self)
        if (cfg['arm'] != 'B5' or cfg['buffer'] or cfg['turnover_penalty'] != 0
            or cfg['alpha'] != .95 or cfg['group_cap'] != .5):
            raise ValueError('fixed buffer-free B5 contract required')
        self.base, self.cfg, self.history = base, cfg, history
        self.arm, self.treasury, self.budgets = 'B5', treasury, budgets
        self.days, self.schedule, self.market = days, schedule, market
        self.initial, self.cost, self.step = initial, cost, step
        self.next_date, self.account_id = next_date, account_id
        self.execution = dict(zip(schedule['signal_date'], schedule['execute_date']))
        if set(base) != set(self.execution):
            raise ValueError('B4 signal schedule differs')
        self.decisions, self.risks, self.states = [], {}, {}

    def __missing__(self, day):
        result = super().__missing__(day)
        # Keep the already frozen Decimal target bit-for-bit when feasible.
        if self.decisions[-1]['identity']:
            self[day] = dict(self.base[day])
            result = self[day]
        return result

    def decide(self, day, current, positions, nav):
        cfg = self.cfg
        base = self.base[day]
        weights = {c: float(w) for c, w in base.items() if w > 0}
        equity = sum(w for c, w in weights.items() if c != self.treasury)
        codes = sorted(set(weights) | {c for c, w in current.items() if c != '__cash__' and w > 0})
        R, dates = self.history.joint(codes, day, cfg['risk_window'], cfg['min_joint_scenarios'])
        if max(dates) > day:
            raise ValueError('future scenario forbidden')
        codes += ['__cash__']
        R = np.column_stack([R, np.zeros(len(R))])
        target = np.array([weights.get(c, 0.) for c in codes])
        target[-1] = float(1 - sum(base.values(), Decimal(0)))
        actual = np.array([current.get(c, 0.) for c in codes])
        lo, hi = np.zeros(len(codes)), np.ones(len(codes))
        group_map = {p['ts_code']: p['group_id'] for p in positions if p['asset_type'] == 'equity'}
        for c in weights:
            if c != self.treasury:
                quote = self.market.get(day, {}).get(c, {})
                if not quote.get('group_id'):
                    raise ValueError('selected equity group missing')
                group_map[c] = quote['group_id']
        for i, c in enumerate(codes[:-1]):
            quote = self.market.get(day, {}).get(c, {})
            if not (quote.get('observed') and quote.get('valid') and quote.get('tradable')):
                lo[i] = hi[i] = actual[i]
        for p in positions:
            i = codes.index(p['ts_code'])
            locked = max(0., float(p['units']) - float(p['sellable'])) * float(p['price']) / nav
            lo[i] = max(lo[i], locked)
        for i, c in enumerate(codes[:-1]):
            if c not in weights:
                hi[i] = lo[i]  # No voluntary retention of a nonselected asset.
        groups = {}
        for i, c in enumerate(codes):
            if c in group_map:
                groups.setdefault(group_map[c], []).append(i)
        eq = np.array([int(c in group_map) for c in codes])
        budget = self.budgets[self.execution[day].year]
        def residual(w):
            return max(abs(w.sum()-1), float(np.max(lo-w)), float(np.max(w-hi)),
                       float(eq@w-equity), tail_loss(-R@w,cfg['alpha'])-budget,
                       max((float(w[idx].sum()-.5) for idx in groups.values()),default=0))
        identity = residual(target) <= cfg['tolerance']
        base_cvar = tail_loss(-R@target, cfg['alpha'])
        if identity:
            result = dict(zip(codes, target))
            stored = dict(base)
            diagnostic = dict(objective=0., solver_status='identity_feasible')
        else:
            w, diagnostic = project_cvar(R, target, actual, lo, hi, eq, equity, groups,
                                        budget, cfg['alpha'], 0., cfg['tolerance'])
            result = dict(zip(codes, w))
            stored = decimal_weights(result)
            diagnostic['solver_status'] = 'optimal'
        serialized = np.array([float(stored.get(c, 0)) for c in codes])
        serialized[-1] = float(1 - sum(stored.values(), Decimal(0)))
        violation = residual(serialized)
        if violation > cfg['tolerance']:
            raise ValueError('serialized_B5_target_violation')
        self.risks[day] = dict(codes=codes, returns=R, dates=dates, budget=budget,
            target=serialized, actual=actual, lower=lo, upper=hi,
            equity_mask=eq.tolist(), equity_cap=equity, groups=groups)
        detail = dict(diagnostic, identity=bool(identity), base_cvar=base_cvar, cvar=tail_loss(-R@serialized,cfg['alpha']),
            budget=budget, max_residual=violation, scenarios=len(R), equity_cap=equity,
            selected_codes=sorted(c for c in weights if c!=self.treasury),
            target_distance=float(np.abs(serialized-target).sum()))
        return result, detail
