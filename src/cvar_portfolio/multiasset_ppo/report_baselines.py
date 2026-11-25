"""Frozen report baselines sharing the joint market, execution and risk diagnostics."""
import numpy as np

from cvar_portfolio.q5_four_bucket.allocation import freeze_request
from cvar_portfolio.q5_multiasset.risk import inverse_vol
from .allocation import TOL, TURNOVER_CAP, weighted_cvar
from .environment import EXECUTION
from .joint_environment import JointEnvironment


def hmm_preference(equity, category_returns):
    if not np.isfinite(equity) or not 0 <= equity <= 1:
        raise ValueError("invalid HMM equity preference")
    defensive = inverse_vol(np.asarray(category_returns)[-60:, 1:])
    return np.r_[equity, (1-equity)*defensive, 0.]


def full_q5_target(q, previous, single_cap):
    """Move proportionally toward the original Q5 profile within the turnover cap.

    No score maximization, defensive allocation or risk-driven de-risking.
    Cash participates in half-L1 turnover, including the first deployment.
    """
    q, previous = np.asarray(q, float), np.asarray(previous, float)
    if (q.ndim != 1 or previous.shape != (len(q)+1,)
            or not np.isfinite(q).all() or not np.isfinite(previous).all()
            or np.any(q < 0) or np.any(previous < -1e-12)
            or abs(q.sum()-1) > 1e-9 or abs(previous.sum()-1) > 1e-9
            or not 0 < single_cap <= 1):
        raise ValueError("invalid full-Q5 profile or previous weights")
    desired = np.r_[q, 0.]
    requested = np.abs(desired-previous).sum()/2
    fraction = min(1., TURNOVER_CAP/requested) if requested else 1.
    target = previous+fraction*(desired-previous)
    if target[:-1].max(initial=0.) > single_cap+TOL:
        raise ValueError("full-Q5 proportional target violates common single-stock cap")
    if (target.min(initial=0.) < -1e-12 or abs(target.sum()-1) > 1e-9
            or np.abs(target-previous).sum()/2 > TURNOVER_CAP+1e-12
            or np.max((target[:-1]-previous[:-1])[q == 0], initial=0.) > 1e-12):
        raise ArithmeticError("invalid full-Q5 turnover-limited target")
    return target, fraction, float(requested)


class HMMJointEnvironment(JointEnvironment):
    def allocation_preference(self, latent):
        categories, _, equity, _, _ = self.market.context(self.day)
        return hmm_preference(equity, categories)


class FullQ5Environment(JointEnvironment):
    def _target(self, latent):
        if self.controlled:
            raise ValueError("full-Q5 baseline must not impose CVaR")
        m, day = self.market, self.day
        q, _ = m.signal(day)
        _, previous = self._weights_at(day-1)
        stock, held, gold, cash = self._held_categories(previous)
        if held or gold:
            raise ValueError("full-Q5 account contains non-stock holdings")
        probabilities, _, cap, budget = m.context(day)[1:]
        raw, fraction, requested = full_q5_target(q, np.r_[stock, cash], cap)
        ids = np.flatnonzero((q > 0) | (stock > 0))
        codes = [m.stocks[i] for i in ids]
        weights = np.r_[raw[ids], raw[-1]]
        rows, _, proxy = m.scenario_rows(day, ids, [])
        cvar = weighted_cvar(-(rows[:, :len(ids)] @ raw[ids]), probabilities)
        certificate = dict(controlled=False, policy_source="full_q5_proportional_turnover",
            category_weights=[float(raw[:-1].sum()), 0., 0., float(raw[-1])],
            budget=budget, target_cvar=cvar, target_turnover=float(np.abs(raw-np.r_[stock,cash]).sum()/2),
            turnover_cap=TURNOVER_CAP, turnover_relaxation=0., turnover_relaxed=False,
            single_cap=cap, deployment_fraction=fraction, unconstrained_target_turnover=requested,
            target_stock_profile="original_q5", reference_risk_only=True)
        target = dict(weights=weights.tolist(), certificate=certificate)
        order = freeze_request(self.state, {c:float(w) for c,w in zip(codes, weights[:-1]) if w>0},
            m.marks(day-1, codes), int(m.dates[day+1]), float(raw[-1]), EXECUTION)
        return order, target, codes, [], int(proxy.sum()), np.array([1., 0., 0., 0.])
