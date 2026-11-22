"""Analytic optimum within the one-dimensional radial family."""
import math

import numpy as np

from cvar_portfolio.q5_multiasset.contracts import FrozenOrder
from cvar_portfolio.q5_multiasset.execution import _truncate, mark_weights
from cvar_portfolio.q5_multiasset.risk import inverse_vol, weighted_cvar


def allocate(returns, probabilities, cap, budget, controlled):
    r = np.asarray(returns, float)
    if (r.shape != (252, 3) or not np.isfinite(r).all() or
            not np.isfinite(cap) or not 0 <= cap <= 1 or
            not np.isfinite(budget) or budget <= 0):
        raise ValueError('invalid complete scenario, stock cap or positive budget')
    base = inverse_vol(r[-60:])
    excess = max(0., base[0] - cap)
    base[1:] += excess * base[1:] / base[1:].sum()
    base[0] -= excess
    cvar = weighted_cvar(-(r @ base), probabilities)
    scale = budget / cvar if controlled and cvar > budget else 1.
    weights = scale * base
    if (weights.min() < 0 or weights[0] > cap + 2e-6 or
            abs(weights.sum() + 1-scale - 1) > 2e-6 or
            (controlled and scale*cvar > budget+2e-6)):
        raise ValueError('target invariant failed')
    return dict(base=base.tolist(), weights=weights.tolist(), cash=1-scale,
                base_cvar=cvar, cvar=scale*cvar, scale=scale,
                objective=(1-scale)**2)


def freeze_request(state, weights, prices, next_date, cash_target, cfg):
    """Full desired changes, including off-basket old holdings; no flag filtering."""
    nav, _ = mark_weights(state, prices)
    delta = {}
    for code in sorted(set(weights) | set(state.units)):
        change = nav * weights.get(code, 0.) / prices[code] - state.units.get(code, 0.)
        quantity = _truncate(abs(change), cfg['unit_step'])
        if quantity:
            delta[code] = math.copysign(quantity, change)
    return FrozenOrder(state.date, next_date, delta, 'weekly', str(state.date), cash_target)
