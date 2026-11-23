"""固定股票、最少现金优先的三资产配置解析规约。"""
import numpy as np

from cvar_portfolio.q5_multiasset.risk import inverse_vol, weighted_cvar


def allocate(returns, probabilities, equity, controlled):
    r = np.asarray(returns, float)
    p = np.asarray(probabilities, float)
    if r.shape != (252, 3) or not np.isfinite(r).all() or not 0 <= equity <= 1:
        raise ValueError('complete 252x3 scenarios and fixed equity required')
    if p.shape != (252,) or np.min(p) < .5/252-1e-12 or np.max(p) > 4/252+1e-12:
        raise ValueError('original conditional probability floor/cap required')
    base = np.r_[equity, (1-equity)*inverse_vol(r[-60:, 1:])]
    reference = np.array([equity, 1-equity, 0.])

    def risk(gold):
        return weighted_cvar(-(r @ np.array([equity, 1-equity-gold, gold])), p)

    # 原股债参照本身满足动态预算，故现金0必有可行解。
    budget = weighted_cvar(-(r @ reference), p)
    base_risk = risk(base[2])
    gold = float(base[2])
    binding = bool(controlled and base_risk > budget)
    if binding:
        # CVaR凸次水平集包含g=0；在0..g_base内求距g_base最近可行边界。
        # 用可行端点返回，不以金融验收容差主动放大风险预算。
        feasible, infeasible = 0., gold
        for _ in range(60):
            middle = (feasible+infeasible)/2
            if risk(middle) <= budget:
                feasible = middle
            else:
                infeasible = middle
        gold = feasible
    weights = np.array([equity, 1-equity-gold, gold])
    value = weighted_cvar(-(r @ weights), p)
    if weights.min() < -1e-14 or abs(weights.sum()-1) > 1e-12 or (controlled and value > budget+1e-12):
        raise ValueError('allocation certificate failed')
    return dict(base=base.tolist(), reference=reference.tolist(), budget=budget,
                weights=weights.tolist(), cash=0., cvar=value, base_cvar=base_risk,
                binding=binding, objective=float(np.sum((weights-base)**2)))
