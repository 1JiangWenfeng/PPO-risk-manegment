"""Scale frozen B0 targets by the previously fixed B2 volatility rule."""
import numpy as np
from .risk_policy import decimal_weights
from .risk_overlay import volatility_budget


def build_vol_targets(base, history, treasury, cfg):
    if cfg['vol_window'] != 60 or cfg['annual_vol_target'] != .10:
        raise ValueError('B4 must keep the frozen B2 volatility setting')
    targets,diagnostics={},[]
    for day,original in sorted(base.items()):
        codes=sorted(c for c,w in original.items() if c!=treasury and w>0)
        equity=sum(float(original[c]) for c in codes)
        sigma=None; status='no_equity'; budget=0.; scale=0.
        if equity:
            relative=np.array([float(original[c])/equity for c in codes])
            raw=history.window(codes,day,cfg['vol_window'])
            budget,sigma=volatility_budget(equity,relative,raw,cfg['annual_vol_target'])
            scale=budget/equity
            status='ok' if sigma is not None else 'incomplete_60_day_window_defensive'
        weights={c:float(original[c])*scale for c in codes}
        weights[treasury]=max(0.,1-sum(weights.values()))
        targets[day]=decimal_weights(weights)
        for c in codes:
            if targets[day][c]>original[c]: raise ValueError('volatility control increased equity weight')
        diagnostics.append(dict(signal_date=day,base_equity=equity,equity_cap=budget,
            basket_vol=sigma,scale=scale,vol_status=status,codes=codes))
    return targets,diagnostics
