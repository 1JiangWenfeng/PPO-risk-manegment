"""Build trend basket references and give the frozen radial engine a T1 identity."""
from .allocation import build_targets
from .local_research import decimal_targets
from .vol_only import build_vol_targets
from .radial_cvar import RadialTargets


def build_reference_targets(scores, eligible, schedule, history, treasury, cfg):
    """Allocate the new scores before applying the existing volatility rule."""
    frame, allocation = build_targets(scores, eligible, schedule, treasury, 'rotation')
    raw = decimal_targets(frame)
    sized, details = build_vol_targets(raw, history, treasury, cfg)
    return raw, sized, allocation, details


def make_t1_targets(base, cfg, history, treasury, budgets, days, schedule,
                    market, initial, cost, step, next_date, account_id):
    """Create a fresh policy; B6 identifies the engine, T1 the external arm."""
    engine_cfg = dict(cfg, arm='B6')
    policy = RadialTargets(base, engine_cfg, history, treasury, budgets, days,
                           schedule, market, initial, cost, step, next_date, account_id)
    policy.arm = 'T1'
    return policy
