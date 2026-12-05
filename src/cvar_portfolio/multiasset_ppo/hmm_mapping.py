"""An isolated HMM preference change; market risk budgets remain unchanged."""
import numpy as np

from .report_baselines import HMMJointEnvironment, hmm_preference


def stock_preference(probabilities, anchors, red_alert, red_cap):
    p, a = np.asarray(probabilities, float), np.asarray(anchors, float)
    if (p.shape != (3,) or a.shape != (3,) or not np.isfinite(p).all()
            or not np.isfinite(a).all() or np.any(p < 0)
            or abs(p.sum()-1) > 1e-10 or np.any(a < 0) or np.any(a > 1)
            or not 0 <= red_cap <= 1):
        raise ValueError("invalid HMM probabilities or stock anchors")
    weighted = float(np.clip(p @ a, a.min(), a.max()))
    return min(weighted, red_cap) if red_alert else weighted


class MappedHMM(HMMJointEnvironment):
    def __init__(self, *args, anchors, red_cap, **kwargs):
        super().__init__(*args, **kwargs)
        self.anchors, self.red_cap = tuple(anchors), red_cap

    def allocation_preference(self, latent):
        base, day = self.market.base, self.day
        state = base.states.iloc[day-1]
        # The same t-1 filtered probabilities and alert as the original policy.
        equity = stock_preference(base.probs[day-1], self.anchors,
                                  state.alert == "red", self.red_cap)
        return hmm_preference(equity, self.market.context(day)[0])

    def _target(self, latent):
        result = super()._target(latent)
        cert = result[1]["certificate"]
        if cert["turnover_relaxed"]:
            raise ValueError("mapping experiment must retain the original turnover limit")
        if abs(cert.get("optimization_budget", cert["budget"])-cert["budget"]) > 1e-12:
            raise ValueError("mapping experiment must retain the original risk budget")
        return result
