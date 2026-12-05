"""Original three-state risk budget with a complete t-1 account observation.

Keep 62 inputs, five-state HMM preferences and strict 50% turnover unchanged.
Historical artifacts and their implementation remain immutable.
"""
import numpy as np

from cvar_portfolio.q5_multiasset.execution import mark_weights
from .environment import PortfolioEnv
from .five_state_budget import LaggedAccountMixin
from .five_state_hmm import FiveStateHMM
from .joint_market import JointMarket
from .joint_environment import JointEnvironment
from .report_baselines import FullQ5Environment, hmm_preference


class CausalOldMarket(JointMarket):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        valid = np.isfinite(self.base.raw['close']) & (self.base.raw['close'] > 0)
        self.known_counts = np.maximum.accumulate(valid, axis=0).sum(axis=1)


class CausalOldMixin(LaggedAccountMixin):
    def exogenous(self):
        result = PortfolioEnv.exogenous(self).copy()
        result[21] = np.count_nonzero(self.market.signal(self.day)[0])/self.market.known_counts[self.day-1]
        return result

    def observation(self):
        s = self.lagged_snapshot()
        nav, assets = mark_weights(s['state'], self.market.marks(self.day-1, s['state'].units))
        risk, categories, _ = self._risk(self.day, assets)
        budget = self.market.context(self.day)[-1]
        q, ranks = self.market.signal(self.day)
        stock, _, _, _ = self._held_categories(assets)
        selected = np.flatnonzero(q > 0)
        ordered = selected[np.argsort(-ranks[selected], kind='stable')]
        buckets = [float(stock[ids].sum()) for ids in np.array_split(ordered, 5)]
        dd = max(0., 1-nav/s['peak'])
        account = np.r_[categories, dd, max(dd,s['mdd']), risk, risk/(abs(budget)+1e-6),
                        categories-s['target'], s['unfilled'], s['relax'], buckets, stock[q==0].sum()]
        result = np.r_[self.exogenous(), account].astype(np.float32)
        if result.shape != (62,) or not np.isfinite(result).all():
            raise ValueError('invalid causal original-budget observation')
        return result

    def _target(self, latent):
        result = super()._target(latent)
        cert = result[1]['certificate']
        cert['risk_state_count'] = 3
        if cert['turnover_relaxed']:
            raise ValueError('original strict turnover must not be relaxed')
        return result


class CausalOldPPO(CausalOldMixin, JointEnvironment):
    pass


class CausalOldFull(CausalOldMixin, FullQ5Environment):
    pass


class CausalOldHMM(CausalOldMixin, FiveStateHMM):
    def allocation_preference(self, latent):
        # Exact JSON preferences avoid numerical perturbations of the old HMM arm.
        cutoff = int(self.market.dates[self.day-1])
        row = self.five_states.loc[cutoff]
        if not int(row.fit_cutoff) < cutoff:
            raise ValueError('noncausal frozen HMM preference')
        return hmm_preference(float(row.frozen_preference), self.market.context(self.day)[0])
