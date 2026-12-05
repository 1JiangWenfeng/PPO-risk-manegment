"""One account, immutable expert inference, one original risk projection."""
import math
import hashlib
import numpy as np
from .causal_old_budget import CausalOldPPO
from .expert_mixture_policy import mixing_weights
from .rule_preferences import rule_preference


def risk_reward(nav, previous_nav, mdd, previous_mdd, penalty):
    if penalty < 0 or not np.isfinite(penalty):
        raise ValueError('invalid risk penalty')
    return math.log(nav/previous_nav)-penalty*(mdd-previous_mdd)


class RiskExpertEnvironment(CausalOldPPO):
    def __init__(self, *args, penalty=.5, **kwargs):
        if penalty < 0 or not np.isfinite(penalty):
            raise ValueError('invalid risk penalty')
        self.penalty = float(penalty)
        super().__init__(*args, **kwargs)

    def step(self, latent):
        self._reward_before = self.state.previous_nav, self.mdd
        obs, _, done, info = super().step(latent)
        reward = self.decisions[-1]['reward']
        info['reward'] = reward
        info['risk_penalty'] = self.penalty
        return obs, reward, done, info

    def _write(self, filename, row):
        if filename == 'decisions.jsonl':
            previous_nav, previous_mdd = self._reward_before
            row['base_reward'] = row['reward']
            row['risk_penalty'] = self.penalty
            row['reward'] = risk_reward(row['nav'], previous_nav, self.mdd, previous_mdd, self.penalty)
            row['incremental_max_drawdown'] = self.mdd-previous_mdd
        return super()._write(filename, row)


class MixtureEnvironment(RiskExpertEnvironment):
    def __init__(self, *args, registry, mode='learned', **kwargs):
        self.registry, self.mode = registry, mode
        self.last_mixing = np.full(3, 1/3)
        self._mixture_evidence = None
        super().__init__(*args, **kwargs)

    def reset(self):
        self.last_mixing = np.full(3, 1/3)
        self._mixture_evidence = None
        return super().reset()

    def _experts(self):
        # Always compute from this account, never cache by date alone.
        raw = super().observation()
        proposals, sources = self.registry.proposals(raw,
            execution=int(self.market.dates[self.day+1]), cutoff=int(self.market.dates[self.day-1]))
        return raw, proposals, sources

    def observation(self):
        # Terminal state has no decision and must not request next year's model.
        if self.k == len(self.signals):
            return np.zeros(77, dtype=np.float32)
        raw, proposals, _ = self._experts()
        return np.r_[raw, proposals.ravel(), self.last_mixing].astype(np.float32)

    def allocation_preference(self, latent):
        raw, proposals, sources = self._experts()
        if self.mode == 'learned':
            alpha = mixing_weights(latent)
        elif self.mode == 'equal':
            alpha = np.full(3, 1/3)
        elif self.mode == 'regime':
            # Causal original HMM probabilities: low, normal, stress.
            alpha = np.asarray(self.market.probs[self.day], float)[[2, 1, 0]]
            alpha /= alpha.sum()
        elif self.mode in ('conservative', 'balanced', 'aggressive'):
            alpha = np.eye(3)[('conservative', 'balanced', 'aggressive').index(self.mode)]
        else:
            raise ValueError('unknown mixture mode')
        preference = alpha@proposals
        self._mixture_evidence = dict(mixing=alpha.tolist(), previous_mixing=self.last_mixing.tolist(),
            expert_proposals=proposals.tolist(), expert_sources=sources,
            common_observation_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
        self.last_mixing = alpha.copy()
        return preference

    def _write(self, filename, row):
        if filename == 'decisions.jsonl':
            row['mixture'] = self._mixture_evidence
        return super()._write(filename, row)


class CausalRiskParityEnvironment(RiskExpertEnvironment):
    def allocation_preference(self, latent):
        r, p, *_ = self.market.context(self.day)
        return rule_preference('risk_parity', r, p)[0]
