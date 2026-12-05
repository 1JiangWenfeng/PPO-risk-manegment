"""Five-state probability observations with the original PPO risk/execution engine."""
import numpy as np
import pandas as pd

from .five_state_hmm import PROBABILITIES
from .joint_environment import JointEnvironment


def replace_probabilities(original, five):
    """42 exogenous features become 44; replace positions 36:39 only."""
    old = np.asarray(original)
    p = np.asarray(five, float)
    if (old.shape != (42,) or not np.isfinite(old).all() or p.shape != (5,)
            or not np.isfinite(p).all() or (p < 0).any() or abs(p.sum()-1) > 1e-10):
        raise ValueError('invalid original features or five-state probabilities')
    return np.r_[old[:36], p, old[39:]].astype(np.float32)


def load_states(path):
    frame = pd.read_csv(path)
    if (list(frame.columns) != ['date', 'fit_cutoff', *PROBABILITIES]
            or not frame.date.is_unique or not frame.date.is_monotonic_increasing
            or not (frame.fit_cutoff < frame.date).all()):
        raise ValueError('invalid causal five-state table')
    p = frame[list(PROBABILITIES)].to_numpy(float)
    if (not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError('invalid filtered probability table')
    return frame.set_index('date')


class FiveStatePPOEnvironment(JointEnvironment):
    # Preserve original PPO execution semantics, not the new HMM transition mode.
    retain_old_bonds = False
    strict_turnover = False

    def __init__(self, *args, five_states, **kwargs):
        super().__init__(*args, **kwargs)
        self.five_states = five_states

    def exogenous(self):
        original = super().exogenous()
        cutoff = int(self.market.dates[self.day-1])
        row = self.five_states.loc[cutoff]
        if not int(row.fit_cutoff) < cutoff < int(self.market.dates[self.day]):
            raise ValueError('noncausal five-state observation')
        result = replace_probabilities(original, row[list(PROBABILITIES)].to_numpy(float))
        # The original cache remains 42-dimensional; risk context is untouched.
        self.exogenous_names = self.exogenous_names[:36]+list(PROBABILITIES)+[
            'reference_equity', 'single_cap', 'budget']
        return result
