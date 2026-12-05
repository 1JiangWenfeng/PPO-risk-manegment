"""Five-state policy experiment; common three-state risk engine stays frozen."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from .data import original_modules
from .report_baselines import HMMJointEnvironment, hmm_preference

FEATURES = ('volatility_20', 'drawdown_60', 'down_breadth_5')
PROBABILITIES = tuple(f'p_{i}' for i in range(5))
ANCHORS = np.array([1., .8, .6, .4, .2])


def fit(values):
    """Same diagonal Gaussian EM protocol, with five latent states."""
    ref, _ = original_modules()
    values = np.asarray(values, float)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 5 or not np.isfinite(values).all():
        raise ValueError('invalid five-state training window')
    center = np.median(values, axis=0)
    scale = np.diff(np.percentile(values, [25, 75], axis=0), axis=0)[0]
    scale = np.where(scale > 0, scale, values.std(axis=0))
    scale = np.where(scale > 0, scale, 1.)
    z = (values-center)/scale
    healthy = []
    for seed in ref.SEEDS:
        rng = np.random.default_rng(seed)
        order = np.argsort(z.mean(axis=1)+rng.normal(0, .05, len(z)), kind='stable')
        groups = np.array_split(z[order], 5)
        means = np.stack([x.mean(axis=0) for x in groups])
        variance = np.maximum(np.stack([x.var(axis=0) for x in groups]), ref.VARIANCE_FLOOR)
        # Preserve the original 92% initial self-transition probability.
        transition = np.full((5, 5), .02)+.90*np.eye(5)
        initial = np.full(5, .2)
        previous = -np.inf
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            for step in range(ref.MAX_ITER+1):
                forward, smooth, pairs, likelihood = ref.gaussian_posteriors(
                    ref._log_density(z, means, variance), initial, transition)
                occupancy = smooth.mean(axis=0)
                if step == ref.MAX_ITER or (step and abs(likelihood-previous) <= len(z)*ref.TOLERANCE):
                    break
                previous = likelihood
                initial = ref._normalize(smooth[0]+1e-8, axis=0)
                transition = ref._normalize(pairs.sum(axis=0)+1e-8, axis=1)
                mass = smooth.sum(axis=0)[:, None]
                means = (smooth.T @ z)/mass
                residual = z[:, None, :]-means
                variance = np.maximum(np.sum(smooth[:, :, None]*residual*residual, axis=0)/mass,
                                      ref.VARIANCE_FLOOR)
        rank = np.lexsort((np.arange(5), means[:, 0], means.mean(axis=1)))
        model = ref.GaussianRegime(center, scale, means[rank], variance[rank],
            transition[np.ix_(rank, rank)], forward[-1, rank], occupancy[rank], likelihood, step, seed)
        if (np.isfinite(likelihood) and np.isfinite(model.posterior).all()
                and np.all(model.occupancy >= ref.MIN_OCCUPANCY)):
            healthy.append(model)
    return max(healthy, key=lambda m: m.log_likelihood, default=None)


def rolling(features, progress=None, min_train=504, max_train=756):
    dates = features.date.to_numpy(dtype=np.int64)
    values = features[list(FEATURES)].to_numpy(float)
    if min_train < 5 or max_train < min_train or not (np.diff(dates) > 0).all() or not np.isfinite(values).all():
        raise ValueError('invalid dated feature history')
    active = None
    records, fits = [], []
    for t, date in enumerate(dates):
        if t >= min_train and dates[t-1]//100 != date//100:
            start = max(0, t-max_train)
            candidate = fit(values[start:t])
            if candidate is not None:
                active, posterior, cutoff = candidate, candidate.posterior.copy(), int(dates[t-1])
            elif active is None:
                raise ValueError(f'Initial five-state fit has no healthy candidate on {date}')
            model = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in asdict(active).items()}
            record = dict(refit_date=int(date), attempted_start=int(dates[start]),
                attempted_cutoff=int(dates[t-1]), active_cutoff=cutoff, observations=t-start,
                status='ok' if candidate is not None else 'retained_no_healthy_candidate',
                filter_initial_posterior=posterior.tolist(), model=model)
            fits.append(record)
            if progress:
                progress(record)
        if active is not None:
            posterior = active.update(posterior, values[t])
            records.append((int(date), cutoff, *posterior))
    if not records:
        raise ValueError('no fitted five-state history')
    return pd.DataFrame(records, columns=['date', 'fit_cutoff', *PROBABILITIES]), fits


def preference(probabilities, red=False):
    p = np.asarray(probabilities, float)
    if p.shape != (5,) or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum()-1) > 1e-12:
        raise ValueError('invalid five-state probabilities')
    value = float(np.clip(p @ ANCHORS, .2, 1.))
    return min(value, .75) if red else value


class FiveStateHMM(HMMJointEnvironment):
    retain_old_bonds = True
    strict_turnover = True

    def __init__(self, *args, five_states, **kwargs):
        super().__init__(*args, **kwargs)
        self.five_states = five_states

    def allocation_preference(self, latent):
        cutoff = int(self.market.dates[self.day-1])
        row = self.five_states.loc[cutoff]
        if not int(row.fit_cutoff) < cutoff:
            raise ValueError('five-state fit boundary is not causal')
        red = self.market.base.states.iloc[self.day-1].alert == 'red'
        equity = preference(row[list(PROBABILITIES)].to_numpy(float), red)
        return hmm_preference(equity, self.market.context(self.day)[0])

    def _target(self, latent):
        result = super()._target(latent)
        cert = result[1]['certificate']
        if cert['turnover_relaxed'] or abs(cert.get('optimization_budget', cert['budget'])-cert['budget']) > 1e-12:
            raise ValueError('five-state experiment changed common constraints')
        return result
