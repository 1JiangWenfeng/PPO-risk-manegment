"""Read-only original Q5 HMM and alert adaptation.

All returned tables use an explicit integer YYYYMMDD ``date`` column and a
RangeIndex. States retain every original complete market-feature date. Leading
pre-fit rows have warmup_only=True and missing probabilities/caps, never zero.
Decision consumers must require a finite current state and all interval-start
states; market-feature observations include the pre-fit rule lookback evidence.
"""
from types import FunctionType

import numpy as np
import pandas as pd

from .contracts import ResearchError


PROBABILITIES = ('p_low', 'p_normal', 'p_stress')


def _date_axis(dates):
    ds = np.asarray(dates)
    if ds.ndim != 1 or not len(ds) or not np.issubdtype(ds.dtype, np.integer) or not (ds[1:] > ds[:-1]).all():
        raise ResearchError('STATE_DATES', 'strict increasing integer date axis required')
    return ds


def _dated(states):
    if not isinstance(states, pd.DataFrame) or not {'date', *PROBABILITIES} <= set(states.columns):
        raise ResearchError('STATE_INPUT', 'explicit date and three probability columns required')
    _date_axis(states.date.to_numpy())
    return states.set_index('date')


def _valid_probabilities(p):
    return (np.isfinite(p).all() and (p >= 0).all() and
            np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-12))


def build_states(reference, inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run original monthly fits/daily filtering, capturing fit boundary evidence.

The original rolling function's code/defaults/closure are used with copied
globals and an instrumented _fit. No original global or external file changes.
fits adds training_end_posterior (active model's ORIGINAL training boundary),
candidate_training_end_posterior (None for failed attempt), and
filter_initial_posterior (boundary immediately before the refit-date update).
On retained fits the latter is the preceding filtered state, not a reset to
the old training boundary. attempted_seeds records the original seed protocol.
"""
    module = reference.regime
    if inputs.get('returns_alignment') != 'start':
        raise ResearchError('STATE_ALIGNMENT', 'original market_features requires START-aligned returns')
    ds = _date_axis(inputs['dates'])
    eligible, returns = np.asarray(inputs['eligible']), np.asarray(inputs['returns'])
    if eligible.dtype != np.bool_ or returns.ndim != 2 or eligible.shape != returns.shape or len(returns) != len(ds):
        raise ResearchError('STATE_INPUT', 'incompatible original market inputs')
    attempts = []
    original_fit = module._fit

    def capture(values):
        candidate = original_fit(values)
        attempts.append(None if candidate is None else np.array(candidate.posterior, copy=True).tolist())
        return candidate

    original = module.rolling_probabilities
    namespace = dict(original.__globals__, _fit=capture)
    instrumented = FunctionType(original.__code__, namespace, original.__name__,
                                original.__defaults__, original.__closure__)
    instrumented.__kwdefaults__ = original.__kwdefaults__
    try:
        features = module.market_features(ds, eligible, returns)
        probabilities, fits = instrumented(features)
        if len(attempts) != len(fits):
            raise ValueError('HMM fit instrumentation count differs')
        features = features.copy()
        features['rule_score'] = module.rule_percentiles(features)
        states = features.merge(probabilities, on='date', how='left', validate='one_to_one', sort=False)
        active = states.fit_cutoff.notna()
        active_states = states.loc[active].set_index('date')
        if not _valid_probabilities(active_states[list(PROBABILITIES)].to_numpy()):
            raise ValueError('invalid original filtered probabilities')
        if not np.isfinite(active_states.rule_score).all():
            raise ValueError('missing original rule score')
        alerts = module.alert_path(active_states, confirm=3, cap=.75)
        for name in ('alert', 'reason', 'hmm_stock', 'hybrid_stock', 'hybrid_bond'):
            states[name] = states.date.map(alerts[name])
        states['single_cap'] = np.nan
        states.loc[active, 'single_cap'] = active_states[list(PROBABILITIES)].to_numpy() @ np.array([.05, .04, .03])
        states['fit_cutoff'] = pd.array(states.fit_cutoff, dtype='Int64')
        states['warmup_only'] = ~active
        indexed = states.set_index('date')
        active_boundary = None
        training, filtering = [], []
        for attempt, fit in zip(attempts, fits.itertuples()):
            if fit.status == 'ok':
                if attempt is None:
                    raise ValueError('missing healthy training boundary')
                active_boundary = attempt
                initial = attempt
            else:
                position = int(np.searchsorted(states.date.to_numpy(), fit.refit_date))
                if position == 0:
                    raise ValueError('retained HMM has no previous filtered state')
                initial = indexed.loc[int(states.date.iloc[position - 1]), list(PROBABILITIES)].to_numpy(float).tolist()
            if active_boundary is None or not _valid_probabilities(np.asarray(initial)[None, :]):
                raise ValueError('invalid HMM filtering boundary')
            training.append(list(active_boundary))
            filtering.append(list(initial))
        fits = fits.copy()
        fits['training_end_posterior'] = training
        fits['candidate_training_end_posterior'] = attempts
        fits['filter_initial_posterior'] = filtering
        fits['attempted_seeds'] = [list(module.SEEDS) for _ in range(len(fits))]
        fits['retained_previous_fit'] = fits.status.ne('ok')
        return states.reset_index(drop=True), fits.reset_index(drop=True)
    except (ValueError, KeyError, TypeError) as error:
        raise ResearchError('STATE_BUILD', str(error)) from error


def conditional_probabilities(reference, states: pd.DataFrame, dates: np.ndarray, day: int) -> np.ndarray:
    """252 returns ENDING at day pair with START states day-252..day-1.

Current state day conditions the original scenario_weights mixture. No shifted
end-of-interval state, missing-state fill, or post-day state is used.
"""
    ds = _date_axis(dates)
    if not isinstance(day, (int, np.integer)) or not 252 <= day < len(ds):
        raise ResearchError('STATE_HISTORY', '252 intervals require 253 dated states')
    indexed = _dated(states)
    p = indexed.reindex(ds[day-252:day+1])[list(PROBABILITIES)].to_numpy(float)
    if not _valid_probabilities(p):
        raise ResearchError('STATE_HISTORY', 'missing/incomplete point-in-time state or invalid probability')
    weights = np.asarray(reference.regime.scenario_weights(p, 252, 252, .5, 4.), float)
    if (weights.shape != (252,) or not np.isfinite(weights).all() or
            not np.isclose(weights.sum(), 1., rtol=0., atol=1e-12) or
            (weights < .5 / 252 - 1e-12).any() or (weights > 4. / 252 + 1e-12).any()):
        raise ResearchError('STATE_PROBABILITY', 'conditional probability normalization/floor/cap failed')
    weights = weights.copy()
    weights.setflags(write=False)
    return weights
