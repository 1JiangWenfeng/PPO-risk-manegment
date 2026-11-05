"""Three-state diagonal-Gaussian HMM with forward-only filtering (design §8.1/§8.3).

Why this module exists
----------------------
The design names ``hmmlearn`` (or an equivalent library) for the market-state
model. ``hmmlearn`` is not installed in this environment and, per the project
rules, no package may be installed for this task. Design §19 explicitly allows
an equivalent implementation "as long as the mathematical problem and time
boundaries are unchanged", so this module implements that same object directly
in NumPy/SciPy:

* ``n_states`` (3) states, a full row-stochastic transition matrix, a start
  distribution and **diagonal** Gaussian emissions;
* Baum-Welch (EM) estimation with multiple **fixed** seeds -- the seed list
  comes from ``config.hmm.seeds``;
* selection of the fit with the highest training log-likelihood among the fits
  where every state occupies at least :data:`MIN_STATE_OCCUPANCY` (1%) of the
  training rows;
* convergence on the relative log-likelihood change (``tolerance``), with a hard
  iteration cap (``max_iterations``); both are implementer defaults
  (design §21) that a future ``HmmConfig`` field can override;
* :func:`filter_probabilities` performs **forward filtering only** (normalised
  alpha recursion, log space). The emitted distribution for date ``t`` is
  ``P(state_t | observations_1..t)`` -- never a smoothed posterior
  ``P(state_t | observations_1..T)``, which would leak future information into
  historical features (design §6, §16).

Point-in-time contract
----------------------
Filtering is causal, so computing the prefix ``observations[:k]`` and reading
row ``k-1`` yields exactly the same numbers as filtering the full sequence.
``initial_state`` lets a frozen model continue filtering a new month from the
filtered distribution at the end of its training window, which is how the
monthly walk-forward in :mod:`cvar_portfolio.regime.walkforward` emits
probabilities without re-fitting inside the month.

Degenerate fits
---------------
A fit is *rejected* (never silently used) when its parameters are non-finite,
when fewer than three states reach the occupancy floor, or when EM does not
converge. The rejection reason is recorded in :class:`HMMFitAudit` and
:func:`select_regime_model` applies the design §8.3 chain: previous valid fit,
then the rule baseline (the caller supplies the one-hot rule probabilities).

Determinism
-----------
Only ``numpy.random.default_rng(seed)`` drives the initialisation, so two calls
with the same seed and the same data produce bit-identical parameters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.special import logsumexp

from ..config import HmmConfig
from ..contracts import DataContractError
from ..features.market import MARKET_FEATURE_NAMES

if TYPE_CHECKING:  # pragma: no cover - typing only, pandas stays optional
    import pandas as pd

__all__ = [
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_SEEDS",
    "DEFAULT_TOLERANCE",
    "FittedRegimeModel",
    "HMMFitAudit",
    "MIN_STATE_OCCUPANCY",
    "RegimeSelection",
    "filter_probabilities",
    "fit_hmm",
    "select_regime_model",
]

#: Seeds used when a config carries none (``configs/main.yaml`` has 7/17/27).
DEFAULT_SEEDS: tuple[int, ...] = (7, 17, 27)

#: EM iteration cap per seed (implementer default, design §21).
DEFAULT_MAX_ITERATIONS = 200

#: Relative log-likelihood change below which EM is declared converged.
DEFAULT_TOLERANCE = 1.0e-6

#: Every state must own at least this share of the hard-decoded training rows.
MIN_STATE_OCCUPANCY = 0.01

#: Diagonal-variance floor; a state that collapses onto a point stays finite.
VARIANCE_FLOOR = 1.0e-6

#: Transition-floor: keeps ``log`` finite for transitions EM has zeroed.
TRANSITION_FLOOR = 1.0e-12

#: Only diagonal covariance is implemented (design §8.3).
SUPPORTED_COVARIANCE_TYPE = "diag"

#: Source labels of :func:`select_regime_model` (design §8.3 fallback order).
SOURCE_HMM = "hmm"
SOURCE_PREVIOUS = "previous_model"
SOURCE_RULE = "rule_baseline"


class _InfeasibleSequence(RuntimeError):
    """Raised when a sequence has zero likelihood under the current parameters."""


# --------------------------------------------------------------------------- #
# Public records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class HMMFitAudit:
    """Everything needed to audit one fitted model (design §8.3, §15.3).

    Attributes:
        n_observations: Training rows used by the fit.
        seeds: Seeds tried, in configuration order.
        seed_log_likelihoods: Final training log-likelihood per seed (NaN when
            the seed produced an infeasible sequence).
        seed_iterations: EM iterations performed per seed.
        seed_converged: Convergence flag per seed.
        seed_rejections: Rejection reason per seed, ``None`` when accepted.
        chosen_seed: Seed of the model that was kept.
        iterations: EM iterations of the kept fit.
        converged: Convergence flag of the kept fit.
        log_likelihood: Final training log-likelihood of the kept fit.
        log_likelihood_history: Log-likelihood of every EM iteration of the kept
            fit; non-decreasing by construction.
        occupancy: Hard-decoded training occupancy per raw state (sums to 1).
        rejection_reason: ``None`` when the kept fit is usable, otherwise the
            documented reason (``non_finite_parameters``,
            ``state_occupancy_below_min:<min>``, ``not_converged``).
    """

    n_observations: int
    seeds: tuple[int, ...]
    seed_log_likelihoods: tuple[float, ...]
    seed_iterations: tuple[int, ...]
    seed_converged: tuple[bool, ...]
    seed_rejections: tuple[str | None, ...]
    chosen_seed: int
    iterations: int
    converged: bool
    log_likelihood: float
    log_likelihood_history: tuple[float, ...]
    occupancy: tuple[float, ...]
    rejection_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable audit record."""
        return {
            "n_observations": self.n_observations,
            "seeds": list(self.seeds),
            "seed_log_likelihoods": [
                None if not np.isfinite(value) else float(value)
                for value in self.seed_log_likelihoods
            ],
            "seed_iterations": list(self.seed_iterations),
            "seed_converged": list(self.seed_converged),
            "seed_rejections": list(self.seed_rejections),
            "chosen_seed": self.chosen_seed,
            "iterations": self.iterations,
            "converged": self.converged,
            "log_likelihood": float(self.log_likelihood),
            "occupancy": list(self.occupancy),
            "rejection_reason": self.rejection_reason,
        }


@dataclass(frozen=True, slots=True, eq=False)
class FittedRegimeModel:
    """A fitted three-state Gaussian HMM.

    ``variances`` holds the diagonal of each state covariance (design §8.3:
    diagonal covariance for small-sample stability). ``transition[i, j]`` is
    ``P(state_t = j | state_{t-1} = i)``.

    Equality is intentionally disabled (NumPy arrays); compare parameters with
    :func:`numpy.array_equal` on the individual fields.
    """

    n_states: int
    n_features: int
    feature_names: tuple[str, ...]
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    start_probabilities: np.ndarray
    audit: HMMFitAudit

    @property
    def accepted(self) -> bool:
        """True when the fit passed every degeneracy check (design §8.3)."""
        return self.audit.rejection_reason is None

    @property
    def covariances(self) -> np.ndarray:
        """Diagonal covariance per state, shape ``(n_states, n_features)``."""
        return self.variances

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary (parameters + audit)."""
        return {
            "n_states": self.n_states,
            "n_features": self.n_features,
            "feature_names": list(self.feature_names),
            "transition": self.transition.tolist(),
            "means": self.means.tolist(),
            "variances": self.variances.tolist(),
            "start_probabilities": self.start_probabilities.tolist(),
            "audit": self.audit.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class RegimeSelection:
    """Outcome of the design §8.3 fallback chain for one model version.

    Attributes:
        source: ``hmm`` (candidate accepted), ``previous_model`` (candidate
            rejected, the last valid fit is reused) or ``rule_baseline`` (no
            valid fit exists; the caller emits the rule one-hot probabilities).
        model: The model to use; ``None`` for ``rule_baseline``.
        reason: Why the candidate was rejected; ``None`` when accepted.
    """

    source: str
    model: FittedRegimeModel | None
    reason: str | None


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def _to_pandas(train: Any) -> "pd.DataFrame":
    import pandas as pd

    if isinstance(train, pd.DataFrame):
        frame = train
    elif isinstance(train, pl.DataFrame):
        frame = train.to_pandas()
    elif isinstance(train, np.ndarray):
        array = np.asarray(train, dtype=float)
        if array.ndim != 2:
            raise ValueError(f"observations must be two-dimensional, got {array.shape}")
        frame = pd.DataFrame(array, columns=[f"x{index}" for index in range(array.shape[1])])
    else:
        raise TypeError(
            "train must be a pandas or polars DataFrame (or a 2-D numpy array), "
            f"got {type(train).__name__}"
        )
    return frame


def _feature_columns(frame: "pd.DataFrame") -> tuple[Any, ...]:
    """Resolve the modelled features: the frozen nine, else every numeric column."""
    from pandas.api.types import is_numeric_dtype

    present = [name for name in MARKET_FEATURE_NAMES if name in frame.columns]
    if present:
        missing = [name for name in MARKET_FEATURE_NAMES if name not in frame.columns]
        if missing:
            raise DataContractError(
                "train carries only part of the frozen market feature set; missing "
                + ", ".join(missing)
            )
        return tuple(MARKET_FEATURE_NAMES)
    numeric = [column for column in frame.columns if is_numeric_dtype(frame[column])]
    if not numeric:
        raise DataContractError(
            "train has no market feature column and no numeric column to model"
        )
    return tuple(numeric)


def _observation_matrix(train: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return the finite ``(n_rows, n_features)`` training matrix and its names."""
    import pandas as pd

    frame = _to_pandas(train)
    columns = _feature_columns(frame)
    selected = frame.loc[:, list(columns)]
    try:
        matrix = selected.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):  # object dtype: coerce, then reject non-finite
        matrix = selected.apply(pd.to_numeric, errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
    if matrix.ndim != 2 or matrix.shape[1] != len(columns):
        raise DataContractError(
            f"could not build a ({frame.shape[0]}, {len(columns)}) observation matrix, "
            f"got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "HMM observations must be finite: "
            f"{int((~np.isfinite(matrix)).any(axis=1).sum())} row(s) contain NaN or inf. "
            "Standardise with the training window and impute nothing (design §8.1)."
        )
    return matrix, tuple(str(column) for column in columns)


# --------------------------------------------------------------------------- #
# Numerical core
# --------------------------------------------------------------------------- #
def _log_emission(
    observations: np.ndarray, means: np.ndarray, variances: np.ndarray
) -> np.ndarray:
    """``log N(x_t; mu_k, diag(var_k))`` for every row and state."""
    log_det = np.sum(np.log(2.0 * np.pi * variances), axis=1)
    difference = observations[:, None, :] - means[None, :, :]
    quadratic = np.sum(difference * difference / variances[None, :, :], axis=2)
    return -0.5 * (log_det[None, :] + quadratic)


def _safe_log(probabilities: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(probabilities)


def _forward(
    log_emission: np.ndarray, log_transition: np.ndarray, log_start: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward recursion in log space; returns ``log alpha`` and scales."""
    n_rows = log_emission.shape[0]
    log_alpha = np.empty_like(log_emission)
    log_scale = np.empty(n_rows, dtype=float)

    log_alpha[0] = log_start + log_emission[0]
    log_scale[0] = float(logsumexp(log_alpha[0]))
    if not np.isfinite(log_scale[0]):
        raise _InfeasibleSequence("first observation has zero likelihood")
    log_alpha[0] -= log_scale[0]

    for index in range(1, n_rows):
        predicted = logsumexp(log_alpha[index - 1][:, None] + log_transition, axis=0)
        log_alpha[index] = predicted + log_emission[index]
        log_scale[index] = float(logsumexp(log_alpha[index]))
        if not np.isfinite(log_scale[index]):
            raise _InfeasibleSequence(f"observation {index} has zero likelihood")
        log_alpha[index] -= log_scale[index]
    return log_alpha, log_scale


def _backward(
    log_emission: np.ndarray, log_transition: np.ndarray, log_scale: np.ndarray
) -> np.ndarray:
    """Scaled backward recursion in log space; returns ``log beta``."""
    n_rows = log_emission.shape[0]
    log_beta = np.zeros_like(log_emission)
    for index in range(n_rows - 2, -1, -1):
        weights = log_emission[index + 1] + log_beta[index + 1] - log_scale[index + 1]
        log_beta[index] = logsumexp(log_transition + weights[None, :], axis=1)
    return log_beta


@dataclass(slots=True)
class _Parameters:
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    start: np.ndarray

    def copy(self) -> "_Parameters":
        return _Parameters(
            transition=self.transition.copy(),
            means=self.means.copy(),
            variances=self.variances.copy(),
            start=self.start.copy(),
        )


@dataclass(slots=True)
class _FitResult:
    parameters: _Parameters
    history: list[float] = field(default_factory=list)
    converged: bool = False
    occupancy: np.ndarray | None = None
    rejection: str | None = None


def _initial_parameters(
    observations: np.ndarray, n_states: int, rng: np.random.Generator
) -> _Parameters:
    """k-means++ style deterministic-per-seed initialisation."""
    n_rows, n_features = observations.shape
    centers = [observations[int(rng.integers(n_rows))]]
    for _ in range(1, n_states):
        distances = np.min(
            [np.sum((observations - center) ** 2, axis=1) for center in centers], axis=0
        )
        total = float(distances.sum())
        if not np.isfinite(total) or total <= 0.0:
            centers.append(observations[int(rng.integers(n_rows))])
        else:
            centers.append(observations[int(rng.choice(n_rows, p=distances / total))])
    centers_array = np.vstack(centers)
    assignments = np.argmin(
        np.sum((observations[:, None, :] - centers_array[None, :, :]) ** 2, axis=2), axis=1
    )

    global_variance = np.maximum(observations.var(axis=0), VARIANCE_FLOOR)
    means = np.empty((n_states, n_features), dtype=float)
    variances = np.empty((n_states, n_features), dtype=float)
    counts = np.empty(n_states, dtype=float)
    for state in range(n_states):
        block = observations[assignments == state]
        counts[state] = float(block.shape[0])
        if block.shape[0] == 0:
            means[state] = centers_array[state]
            variances[state] = global_variance
        else:
            means[state] = block.mean(axis=0)
            variances[state] = np.maximum(block.var(axis=0), VARIANCE_FLOOR)

    # Pseudocount keeps every start probability positive (and its log finite).
    start = (counts + 0.5) / (n_rows + 0.5 * n_states)
    transition = 0.8 * np.eye(n_states) + 0.2 / n_states
    return _Parameters(transition=transition, means=means, variances=variances, start=start)


def _expectation(
    observations: np.ndarray, parameters: _Parameters
) -> tuple[np.ndarray, np.ndarray, float]:
    """E-step: posterior marginals, expected transition counts and log-likelihood."""
    log_emission = _log_emission(observations, parameters.means, parameters.variances)
    log_transition = _safe_log(parameters.transition)
    log_start = _safe_log(parameters.start)
    log_alpha, log_scale = _forward(log_emission, log_transition, log_start)
    log_beta = _backward(log_emission, log_transition, log_scale)

    log_gamma = log_alpha + log_beta
    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    gamma = np.exp(log_gamma)

    log_xi = (
        log_alpha[:-1, :, None]
        + log_transition[None, :, :]
        + (log_emission[1:] + log_beta[1:] - log_scale[1:, None])[:, None, :]
    )
    xi_counts = np.exp(logsumexp(log_xi, axis=0))
    total_log_likelihood = float(np.sum(log_scale))
    return gamma, xi_counts, total_log_likelihood


def _maximise(
    observations: np.ndarray,
    gamma: np.ndarray,
    xi_counts: np.ndarray,
    previous: _Parameters,
) -> _Parameters:
    """M-step: re-estimate start, transition, means and diagonal variances."""
    n_states = gamma.shape[1]
    updated = previous.copy()

    start_counts = gamma[0]
    if np.isfinite(start_counts.sum()) and start_counts.sum() > 0.0:
        updated.start = start_counts / start_counts.sum()

    departure = xi_counts.sum(axis=1)
    for state in range(n_states):
        if np.isfinite(departure[state]) and departure[state] > 0.0:
            updated.transition[state] = xi_counts[state] / departure[state]
    updated.transition = np.maximum(updated.transition, TRANSITION_FLOOR)
    updated.transition /= updated.transition.sum(axis=1, keepdims=True)

    weights = gamma.sum(axis=0)
    for state in range(n_states):
        if not np.isfinite(weights[state]) or weights[state] <= 0.0:
            continue
        mass = gamma[:, state]
        mean = (mass[:, None] * observations).sum(axis=0) / weights[state]
        variance = (mass[:, None] * (observations - mean) ** 2).sum(axis=0) / weights[state]
        updated.means[state] = mean
        updated.variances[state] = np.maximum(variance, VARIANCE_FLOOR)
    return updated


def _relative_change(current: float, previous: float) -> float:
    return abs(current - previous) / max(1.0, abs(previous))


def _fit_seed(
    observations: np.ndarray,
    n_states: int,
    seed: int,
    max_iterations: int,
    tolerance: float,
) -> _FitResult:
    """Run Baum-Welch for one fixed seed; never raises."""
    rng = np.random.default_rng(seed)
    parameters = _initial_parameters(observations, n_states, rng)
    result = _FitResult(parameters=parameters)
    previous_likelihood: float | None = None

    try:
        for _ in range(max_iterations):
            gamma, xi_counts, likelihood = _expectation(observations, parameters)
            result.history.append(likelihood)
            if (
                previous_likelihood is not None
                and _relative_change(likelihood, previous_likelihood) <= tolerance
            ):
                result.converged = True
                break
            parameters = _maximise(observations, gamma, xi_counts, parameters)
            previous_likelihood = likelihood
        else:
            # Iteration cap exhausted: score the final parameters once more.
            gamma, _, likelihood = _expectation(observations, parameters)
            result.history.append(likelihood)
            result.converged = False

        decoded = np.argmax(gamma, axis=1)
        counts = np.bincount(decoded, minlength=n_states).astype(float)
        result.occupancy = counts / counts.sum()
    except _InfeasibleSequence as exc:
        result.rejection = f"zero_likelihood:{exc}"
        result.converged = False
        result.occupancy = np.full(n_states, 1.0 / n_states)
    result.parameters = parameters
    return result


def _rejection_reason(
    result: _FitResult, min_occupancy: float
) -> str | None:
    parameters = result.parameters
    finite = all(
        np.all(np.isfinite(array))
        for array in (
            parameters.transition,
            parameters.means,
            parameters.variances,
            parameters.start,
        )
    )
    if not finite:
        return "non_finite_parameters"
    occupancy = result.occupancy
    if occupancy is None or occupancy.size == 0 or not np.all(np.isfinite(occupancy)):
        return "non_finite_parameters"
    if float(occupancy.min()) < min_occupancy:
        return f"state_occupancy_below_min:{float(occupancy.min()):.6f}"
    if not result.converged:
        return "not_converged"
    return None


def fit_hmm(
    train: "pd.DataFrame",
    config: HmmConfig,
    *,
    min_state_occupancy: float | None = None,
    max_iterations: int | None = None,
    tolerance: float | None = None,
) -> FittedRegimeModel:
    """Fit a three-state diagonal Gaussian HMM by Baum-Welch EM.

    Args:
        train: Standardised training-window market features (design §8.1: the
            z-score uses this window's mean/std only). A pandas or Polars
            ``DataFrame`` with the nine frozen feature names, or any numeric
            matrix for ad-hoc studies. Every value must be finite.
        config: The frozen ``HmmConfig`` (states, covariance type, seeds).
        min_state_occupancy: Override of :data:`MIN_STATE_OCCUPANCY`.
        max_iterations: Override of the iteration cap (otherwise
            ``config.max_iterations`` when present, else
            :data:`DEFAULT_MAX_ITERATIONS`).
        tolerance: Override of the convergence tolerance (otherwise
            ``config.tolerance`` when present, else :data:`DEFAULT_TOLERANCE`).

    Returns:
        The best fit over ``config.seeds``. ``model.accepted`` is False when the
        best fit is degenerate; the reason is in ``model.audit`` and the caller
        must apply :func:`select_regime_model`.

    Raises:
        DataContractError: If only part of the frozen feature set is supplied,
            or no numeric column exists.
        ValueError: If an observation is not finite, or there are fewer rows
            than states.
        NotImplementedError: For any covariance type other than ``diag``.
    """
    if config.covariance_type != SUPPORTED_COVARIANCE_TYPE:
        raise NotImplementedError(
            f"only '{SUPPORTED_COVARIANCE_TYPE}' covariance is implemented "
            f"(design §8.3), got {config.covariance_type!r}"
        )
    n_states = int(config.n_states)
    if n_states < 2:
        raise ValueError(f"n_states must be at least 2, got {n_states}")

    observations, names = _observation_matrix(train)
    if observations.shape[0] < n_states:
        raise ValueError(
            f"need at least n_states ({n_states}) observations, got {observations.shape[0]}"
        )

    seeds = tuple(int(seed) for seed in config.seeds) or DEFAULT_SEEDS
    iterations_cap = int(
        max_iterations
        if max_iterations is not None
        else getattr(config, "max_iterations", DEFAULT_MAX_ITERATIONS)
    )
    relative_tolerance = float(
        tolerance if tolerance is not None else getattr(config, "tolerance", DEFAULT_TOLERANCE)
    )
    occupancy_floor = float(
        min_state_occupancy
        if min_state_occupancy is not None
        else getattr(config, "min_state_occupancy", MIN_STATE_OCCUPANCY)
    )
    if iterations_cap < 1:
        raise ValueError(f"max_iterations must be positive, got {iterations_cap}")
    if not 0.0 < relative_tolerance < 1.0:
        raise ValueError(f"tolerance must be in (0, 1), got {relative_tolerance}")
    if not 0.0 < occupancy_floor <= 1.0:
        raise ValueError(
            f"min_state_occupancy must be in (0, 1], got {occupancy_floor}"
        )

    results = [
        _fit_seed(observations, n_states, seed, iterations_cap, relative_tolerance)
        for seed in seeds
    ]
    reasons = [_rejection_reason(result, occupancy_floor) for result in results]
    accepted = [index for index, reason in enumerate(reasons) if reason is None]
    candidates = accepted or list(range(len(results)))

    def score(index: int) -> tuple[float, int]:
        history = results[index].history
        likelihood = history[-1] if history else float("-inf")
        if not np.isfinite(likelihood):
            likelihood = float("-inf")
        return (likelihood, -index)  # ties break towards the configured order

    chosen = max(candidates, key=score)
    result = results[chosen]
    likelihood_history = tuple(float(value) for value in result.history)
    final_likelihood = likelihood_history[-1] if likelihood_history else float("nan")
    occupancy = result.occupancy
    if occupancy is None:  # pragma: no cover - defensive
        occupancy = np.full(n_states, 1.0 / n_states)

    audit = HMMFitAudit(
        n_observations=int(observations.shape[0]),
        seeds=seeds,
        seed_log_likelihoods=tuple(
            float(item.history[-1]) if item.history else float("nan") for item in results
        ),
        seed_iterations=tuple(len(item.history) for item in results),
        seed_converged=tuple(bool(item.converged) for item in results),
        seed_rejections=tuple(reasons),
        chosen_seed=seeds[chosen],
        iterations=len(likelihood_history),
        converged=bool(result.converged),
        log_likelihood=float(final_likelihood),
        log_likelihood_history=likelihood_history,
        occupancy=tuple(float(value) for value in occupancy),
        rejection_reason=reasons[chosen],
    )
    parameters = result.parameters
    return FittedRegimeModel(
        n_states=n_states,
        n_features=int(observations.shape[1]),
        feature_names=names,
        transition=np.array(parameters.transition, dtype=float, copy=True),
        means=np.array(parameters.means, dtype=float, copy=True),
        variances=np.array(parameters.variances, dtype=float, copy=True),
        start_probabilities=np.array(parameters.start, dtype=float, copy=True),
        audit=audit,
    )


def select_regime_model(
    candidate: FittedRegimeModel, previous: FittedRegimeModel | None
) -> RegimeSelection:
    """Apply the design §8.3 chain to a (possibly degenerate) candidate fit.

    Args:
        candidate: The fit of the current model version.
        previous: The most recent accepted fit, if any.

    Returns:
        ``hmm`` with the candidate when it is accepted; otherwise
        ``previous_model`` with the previous accepted fit, or ``rule_baseline``
        when no accepted fit exists. The rejection reason is always reported.
    """
    if candidate.accepted:
        return RegimeSelection(SOURCE_HMM, candidate, None)
    reason = candidate.audit.rejection_reason
    if previous is not None and previous.accepted:
        return RegimeSelection(SOURCE_PREVIOUS, previous, reason)
    return RegimeSelection(SOURCE_RULE, None, reason)


# --------------------------------------------------------------------------- #
# Forward filtering
# --------------------------------------------------------------------------- #
def filter_probabilities(
    model: FittedRegimeModel,
    observations: np.ndarray,
    initial_state: np.ndarray | None = None,
) -> np.ndarray:
    """Return ``P(state_t | observations_1..t)`` for every row (no smoothing).

    Args:
        model: A fitted (possibly rejected, but parameterised) model.
        observations: ``(n_rows, model.n_features)`` array in the units the
            model was fitted on. A single 1-D row is accepted. Every value must
            be finite.
        initial_state: Optional ``(n_states,)`` distribution used as the prior
            before the first observation; defaults to
            ``model.start_probabilities``. Pass the last filtered row of an
            earlier call to continue filtering with a frozen model.

    Returns:
        ``(n_rows, n_states)`` array of non-negative probabilities whose rows
        sum to 1 (within 1e-9).

    Raises:
        ValueError: On a shape mismatch, a non-finite observation, an invalid
            ``initial_state``, or a sequence with zero likelihood.
    """
    matrix = np.asarray(observations, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(f"observations must be two-dimensional, got {matrix.shape}")
    if matrix.shape[1] != model.n_features:
        raise ValueError(
            f"observations have {matrix.shape[1]} column(s) but the model was fitted "
            f"on {model.n_features} ({list(model.feature_names)})"
        )
    if matrix.shape[0] == 0:
        return np.empty((0, model.n_states), dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            "observations must be finite: filter_probabilities never imputes a "
            "missing market feature (design §8.1)"
        )

    if initial_state is None:
        start = np.asarray(model.start_probabilities, dtype=float)
    else:
        start = np.asarray(initial_state, dtype=float)
        if start.shape != (model.n_states,):
            raise ValueError(
                f"initial_state must have shape ({model.n_states},), got {start.shape}"
            )
        if not np.all(np.isfinite(start)):
            raise ValueError("initial_state must be finite")
        if np.any(start < 0.0):
            raise ValueError("initial_state must be non-negative")
        total = float(start.sum())
        if total <= 0.0:
            raise ValueError("initial_state must have a positive sum")
        start = start / total

    log_emission = _log_emission(matrix, model.means, model.variances)
    try:
        log_alpha, _ = _forward(
            log_emission, _safe_log(model.transition), _safe_log(start)
        )
    except _InfeasibleSequence as exc:
        raise ValueError(f"observations have zero likelihood under the model: {exc}") from exc

    probabilities = np.clip(np.exp(log_alpha), 0.0, None)
    totals = probabilities.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(totals)) or np.any(totals <= 0.0):  # pragma: no cover
        raise ValueError("filtered probabilities degenerated to an all-zero row")
    return probabilities / totals
