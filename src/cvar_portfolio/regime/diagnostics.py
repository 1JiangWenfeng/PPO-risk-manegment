"""Economic state mapping and regime diagnostics (design §8.1, §18).

Two public objects:

* :func:`map_states_economically` turns raw three-state ids (an HMM numbering,
  or rule ids) into the frozen economic labels ``low`` / ``normal`` / ``stress``
  using the state-conditional training means and the fixed §8.1 risk score;
* :func:`diagnose` summarises a realised state sequence: occupancy, mean
  duration, the row-stochastic transition matrix, state-conditional feature
  means and the same risk-order score, with :meth:`RegimeDiagnostics.to_frames`
  returning Polars frames for the audit tables.

Both functions are pure: they never mutate their inputs and never fit anything.

Naming
------
The risk score needs six features. They are looked up through
:data:`RISK_FEATURE_ALIASES`, so the canonical ``market.py`` names work as well
as the short forms used in ad-hoc studies. A missing feature raises
:class:`StateMappingError` naming the role and every accepted spelling -- the
score is never silently re-weighted.

Sign convention
---------------
``drawdown_60`` must be the non-positive drawdown ``NAV_t / max(NAV) - 1`` of
:func:`cvar_portfolio.features.market.build_weekly_market_features`. The score
subtracts its z-value, so the deeper the drawdown the higher the risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import polars as pl

from ..config import STATE_NAMES

__all__ = [
    "RISK_FEATURE_ALIASES",
    "SCORE_WEIGHTS",
    "STATE_ORDER",
    "RegimeDiagnostics",
    "StateMap",
    "StateMappingError",
    "diagnose",
    "map_states_economically",
]

#: Ascending-risk label order fixed by ``configs/main.yaml`` (``states.names``).
STATE_ORDER: tuple[str, ...] = tuple(STATE_NAMES)

#: Accepted spellings of each score input, canonical name first.
RISK_FEATURE_ALIASES: Mapping[str, tuple[str, ...]] = {
    "volatility_20": ("mkt_vol_20", "vol_20", "market_vol_20"),
    "drawdown_60": ("mkt_dd_60", "dd_60", "mkt_drawdown_60", "drawdown_60"),
    "extreme_decline": (
        "mkt_extreme_decline_5",
        "extreme_decline_5",
        "mkt_extreme_decline",
        "extreme_decline",
    ),
    "dispersion": ("mkt_dispersion_5", "dispersion_5", "mkt_dispersion", "dispersion"),
    "return_5": ("mkt_ret_5", "ret_5", "mkt_return_5", "return_5"),
    "advance_share": (
        "mkt_advance_share_5",
        "advance_share_5",
        "mkt_advance_share",
        "advance_share",
    ),
}

#: Weights of the frozen §8.1 composite risk score.
SCORE_WEIGHTS: Mapping[str, float] = {
    "volatility_20": 1.0,
    "drawdown_60": -1.0,
    "extreme_decline": 1.0,
    "dispersion": 1.0,
    "return_5": -1.0,
    "advance_share": -1.0,
}

#: Population z-score of three values below this relative scale is noise.
_ZERO_SCALE_EPSILON = 1.0e-12


class StateMappingError(ValueError):
    """Raised when raw states cannot be mapped to the three economic labels."""


@dataclass(frozen=True, slots=True)
class StateMap:
    """Raw state id -> economic label, with the evidence behind the mapping.

    Attributes:
        labels: ``raw id -> 'low' | 'normal' | 'stress'``.
        scores: ``raw id -> composite risk score`` (higher is riskier).
        conditional_means: ``raw id -> {feature: training-window mean}``.
        feature_names: the feature order supplied by the caller.
    """

    labels: Mapping[int, str]
    scores: Mapping[int, float]
    conditional_means: Mapping[int, Mapping[str, float]]
    feature_names: tuple[str, ...]

    def label_for(self, raw_state: int) -> str:
        """Return the economic label of ``raw_state``."""
        try:
            return self.labels[int(raw_state)]
        except KeyError:
            raise StateMappingError(
                f"raw state {raw_state!r} was not part of the fitted mapping "
                f"{sorted(self.labels)}"
            ) from None

    def as_frame(self) -> pl.DataFrame:
        """Return one row per raw state (id, label, score, means)."""
        rows = []
        for raw_state in sorted(self.labels):
            rows.append(
                {
                    "raw_state": raw_state,
                    "state": self.labels[raw_state],
                    "risk_score": self.scores[raw_state],
                    **self.conditional_means[raw_state],
                }
            )
        return pl.DataFrame(rows)


def _resolve_feature(role: str, feature_names: Sequence[str]) -> str:
    available = set(feature_names)
    for candidate in RISK_FEATURE_ALIASES[role]:
        if candidate in available:
            return candidate
    raise StateMappingError(
        f"the risk score requires the {role!r} feature, accepted under any of "
        f"{list(RISK_FEATURE_ALIASES[role])}, but none is present in "
        f"{list(feature_names)}"
    )


def _state_means(
    raw: np.ndarray, features: np.ndarray, raw_states: Sequence[int]
) -> np.ndarray:
    """Training-window conditional mean of every feature for every raw state."""
    means = np.empty((len(raw_states), features.shape[1]), dtype=float)
    for row, state in enumerate(raw_states):
        block = features[raw == state]
        for column in range(features.shape[1]):
            values = block[:, column]
            values = values[np.isfinite(values)]
            if values.size == 0:
                raise StateMappingError(
                    "raw state "
                    f"{int(state)} has no finite value for feature "
                    f"{column}; the economic mapping needs every state mean"
                )
            means[row, column] = float(values.mean())
    return means


def _standardize_across_states(means: np.ndarray) -> np.ndarray:
    """Population z-score of the state means, feature by feature."""
    centred = means - means.mean(axis=0, keepdims=True)
    scale = means.std(axis=0, ddof=0, keepdims=True)
    tolerance = _ZERO_SCALE_EPSILON * (1.0 + np.abs(means.mean(axis=0, keepdims=True)))
    degenerate = (scale <= tolerance) | ~np.isfinite(scale)
    safe_scale = np.where(degenerate, 1.0, scale)
    return np.where(degenerate, 0.0, centred / safe_scale)


def map_states_economically(
    raw_states: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
) -> StateMap:
    """Map raw three-state ids to ``low`` / ``normal`` / ``stress``.

    Args:
        raw_states: Integer array of length ``n_dates``; arbitrary numbering.
        features: ``(n_dates, n_features)`` matrix of market features aligned
            with ``raw_states``. Non-finite entries are skipped when a state
            mean is formed.
        feature_names: Column names of ``features``; the six score inputs are
            looked up through :data:`RISK_FEATURE_ALIASES`.

    Returns:
        A :class:`StateMap` with the labels, composite scores and
        state-conditional means. The mapping depends only on each state's own
        means, so permuting the raw ids leaves the economic labels unchanged.

    Raises:
        StateMappingError: On a shape mismatch, on anything other than exactly
            three states, when a state has no finite value for a feature, or
            when one of the six score features is missing.
    """
    raw = np.asarray(raw_states)
    matrix = np.asarray(features, dtype=float)
    names = list(feature_names)

    if raw.ndim != 1:
        raise StateMappingError(f"raw_states must be one-dimensional, got {raw.shape}")
    if matrix.ndim != 2:
        raise StateMappingError(f"features must be two-dimensional, got {matrix.shape}")
    if not np.issubdtype(raw.dtype, np.integer):
        raise StateMappingError(
            f"raw_states must be an integer array, got dtype {raw.dtype}"
        )
    if matrix.shape[0] != raw.size:
        raise StateMappingError(
            f"features has {matrix.shape[0]} rows but raw_states has {raw.size}"
        )
    if matrix.shape[1] != len(names):
        raise StateMappingError(
            f"features has {matrix.shape[1]} columns but {len(names)} feature "
            "names were given"
        )
    if len(set(names)) != len(names):
        raise StateMappingError("feature_names must not contain duplicates")

    raw_values = np.unique(raw)
    if raw_values.size != len(STATE_ORDER):
        raise StateMappingError(
            f"expected exactly {len(STATE_ORDER)} raw states, found "
            f"{raw_values.size}: {raw_values.tolist()}"
        )
    raw_states_ordered = [int(value) for value in raw_values.tolist()]

    columns = {name: index for index, name in enumerate(names)}
    score_columns = {
        role: columns[_resolve_feature(role, names)] for role in SCORE_WEIGHTS
    }

    means = _state_means(raw, matrix, raw_states_ordered)
    z = _standardize_across_states(means)

    scores: dict[int, float] = {}
    conditional: dict[int, dict[str, float]] = {}
    for row, state in enumerate(raw_states_ordered):
        score = 0.0
        for role, weight in SCORE_WEIGHTS.items():
            score += weight * float(z[row, score_columns[role]])
        scores[state] = score
        conditional[state] = {
            name: float(means[row, index]) for index, name in enumerate(names)
        }

    ordered = _order_by_risk(scores, conditional, names)
    labels = {
        ordered[0]: STATE_ORDER[2],  # highest score -> stress
        ordered[1]: STATE_ORDER[1],  # middle -> normal
        ordered[2]: STATE_ORDER[0],  # lowest score -> low
    }
    return StateMap(
        labels=labels,
        scores=scores,
        conditional_means=conditional,
        feature_names=tuple(names),
    )


def _order_by_risk(
    scores: Mapping[int, float],
    conditional: Mapping[int, Mapping[str, float]],
    names: Sequence[str],
) -> list[int]:
    """Order raw states from riskiest to safest, deterministically.

    Ties on the score are broken by the state means themselves (descending, in
    feature order), so the ordering never depends on the raw numbering.
    """

    def key(raw_state: int) -> tuple[float, tuple[float, ...]]:
        means = conditional[raw_state]
        return (-scores[raw_state], tuple(-means[name] for name in names))

    return sorted(scores, key=key)


@dataclass(frozen=True, slots=True, eq=False)
class RegimeDiagnostics:
    """Summary of a realised state sequence (design §8.1, §18).

    Attributes:
        states: Ascending-risk label order (``low``, ``normal``, ``stress``).
        occupancy: Share of dates in each state; sums to 1.
        mean_duration: Mean run length per state (NaN when never observed).
        transition_matrix: Row-stochastic ``states x states`` matrix; a state
            with no observed departure keeps a self loop so every row sums to 1.
        conditional_means: ``label -> {feature: mean}`` over the dates of that
            state (NaN when the state is never observed).
        risk_score: ``label -> composite score`` from the :class:`StateMap`.
        feature_names: Feature order of ``conditional_means``.
        n_dates: Number of dates in the sequence.
    """

    states: tuple[str, ...]
    occupancy: Mapping[str, float]
    mean_duration: Mapping[str, float]
    transition_matrix: np.ndarray
    conditional_means: Mapping[str, Mapping[str, float]]
    risk_score: Mapping[str, float]
    feature_names: tuple[str, ...]
    n_dates: int

    def to_frames(self) -> dict[str, pl.DataFrame]:
        """Return Polars frames for the occupancy, transition and mean tables."""
        occupancy = pl.DataFrame(
            {
                "state": list(self.states),
                "occupancy": [self.occupancy[state] for state in self.states],
                "mean_duration": [self.mean_duration[state] for state in self.states],
                "risk_score": [self.risk_score[state] for state in self.states],
            }
        )
        transition = pl.DataFrame(
            {
                "from_state": [
                    state for state in self.states for _ in self.states
                ],
                "to_state": [state for _ in self.states for state in self.states],
                "probability": self.transition_matrix.reshape(-1).tolist(),
            }
        )
        conditional = pl.DataFrame(
            [
                {
                    "state": state,
                    **{name: self.conditional_means[state][name] for name in self.feature_names},
                }
                for state in self.states
            ]
        )
        return {
            "occupancy": occupancy,
            "transition": transition,
            "conditional_means": conditional,
        }


def _run_lengths(labels: list[str]) -> dict[str, list[int]]:
    durations: dict[str, list[int]] = {state: [] for state in STATE_ORDER}
    if not labels:
        return durations
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            durations.setdefault(labels[start], []).append(index - start)
            start = index
    return durations


def diagnose(
    states: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    state_map: StateMap,
) -> RegimeDiagnostics:
    """Summarise a realised raw state sequence under an economic mapping.

    Args:
        states: Integer raw state ids, one per date (e.g. HMM Viterbi path or
            filtered arg-max).
        features: ``(n_dates, n_features)`` market feature matrix.
        feature_names: Column names of ``features``.
        state_map: Mapping produced by :func:`map_states_economically`; every
            raw state present in ``states`` must be covered.

    Returns:
        A :class:`RegimeDiagnostics` with occupancy, mean duration, the
        row-stochastic transition matrix, state-conditional feature means and
        the risk-order score per economic label.

    Raises:
        StateMappingError: On a shape mismatch or a raw state missing from
            ``state_map``.
    """
    raw = np.asarray(states)
    matrix = np.asarray(features, dtype=float)
    names = list(feature_names)
    if raw.ndim != 1:
        raise StateMappingError(f"states must be one-dimensional, got {raw.shape}")
    if matrix.ndim != 2 or matrix.shape[0] != raw.size:
        raise StateMappingError(
            f"features shape {matrix.shape} does not align with {raw.size} states"
        )
    if matrix.shape[1] != len(names):
        raise StateMappingError(
            f"features has {matrix.shape[1]} columns but {len(names)} names were given"
        )
    if raw.size == 0:
        raise StateMappingError("states must not be empty")

    labels = [state_map.label_for(int(value)) for value in raw.tolist()]
    total = len(labels)

    occupancy = {
        state: sum(label == state for label in labels) / total for state in STATE_ORDER
    }

    runs = _run_lengths(labels)
    mean_duration = {
        state: (float(np.mean(runs[state])) if runs[state] else float("nan"))
        for state in STATE_ORDER
    }

    index = {state: position for position, state in enumerate(STATE_ORDER)}
    counts = np.zeros((len(STATE_ORDER), len(STATE_ORDER)), dtype=float)
    for previous, following in zip(labels[:-1], labels[1:], strict=True):
        counts[index[previous], index[following]] += 1.0
    matrix_out = np.zeros_like(counts)
    for row in range(len(STATE_ORDER)):
        row_total = counts[row].sum()
        if row_total > 0:
            matrix_out[row] = counts[row] / row_total
        else:
            matrix_out[row, row] = 1.0  # unobserved departure: absorbing self loop

    conditional_means: dict[str, dict[str, float]] = {}
    for state in STATE_ORDER:
        mask = np.array([label == state for label in labels])
        if not mask.any():
            conditional_means[state] = {name: float("nan") for name in names}
            continue
        block = matrix[mask]
        summary: dict[str, float] = {}
        for column, name in enumerate(names):
            values = block[:, column]
            values = values[np.isfinite(values)]
            summary[name] = float(values.mean()) if values.size else float("nan")
        conditional_means[state] = summary

    risk_score: dict[str, float] = {}
    for state in STATE_ORDER:
        values = [
            float(score)
            for raw_value, score in state_map.scores.items()
            if state_map.label_for(raw_value) == state
        ]
        risk_score[state] = float(np.mean(values)) if values else float("nan")

    return RegimeDiagnostics(
        states=STATE_ORDER,
        occupancy=occupancy,
        mean_duration=mean_duration,
        transition_matrix=matrix_out,
        conditional_means=conditional_means,
        risk_score=risk_score,
        feature_names=tuple(names),
        n_dates=total,
    )
