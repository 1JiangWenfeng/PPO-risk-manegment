"""Monthly point-in-time regime walk-forward (design §6, §8; plan Task 3).

This coordinator is the **only** API that fits a regime model and emits
probabilities, so the time contract has exactly one implementation.

Model versions
--------------
A new version starts at the first signal date of each calendar month and lives
until the month ends (``model_version`` is the ``YYYY-MM`` key of the row).
For a version whose month starts at ``month_start``:

1. the training window is every usable signal date with
   ``signal_date < month_start`` (strictly earlier -- never the current month);
2. the market features are z-scored with that training window's mean and
   population standard deviation only, clipped to ``[-5, 5]``
   (:mod:`cvar_portfolio.features.market`), and the HMM is fitted on the
   standardised training rows;
3. the training rows are **forward filtered** to obtain the filtered
   distribution at the last training date;
4. every signal date of the month is filtered sequentially from that state,
   using the frozen model and a frozen scaler.

Step 4 is why historical probabilities are point-in-time: each month's rows are
emitted by the model fitted before that month, continuing a forward recursion --
never by a model fitted at the end of a longer window and applied backwards, and
never with a smoothed (forward-backward) posterior. Appending signal dates after
an ``as_of_date`` therefore cannot change any earlier probability; the Stage 2
gate pins that.

The rule baseline (:mod:`cvar_portfolio.regime.rules`) runs for every version
with the same monthly boundary, so its thresholds come from the same training
window as the HMM.

Fallback chain (design §8.3)
----------------------------
``model_source`` records which link of the chain produced the month:

* ``hmm`` -- the current candidate fit was accepted;
* ``previous_model`` -- the candidate was rejected and the last accepted fit is
  reused (with its own scaler, still forward filtered);
* ``rule_baseline`` -- no accepted fit exists (or the month has no usable
  observation), so the one-hot rule probabilities are emitted;
* ``prior_uniform`` -- not even the rule thresholds exist (warm-up months);
  the uninformative ``(1/3, 1/3, 1/3)`` prior is emitted and flagged.

Implementation defaults (design §21)
------------------------------------
``MIN_TRAINING_ROWS = 52``: a version needs at least one year of weekly training
signal dates before an HMM fit is attempted; earlier versions fall back to the
rule baseline. The remaining HMM defaults (seeds, tolerance, iteration cap,
occupancy floor) live in :mod:`cvar_portfolio.regime.hmm`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from ..config import ExperimentConfig
from ..contracts import COL_SIGNAL_DATE, DataContractError
from ..data.calendar import to_date_expr
from ..features.market import (
    MARKET_FEATURE_NAMES,
    MarketFeatureScaling,
    fit_market_feature_scaling,
)
from .diagnostics import STATE_ORDER, StateMap, StateMappingError, map_states_economically
from .hmm import (
    SOURCE_HMM,
    SOURCE_PREVIOUS,
    SOURCE_RULE,
    FittedRegimeModel,
    filter_probabilities,
    fit_hmm,
    select_regime_model,
)
from .rules import (
    COL_RULE_STATE,
    DRAWDOWN_COLUMN,
    VOLATILITY_COLUMN,
    RuleBaselineError,
    rule_probabilities,
)

__all__ = [
    "COL_MODEL_SOURCE",
    "COL_MODEL_VERSION",
    "COL_RULE_STATE",
    "COL_STATE",
    "DIAGNOSTIC_COLUMNS",
    "MIN_TRAINING_ROWS",
    "PROBABILITY_COLUMNS",
    "PROBABILITY_TABLE_COLUMNS",
    "RULE_PROBABILITY_COLUMNS",
    "SOURCE_PRIOR",
    "run_regime_walkforward",
]

COL_MODEL_VERSION = "model_version"
COL_MODEL_SOURCE = "model_source"
COL_STATE = "state"

#: Emitted HMM (or fallback) probabilities, aligned with ``states.names``.
PROBABILITY_COLUMNS: tuple[str, ...] = ("p_low", "p_normal", "p_stress")
#: The parallel rule baseline, same date coverage.
RULE_PROBABILITY_COLUMNS: tuple[str, ...] = (
    "rule_p_low",
    "rule_p_normal",
    "rule_p_stress",
)

#: Emitted "no information" distribution for warm-up rows.
SOURCE_PRIOR = "prior_uniform"
_UNIFORM = (1.0 / len(STATE_ORDER),) * len(STATE_ORDER)
STATE_UNAVAILABLE = "unavailable"

#: Minimum weekly training rows before an HMM fit is attempted.
MIN_TRAINING_ROWS = 52

COL_FALLBACK_REASON = "fallback_reason"
COL_TRAIN_END_DATE = "train_end_date"
COL_N_TRAIN_ROWS = "n_train_rows"
COL_SEEDS_TRIED = "seeds_tried"
COL_CHOSEN_SEED = "chosen_seed"
COL_CONVERGED = "converged"
COL_ITERATIONS = "iterations"
COL_LOG_LIKELIHOOD = "log_likelihood"
COL_OCCUPANCY = ("occupancy_low", "occupancy_normal", "occupancy_stress")
COL_STATE_MAP = "state_map"
COL_RISK_SCORE = ("risk_score_low", "risk_score_normal", "risk_score_stress")
COL_SCALER_JSON = "scaler_json"
COL_RULE_THRESHOLDS = ("vol_p80", "vol_p40", "dd_risk_p80", "dd_risk_p40")
COL_N_RULE_TRAIN_ROWS = "n_rule_train_rows"

PROBABILITY_TABLE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_MODEL_VERSION,
    COL_MODEL_SOURCE,
    *PROBABILITY_COLUMNS,
    COL_STATE,
    *RULE_PROBABILITY_COLUMNS,
    COL_RULE_STATE,
)

DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    COL_MODEL_VERSION,
    "month_start",
    "month_end",
    "first_signal_date",
    "last_signal_date",
    "n_signal_dates",
    COL_MODEL_SOURCE,
    COL_FALLBACK_REASON,
    COL_TRAIN_END_DATE,
    COL_N_TRAIN_ROWS,
    COL_SEEDS_TRIED,
    COL_CHOSEN_SEED,
    COL_CONVERGED,
    COL_ITERATIONS,
    COL_LOG_LIKELIHOOD,
    *COL_OCCUPANCY,
    COL_STATE_MAP,
    *COL_RISK_SCORE,
    COL_SCALER_JSON,
    *COL_RULE_THRESHOLDS,
    COL_N_RULE_TRAIN_ROWS,
)

_REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (COL_SIGNAL_DATE, *MARKET_FEATURE_NAMES)
_RULE_INPUT_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    VOLATILITY_COLUMN,
    DRAWDOWN_COLUMN,
)


@dataclass(frozen=True, slots=True)
class _ActiveModel:
    """The model currently emitting probabilities, with everything it needs."""

    model: FittedRegimeModel
    scaling: MarketFeatureScaling
    state_map: StateMap
    train_end: date
    n_train: int


# --------------------------------------------------------------------------- #
# Input normalisation
# --------------------------------------------------------------------------- #
def _normalize_features(features: pl.DataFrame) -> pl.DataFrame:
    if not isinstance(features, pl.DataFrame):
        raise TypeError(
            f"features must be a polars DataFrame, got {type(features).__name__}"
        )
    missing = [column for column in _REQUIRED_FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise DataContractError(
            "features is missing required column(s): " + ", ".join(missing)
        )
    frame = features.select(*_REQUIRED_FEATURE_COLUMNS).with_columns(
        to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE),
        *[pl.col(name).cast(pl.Float64, strict=False) for name in MARKET_FEATURE_NAMES],
    )
    if frame[COL_SIGNAL_DATE].null_count():
        raise DataContractError("features contains unparsable signal_date value(s)")
    if frame[COL_SIGNAL_DATE].n_unique() != frame.height:
        raise DataContractError("features must have exactly one row per signal_date")
    return frame.sort(COL_SIGNAL_DATE)


def _schedule_dates(schedule: pl.DataFrame, features: pl.DataFrame) -> list[date]:
    if not isinstance(schedule, pl.DataFrame):
        raise TypeError(
            f"schedule must be a polars DataFrame, got {type(schedule).__name__}"
        )
    if COL_SIGNAL_DATE not in schedule.columns:
        raise DataContractError(f"schedule is missing required column {COL_SIGNAL_DATE!r}")
    parsed = schedule.select(to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE))
    if parsed[COL_SIGNAL_DATE].null_count():
        raise DataContractError("schedule contains unparsable signal_date value(s)")
    schedule_dates = sorted(set(parsed[COL_SIGNAL_DATE].to_list()))
    feature_dates = set(features[COL_SIGNAL_DATE].to_list())

    missing = sorted(set(schedule_dates) - feature_dates)
    if missing:
        raise DataContractError(
            f"{len(missing)} schedule date(s) have no market feature row, first "
            f"{missing[0].isoformat()}; market state probabilities cannot be emitted"
        )
    unexpected = sorted(feature_dates - set(schedule_dates))
    if unexpected:
        raise DataContractError(
            f"{len(unexpected)} market feature date(s) are not in the schedule, first "
            f"{unexpected[0].isoformat()}"
        )
    return schedule_dates


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _standardized(scaling: MarketFeatureScaling, frame: pl.DataFrame) -> pl.DataFrame:
    """Apply the frozen scaler; returns the nine feature columns in frozen order."""
    transformed = scaling.transform(frame.select(*_REQUIRED_FEATURE_COLUMNS))
    return transformed.select(*MARKET_FEATURE_NAMES)


def _economic_probabilities(
    probabilities: np.ndarray, state_map: StateMap
) -> np.ndarray:
    """Reorder raw-state columns into ascending ``low`` / ``normal`` / ``stress``."""
    columns = np.zeros((probabilities.shape[0], len(STATE_ORDER)), dtype=float)
    for raw_state, label in state_map.labels.items():
        columns[:, STATE_ORDER.index(label)] += probabilities[:, int(raw_state)]
    return columns


def _occupancy_by_label(
    occupancy: tuple[float, ...], state_map: StateMap
) -> tuple[float, float, float]:
    totals = [0.0] * len(STATE_ORDER)
    for raw_state, label in state_map.labels.items():
        totals[STATE_ORDER.index(label)] += float(occupancy[int(raw_state)])
    return tuple(totals)


def _risk_scores(state_map: StateMap) -> tuple[float, float, float]:
    totals = [0.0] * len(STATE_ORDER)
    for raw_state, label in state_map.labels.items():
        totals[STATE_ORDER.index(label)] = float(state_map.scores[int(raw_state)])
    return tuple(totals)


def _state_map_text(state_map: StateMap) -> str:
    return ";".join(
        f"{raw_state}={state_map.labels[raw_state]}" for raw_state in sorted(state_map.labels)
    )


def _scaler_json(scaling: MarketFeatureScaling) -> str:
    payload = {
        "means": {name: float(value) for name, value in scaling.means.items()},
        "stds": {name: float(value) for name, value in scaling.stds.items()},
    }
    return json.dumps(payload, sort_keys=True)


def _uniform_row() -> list[float]:
    return list(_UNIFORM)


# --------------------------------------------------------------------------- #
# Coordinator
# --------------------------------------------------------------------------- #
def run_regime_walkforward(
    features: pl.DataFrame, schedule: pl.DataFrame, config: ExperimentConfig
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit the regime models month by month and emit point-in-time probabilities.

    Args:
        features: Stage 2 weekly market feature table -- one row per signal date
            with ``signal_date`` and the nine ``MARKET_FEATURE_NAMES``. Rows
            whose features are not all finite are *not* trained on and are
            flagged at emission.
        schedule: Signal dates to emit (a ``signal_date`` column; e.g. the Stage
            1 trading calendar filtered by ``is_signal_date``). It must match
            the ``features`` dates exactly.
        config: Frozen :class:`~cvar_portfolio.config.ExperimentConfig`; the
            ``hmm`` and ``rule_baseline`` sections drive the models.

    Returns:
        ``(probabilities, diagnostics)``.

        ``probabilities`` has one row per signal date, ascending, with
        :data:`PROBABILITY_TABLE_COLUMNS`: the emitted distribution
        (``p_low``/``p_normal``/``p_stress``, always summing to 1), the arg-max
        economic ``state``, the identical-coverage rule baseline
        (``rule_p_*``/``rule_state``), the ``model_version`` (``YYYY-MM``) and
        the ``model_source`` link of the fallback chain that produced the row.

        ``diagnostics`` has one row per model version with
        :data:`DIAGNOSTIC_COLUMNS`: training end date, training row count, seeds
        tried and their outcome, chosen seed, convergence, iterations,
        log-likelihood, per-state occupancy, the raw-to-economic state map, the
        risk scores, the frozen scaler and the rule thresholds.

    Raises:
        DataContractError: On a missing column, an unparsable date, duplicate
            signal dates, or a schedule/feature date mismatch.
        TypeError: If ``features`` or ``schedule`` is not a Polars DataFrame.
    """
    frame = _normalize_features(features)
    dates = _schedule_dates(schedule, frame)

    values = frame.select(*MARKET_FEATURE_NAMES).to_numpy()
    usable = np.isfinite(values).all(axis=1)
    month_keys = [(day.year, day.month) for day in dates]

    positions_by_month: dict[tuple[int, int], list[int]] = {}
    for index, key in enumerate(month_keys):
        positions_by_month.setdefault(key, []).append(index)

    active: _ActiveModel | None = None
    carry: np.ndarray | None = None
    probability_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    rule_inputs = frame.select(*_RULE_INPUT_COLUMNS)

    for key in sorted(positions_by_month):
        month_start = date(key[0], key[1], 1)
        month_positions = positions_by_month[key]
        first_position = month_positions[0]
        train_positions = [
            index for index in range(first_position) if bool(usable[index])
        ]

        # --- rule baseline: same monthly boundary, same training window -----
        try:
            rule_table: pl.DataFrame | None = rule_probabilities(
                rule_inputs, month_start, config.rule_baseline
            )
        except RuleBaselineError:
            rule_table = None

        if rule_table is None:
            rule_probabilities_month = np.full((len(month_positions), len(STATE_ORDER)), np.nan)
            rule_states_month = [STATE_UNAVAILABLE] * len(month_positions)
            thresholds: dict[str, Any] = {name: None for name in COL_RULE_THRESHOLDS}
            n_rule_train: int | None = None
        else:
            month_slice = rule_table.slice(first_position, len(month_positions))
            rule_probabilities_month = month_slice.select(
                ["p_low", "p_normal", "p_stress"]
            ).to_numpy()
            rule_states_month = month_slice[COL_RULE_STATE].to_list()
            first_rule = month_slice.row(0, named=True)
            thresholds = {name: float(first_rule[name]) for name in COL_RULE_THRESHOLDS}
            n_rule_train = int(first_rule[COL_N_RULE_TRAIN_ROWS])

        # --- HMM candidate for this version ---------------------------------
        candidate: FittedRegimeModel | None = None
        scaling: MarketFeatureScaling | None = None
        state_map: StateMap | None = None
        reason: str | None = None

        n_train = len(train_positions)
        if n_train < MIN_TRAINING_ROWS:
            reason = (
                "no_training_rows"
                if n_train == 0
                else f"insufficient_training_rows:{n_train}"
            )
        else:
            raw_train = frame[train_positions]
            scaling = fit_market_feature_scaling(raw_train)
            standardized_train = _standardized(scaling, raw_train)
            candidate = fit_hmm(standardized_train, config.hmm)
            train_probabilities = filter_probabilities(
                candidate, standardized_train.to_numpy()
            )
            raw_states = train_probabilities.argmax(axis=1).astype(int)
            try:
                # The economic mapping reads raw feature means (design §8.1): the
                # risk score is a statement about market magnitudes, not z-values.
                state_map = map_states_economically(
                    raw_states,
                    raw_train.select(*MARKET_FEATURE_NAMES).to_numpy(),
                    list(MARKET_FEATURE_NAMES),
                )
            except StateMappingError as exc:
                reason = f"state_mapping_failed:{exc}"
                state_map = None

        if candidate is not None and state_map is not None:
            selection = select_regime_model(
                candidate, active.model if active is not None else None
            )
            source = selection.source
            if source == SOURCE_HMM and scaling is not None and state_map is not None:
                active = _ActiveModel(
                    model=candidate,
                    scaling=scaling,
                    state_map=state_map,
                    train_end=dates[train_positions[-1]],
                    n_train=n_train,
                )
                carry = train_probabilities[-1]
            elif source == SOURCE_PREVIOUS:
                reason = selection.reason
            elif source == SOURCE_RULE:
                reason = selection.reason
        else:
            if active is not None:
                source = SOURCE_PREVIOUS
            elif rule_table is not None:
                source = SOURCE_RULE
            else:
                source = SOURCE_PRIOR

        # --- emit the month ------------------------------------------------
        month_values_usable = bool(np.all(usable[month_positions]))
        month_economic: np.ndarray | None = None
        if source in (SOURCE_HMM, SOURCE_PREVIOUS) and active is not None:
            if not month_values_usable:
                source = SOURCE_RULE if rule_table is not None else SOURCE_PRIOR
                reason = "month_features_incomplete"
            else:
                month_frame = frame[month_positions]
                standardized_month = _standardized(active.scaling, month_frame).to_numpy()
                month_probabilities = filter_probabilities(
                    active.model, standardized_month, initial_state=carry
                )
                carry = month_probabilities[-1]
                month_economic = _economic_probabilities(
                    month_probabilities, active.state_map
                )

        for offset, position in enumerate(month_positions):
            if month_economic is not None:
                emitted = month_economic[offset]
                state = STATE_ORDER[int(np.argmax(emitted))]
            elif source == SOURCE_RULE and rule_states_month[offset] != STATE_UNAVAILABLE:
                emitted = np.asarray(rule_probabilities_month[offset], dtype=float)
                state = rule_states_month[offset]
            else:
                emitted = np.asarray(_uniform_row(), dtype=float)
                state = STATE_UNAVAILABLE

            rule_row = rule_probabilities_month[offset]
            probability_rows.append(
                {
                    COL_SIGNAL_DATE: dates[position],
                    COL_MODEL_VERSION: f"{key[0]:04d}-{key[1]:02d}",
                    COL_MODEL_SOURCE: source,
                    PROBABILITY_COLUMNS[0]: float(emitted[0]),
                    PROBABILITY_COLUMNS[1]: float(emitted[1]),
                    PROBABILITY_COLUMNS[2]: float(emitted[2]),
                    COL_STATE: state,
                    RULE_PROBABILITY_COLUMNS[0]: (
                        None if not np.isfinite(rule_row[0]) else float(rule_row[0])
                    ),
                    RULE_PROBABILITY_COLUMNS[1]: (
                        None if not np.isfinite(rule_row[1]) else float(rule_row[1])
                    ),
                    RULE_PROBABILITY_COLUMNS[2]: (
                        None if not np.isfinite(rule_row[2]) else float(rule_row[2])
                    ),
                    COL_RULE_STATE: rule_states_month[offset],
                }
            )

        diagnostic_rows.append(
            _diagnostic_row(
                key=key,
                dates=dates,
                month_positions=month_positions,
                train_positions=train_positions,
                source=source,
                reason=reason,
                active=active,
                thresholds=thresholds,
                n_rule_train=n_rule_train,
            )
        )

    probabilities = pl.DataFrame(
        probability_rows,
        schema={
            COL_SIGNAL_DATE: pl.Date,
            COL_MODEL_VERSION: pl.String,
            COL_MODEL_SOURCE: pl.String,
            **{name: pl.Float64 for name in PROBABILITY_COLUMNS},
            COL_STATE: pl.String,
            **{name: pl.Float64 for name in RULE_PROBABILITY_COLUMNS},
            COL_RULE_STATE: pl.String,
        },
    )
    diagnostics = pl.DataFrame(
        diagnostic_rows,
        schema={
            COL_MODEL_VERSION: pl.String,
            "month_start": pl.Date,
            "month_end": pl.Date,
            "first_signal_date": pl.Date,
            "last_signal_date": pl.Date,
            "n_signal_dates": pl.Int64,
            COL_MODEL_SOURCE: pl.String,
            COL_FALLBACK_REASON: pl.String,
            COL_TRAIN_END_DATE: pl.Date,
            COL_N_TRAIN_ROWS: pl.Int64,
            COL_SEEDS_TRIED: pl.String,
            COL_CHOSEN_SEED: pl.Int64,
            COL_CONVERGED: pl.Boolean,
            COL_ITERATIONS: pl.Int64,
            COL_LOG_LIKELIHOOD: pl.Float64,
            **{name: pl.Float64 for name in COL_OCCUPANCY},
            COL_STATE_MAP: pl.String,
            **{name: pl.Float64 for name in COL_RISK_SCORE},
            COL_SCALER_JSON: pl.String,
            **{name: pl.Float64 for name in COL_RULE_THRESHOLDS},
            COL_N_RULE_TRAIN_ROWS: pl.Int64,
        },
    )
    return probabilities, diagnostics


def _diagnostic_row(
    *,
    key: tuple[int, int],
    dates: list[date],
    month_positions: list[int],
    train_positions: list[int],
    source: str,
    reason: str | None,
    active: _ActiveModel | None,
    thresholds: dict[str, Any],
    n_rule_train: int | None,
) -> dict[str, Any]:
    uses_model = source in (SOURCE_HMM, SOURCE_PREVIOUS) and active is not None
    row: dict[str, Any] = {
        COL_MODEL_VERSION: f"{key[0]:04d}-{key[1]:02d}",
        "month_start": date(key[0], key[1], 1),
        "month_end": dates[month_positions[-1]],
        "first_signal_date": dates[month_positions[0]],
        "last_signal_date": dates[month_positions[-1]],
        "n_signal_dates": len(month_positions),
        COL_MODEL_SOURCE: source,
        COL_FALLBACK_REASON: reason,
        COL_TRAIN_END_DATE: dates[train_positions[-1]] if train_positions else None,
        COL_N_TRAIN_ROWS: len(train_positions),
        COL_SEEDS_TRIED: ",".join(str(seed) for seed in active.model.audit.seeds)
        if uses_model
        else None,
        COL_CHOSEN_SEED: active.model.audit.chosen_seed if uses_model else None,
        COL_CONVERGED: active.model.audit.converged if uses_model else None,
        COL_ITERATIONS: active.model.audit.iterations if uses_model else None,
        COL_LOG_LIKELIHOOD: active.model.audit.log_likelihood if uses_model else None,
        COL_STATE_MAP: _state_map_text(active.state_map) if uses_model else None,
        COL_SCALER_JSON: _scaler_json(active.scaling) if uses_model else None,
        **{
            name: None
            for name in (*COL_OCCUPANCY, *COL_RISK_SCORE)
        },
        **thresholds,
        COL_N_RULE_TRAIN_ROWS: n_rule_train,
    }
    if uses_model:
        occupancy = _occupancy_by_label(active.model.audit.occupancy, active.state_map)
        scores = _risk_scores(active.state_map)
        for name, value in zip(COL_OCCUPANCY, occupancy, strict=True):
            row[name] = float(value)
        for name, value in zip(COL_RISK_SCORE, scores, strict=True):
            row[name] = float(value)
    return row
