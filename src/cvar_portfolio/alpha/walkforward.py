"""Monthly point-in-time alpha walk-forward over the validation folds (design §6, §10.2).

This coordinator is the **only** API that fits an alpha model and emits
validation scores, so the retraining time contract has exactly one
implementation.

Monthly model versions
----------------------
Inside a validation year a new model version starts at the **first signal date
of each calendar month** and keeps its parameters frozen until the month ends
(``model_version`` is ``<model_id>:<YYYY-MM>``). For a version whose month
starts at ``month_first_signal``:

1. the training panel is ``dataset.training_slice(month_first_signal,
   max_years)``; it already excludes every label whose ``exit_date`` is not
   strictly earlier than the cutoff and truncates the window to the trailing
   ``max_years`` calendar years (six in the frozen configuration). The cutoff
   rule is re-asserted on the returned frame before each fit and a violation
   raises instead of silently training on a partly unrealized label;
2. one model per seed of :class:`AlphaModelSpec` is fitted on that panel;
3. the raw scores of the seeds are averaged and turned into the shared
   within-date percentile layout (:func:`~cvar_portfolio.alpha.base.score_frame`),
   stamped with the version id;
4. every validation signal date of the month receives exactly one row per
   ``ts_code``.

Final-test guard
----------------
No fit of the validation walk-forward may see a signal date at or after
``config.folds.final_test_start`` (2024-01-01). The guard runs on the training
slice *and* on the validation dates handed in, so a mis-specified fold schedule
cannot leak the locked test period into an alpha selection artifact (design §16,
AGENTS.md §4.3).

:func:`run_alpha_final_test` is the one exception, and only behind
``allow_final_test=True``: it scores the locked window with the *same* monthly
model construction, training each version on the labels that are fully realized
before that month's first scoring date -- the monthly retraining design §10.2
permits inside the test period. The caller cannot widen or shift the window:
``start``/``end`` must equal ``config.folds.final_test_start``/``_end``. Both
entry points run the same monthly loop (:func:`_run_monthly_versions`), so the
retraining contract has exactly one implementation.

Diagnostics
-----------
:attr:`ScoreArtifact.versions` records one row per model version (training end
date, row/group counts, realized label exit, config hash, model id, best
iteration, seeds). :attr:`ScoreArtifact.group_diagnostics` records one
row per scored signal date (query group size, score spread, training size).
Neither frame is used for model selection; they exist so every score row can be
traced back to the fit that produced it.

Both tables are *content-only*: they are serialised into hashed stage artifacts
that runs with the same stage key share, so no wall-clock field may enter them.
Retraining time stays in memory on :attr:`ScoreArtifact.runtime_seconds` and is
persisted by the pipeline in its own non-hashed ``timings.json`` sidecar.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl

from ..config import (
    AlphaModelConfig,
    ExperimentConfig,
    canonical_json,
)
from ..contracts import (
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SCORE_PERCENTILE,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    DataContractError,
)
from .base import COL_MODEL_ID, COL_RAW_SCORE, score_frame
from .dataset import AlphaDataset, TemporalFold
from .lambdarank import LambdaRankModel
from .regression import RegressionModel

__all__ = [
    "ALPHA_MODEL_NAMES",
    "AlphaModelSpec",
    "COL_CONFIG_HASH",
    "COL_FOLD",
    "COL_MODEL_VERSION",
    "COL_TRAIN_END_DATE",
    "FINAL_TEST_FOLD",
    "GROUP_DIAGNOSTIC_COLUMNS",
    "SCORE_TABLE_COLUMNS",
    "ScoreArtifact",
    "VERSION_COLUMNS",
    "run_alpha_final_test",
    "run_alpha_walkforward",
]

#: Model names this coordinator can retrain. The fixed-factor baseline has
#: nothing to fit and is evaluated by the Stage 3 factor path directly.
ALPHA_MODEL_NAMES: tuple[str, ...] = ("lambdarank", "regression")

#: ``<model_id>:<YYYY-MM>`` -- one fitted version per calendar month.
COL_MODEL_VERSION = "model_version"
COL_CONFIG_HASH = "config_hash"
COL_TRAIN_END_DATE = "training_end_date"
COL_FOLD = "fold"

#: ``fold`` label of every version fitted by :func:`run_alpha_final_test`; the
#: locked window has no annual folds to attribute a version to.
FINAL_TEST_FOLD = "final_test"

#: Column order of :attr:`ScoreArtifact.scores` (one row per validation key).
SCORE_TABLE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_RAW_SCORE,
    COL_SCORE_PERCENTILE,
    COL_MODEL_ID,
    COL_MODEL_VERSION,
    COL_FOLD,
)

#: Column order of :attr:`ScoreArtifact.versions` (one row per model version).
#: Content-only by contract: the table is written to a hashed, run-shared
#: ``score_versions.parquet``, so a wall-clock column here would make two
#: identical runs differ and a ``--no-resume`` rerun would change the bytes
#: every sibling run hashed. Timing lives in the pipeline's ``timings.json``.
VERSION_COLUMNS: tuple[str, ...] = (
    COL_FOLD,
    COL_MODEL_VERSION,
    COL_MODEL_ID,
    COL_CONFIG_HASH,
    "month_start",
    "first_signal_date",
    "last_signal_date",
    "n_signal_dates",
    "n_scored_rows",
    COL_TRAIN_END_DATE,
    "train_first_signal_date",
    "n_train_rows",
    "n_train_groups",
    "max_label_exit_date",
    "best_iteration",
    "seeds",
)

#: Column order of :attr:`ScoreArtifact.group_diagnostics` (one row per group).
GROUP_DIAGNOSTIC_COLUMNS: tuple[str, ...] = (
    COL_FOLD,
    COL_MODEL_VERSION,
    COL_SIGNAL_DATE,
    "n_rows",
    "raw_score_mean",
    "raw_score_std",
    "n_distinct_raw_scores",
    "n_train_rows",
    "max_label_exit_date",
)

_KEYS: tuple[str, str] = (COL_SIGNAL_DATE, COL_TS_CODE)

_MODEL_CLASSES: dict[str, type] = {
    "lambdarank": LambdaRankModel,
    "regression": RegressionModel,
}

#: Role names accepted by :meth:`AlphaModelSpec.from_config`.
_ROLES: tuple[str, ...] = ("main", "ablation")

#: Characters of the canonical-hash kept in ``config_hash``.
_HASH_CHARS = 16


# --------------------------------------------------------------------------- #
# Model specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class AlphaModelSpec:
    """One candidate alpha configuration to retrain month by month.

    Attributes:
        config: Frozen experiment configuration; its ``folds`` section supplies
            ``max_training_years``/``final_test_start`` and its ``alpha``
            section the frozen search space.
        model: ``"lambdarank"`` (graded relevance) or ``"regression"``
            (continuous executable return). Both are ranked identically after
            scoring, so Top-50 selection is comparable.
        params: One LightGBM parameter set of the configured grid (a candidate
            hyperparameter choice, not a new grid).
        seeds: Random states averaged inside every model version; every seed is
            fitted on the same point-in-time panel.
        feature_names: Optional ordered feature subset; ``None`` uses the
            dataset's full ordered feature list.
    """

    config: ExperimentConfig
    model: str
    params: Mapping[str, float | int]
    seeds: tuple[int, ...] = (7,)
    feature_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, ExperimentConfig):
            raise TypeError(
                f"config must be an ExperimentConfig, got {type(self.config).__name__}"
            )
        if self.model not in ALPHA_MODEL_NAMES:
            raise ValueError(
                f"model must be one of {list(ALPHA_MODEL_NAMES)}, got {self.model!r}"
            )
        if not self.params:
            raise ValueError("params must hold one non-empty LightGBM parameter set")
        for name, value in self.params.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"invalid LightGBM parameter name {name!r}")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"LightGBM parameter {name!r} must be a number, got {value!r}"
                )
        seeds = tuple(self.seeds)
        if not seeds:
            raise ValueError("seeds must not be empty")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"seeds must be unique, got {list(seeds)}")
        object.__setattr__(self, "seeds", seeds)
        if self.feature_names is not None:
            names = tuple(self.feature_names)
            if not names or len(set(names)) != len(names):
                raise ValueError("feature_names must be non-empty and unique")
            object.__setattr__(self, "feature_names", names)

    # -- construction --------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        *,
        role: str = "main",
        params: Mapping[str, float | int] | None = None,
        seeds: Sequence[int] | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> "AlphaModelSpec":
        """Build a spec from ``config.alpha`` and one grid candidate.

        Args:
            config: Frozen experiment configuration.
            role: ``"main"`` uses ``config.alpha.main_model``, ``"ablation"``
                uses ``config.alpha.ablation_model``; this is what the
                ``configs/ablations`` overlays switch.
            params: Candidate parameter set; ``None`` takes the first grid entry
                (the documented default of the frozen search space).
            seeds: Random states; ``None`` takes the configured
                ``random_state`` as the single seed.
            feature_names: Optional ordered feature subset.

        Raises:
            ValueError: On an unknown role or a model the coordinator cannot fit.
        """
        if role not in _ROLES:
            raise ValueError(f"role must be one of {list(_ROLES)}, got {role!r}")
        model_name = (
            config.alpha.main_model if role == "main" else config.alpha.ablation_model
        )
        if model_name not in ALPHA_MODEL_NAMES:
            raise ValueError(
                f"alpha.{role}_model {model_name!r} cannot be retrained by the "
                f"walk-forward coordinator (supported: {list(ALPHA_MODEL_NAMES)})"
            )
        model_config = _model_config(config, model_name)
        return cls(
            config=config,
            model=model_name,
            params=dict(model_config.grid[0] if params is None else params),
            seeds=(
                (model_config.random_state,)
                if seeds is None
                else tuple(int(seed) for seed in seeds)
            ),
            feature_names=None if feature_names is None else tuple(feature_names),
        )

    # -- properties ----------------------------------------------------------
    @property
    def model_config(self) -> AlphaModelConfig:
        return _model_config(self.config, self.model)

    @property
    def max_training_years(self) -> int:
        return self.config.folds.max_training_years

    @property
    def final_test_start(self) -> date:
        return self.config.folds.final_test_start

    @property
    def config_hash(self) -> str:
        """Canonical hash of the model identity (params, seeds, grid settings)."""
        return _digest(self._identity())

    @property
    def model_id(self) -> str:
        """Stable, configuration-derived base id of every fitted version."""
        return f"{self.model}_{self.config_hash[:8]}"

    def _identity(self, feature_names: Sequence[str] | None = None) -> dict[str, Any]:
        model_config = self.model_config
        features = self.feature_names if feature_names is None else feature_names
        return {
            "model": self.model,
            "objective": model_config.objective,
            "params": {name: self.params[name] for name in sorted(self.params)},
            "seeds": list(self.seeds),
            "n_estimators": model_config.n_estimators,
            "early_stopping_rounds": model_config.early_stopping_rounds,
            "label_bins": self.config.alpha.label_bins,
            "label_range": list(self.config.alpha.label_range),
            "features": None if features is None else list(features),
            "max_training_years": self.max_training_years,
            "final_test_start": self.final_test_start,
        }

    def identity_hash(self, feature_names: Sequence[str]) -> str:
        """Canonical hash including the resolved ordered feature list."""
        return _digest(self._identity(feature_names))

    def build_model(self, seed: int):
        """Fresh model instance for ``seed`` with the candidate parameters."""
        params = dict(self.params)
        params["random_state"] = int(seed)
        return _MODEL_CLASSES[self.model](self.config, params=params)


def _model_config(config: ExperimentConfig, model: str) -> AlphaModelConfig:
    if model == "lambdarank":
        return config.alpha.lambdarank
    if model == "regression":
        return config.alpha.regression
    raise ValueError(
        f"no frozen search space for alpha model {model!r}; supported are "
        f"{list(ALPHA_MODEL_NAMES)}"
    )


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = canonical_json(dict(payload)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:_HASH_CHARS]


# --------------------------------------------------------------------------- #
# Score artifact
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ScoreArtifact:
    """Validation scores plus the per-version diagnostics that produced them.

    Attributes:
        model: ``"lambdarank"`` or ``"regression"``.
        model_id: Stable configuration-derived base id of every version.
        config_hash: Canonical hash of the candidate identity and feature list.
        feature_names: Ordered model inputs used by every fit.
        scores: One row per ``(signal_date, ts_code)`` validation key with
            :data:`SCORE_TABLE_COLUMNS` (raw score, within-date percentile,
            model id, model version, fold).
        versions: One row per fitted model version with :data:`VERSION_COLUMNS`;
            content-only, so no wall-clock field is serialised.
        group_diagnostics: One row per scored query group with
            :data:`GROUP_DIAGNOSTIC_COLUMNS`.
        training_end_date: Latest signal date any version trained on. For a
            validation artifact it is strictly earlier than the final-test
            start; a final-test artifact trains inside the window by design.
        max_label_exit_date: Latest label exit date any version trained on.
        dataset_version: Version tag of the scored dataset.
        runtime_seconds: Wall-clock retraining time of the whole walk-forward.
            In-memory diagnostic only: it is not part of any frame, so it never
            reaches a hashed artifact (the pipeline records per-stage timing in
            its non-hashed ``timings.json``).
    """

    model: str
    model_id: str
    config_hash: str
    feature_names: tuple[str, ...]
    scores: pl.DataFrame
    versions: pl.DataFrame
    group_diagnostics: pl.DataFrame
    training_end_date: date
    max_label_exit_date: date
    dataset_version: str
    runtime_seconds: float

    def __post_init__(self) -> None:
        if not self.feature_names:
            raise ValueError("feature_names must not be empty")
        for name, columns in (
            ("scores", SCORE_TABLE_COLUMNS),
            ("versions", VERSION_COLUMNS),
            ("group_diagnostics", GROUP_DIAGNOSTIC_COLUMNS),
        ):
            frame = getattr(self, name)
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                raise DataContractError(
                    f"ScoreArtifact.{name} is missing column(s): " + ", ".join(missing)
                )
        if self.scores.height:
            duplicated = self.scores.select(list(_KEYS)).is_duplicated()
            if bool(duplicated.any()):
                raise DataContractError(
                    "ScoreArtifact.scores holds duplicate (signal_date, ts_code) keys; "
                    "every validation prediction must appear exactly once"
                )

    # -- accessors -----------------------------------------------------------
    @property
    def n_scores(self) -> int:
        return self.scores.height

    @property
    def validation_signal_dates(self) -> tuple[date, ...]:
        return tuple(self.scores[COL_SIGNAL_DATE].unique().sort().to_list())

    @property
    def folds(self) -> tuple[str, ...]:
        return tuple(self.scores[COL_FOLD].unique().sort().to_list())

    def evaluation_frame(self, labels: pl.DataFrame) -> pl.DataFrame:
        """Join the realized labels onto the scores for metric computation.

        Args:
            labels: Frame with ``signal_date``, ``ts_code``, ``relevance_20`` and
                ``forward_vwap_return`` (Stage 1 weekly labels).

        Returns:
            The score table plus the label columns, sorted by
            ``(signal_date, ts_code)``.

        Raises:
            DataContractError: If a label column is missing or a score row has no
                matching label row (a metric computed on a silently smaller
                sample would misstate the validation result).
        """
        if not isinstance(labels, pl.DataFrame):
            raise TypeError(
                f"labels must be a polars DataFrame, got {type(labels).__name__}"
            )
        required = (COL_SIGNAL_DATE, COL_TS_CODE, COL_RELEVANCE_20, COL_FORWARD_VWAP_RETURN)
        missing = [column for column in required if column not in labels.columns]
        if missing:
            raise DataContractError(
                "labels is missing required column(s): " + ", ".join(missing)
            )
        available = [
            column
            for column in required
            if column not in (COL_SIGNAL_DATE, COL_TS_CODE)
        ]
        joined = self.scores.join(
            labels.select(*required), on=list(_KEYS), how="inner"
        )
        if joined.height != self.scores.height:
            raise DataContractError(
                f"{self.scores.height - joined.height} score row(s) have no realized "
                "label; validation metrics cannot be computed on a reduced sample"
            )
        return joined.select(
            *SCORE_TABLE_COLUMNS,
            *[column for column in available if column not in SCORE_TABLE_COLUMNS],
        ).sort(list(_KEYS))


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _month_key(value: date) -> tuple[int, int]:
    return (value.year, value.month)


def _month_label(key: tuple[int, int]) -> str:
    return f"{key[0]:04d}-{key[1]:02d}"


def _month_groups(
    dates: Sequence[date],
) -> dict[tuple[int, int], tuple[date, ...]]:
    """Signal dates grouped by calendar month, each group in date order."""
    grouped: dict[tuple[int, int], list[date]] = {}
    for value in dates:
        grouped.setdefault(_month_key(value), []).append(value)
    return {key: tuple(sorted(values)) for key, values in grouped.items()}


def _months(fold: TemporalFold) -> dict[tuple[int, int], tuple[date, ...]]:
    """Validation signal dates of ``fold`` grouped by calendar month, in order."""
    return _month_groups(fold.validation_signal_dates)


def _subset(dataset: AlphaDataset, dates: Sequence[date]) -> AlphaDataset:
    """Rows of ``dataset`` on ``dates`` as its own date-sorted dataset."""
    frame = dataset.frame.filter(pl.col(COL_SIGNAL_DATE).is_in(list(dates)))
    rle = frame[COL_SIGNAL_DATE].rle()
    return AlphaDataset(
        frame=frame,
        feature_names=dataset.feature_names,
        group_sizes=tuple(int(value) for value in rle.struct.field("len").to_list()),
        group_dates=tuple(rle.struct.field("value").to_list()),
        dataset_version=dataset.dataset_version,
        audit=dataset.audit,
    )


def _with_features(dataset: AlphaDataset, feature_names: Sequence[str]) -> AlphaDataset:
    """Same rows and layout, but declaring ``feature_names`` as the model inputs."""
    if tuple(dataset.feature_names) == tuple(feature_names):
        return dataset
    return AlphaDataset(
        frame=dataset.frame,
        feature_names=tuple(feature_names),
        group_sizes=dataset.group_sizes,
        group_dates=dataset.group_dates,
        dataset_version=dataset.dataset_version,
        audit=dataset.audit,
    )


def _resolved_features(
    dataset: AlphaDataset, spec: AlphaModelSpec
) -> tuple[str, ...]:
    available = tuple(dataset.feature_names)
    if spec.feature_names is None:
        return available
    missing = [name for name in spec.feature_names if name not in available]
    if missing:
        raise DataContractError(
            "the model spec requests feature column(s) the dataset does not hold: "
            + ", ".join(missing)
        )
    return tuple(spec.feature_names)


def _validation_dates(
    folds: Sequence[TemporalFold], final_test_start: date
) -> tuple[date, ...]:
    declared = [value for fold in folds for value in fold.validation_signal_dates]
    dates = tuple(sorted(set(declared)))
    if not dates:
        raise DataContractError("the folds declare no validation signal date")
    if len(declared) != len(dates):
        raise DataContractError(
            "a validation signal date appears in more than one fold; a score row "
            "could not be attributed to a single fold"
        )
    late = [value for value in dates if value >= final_test_start]
    if late:
        raise DataContractError(
            f"{len(late)} validation signal date(s) fall at or after the locked "
            f"final-test start {final_test_start} (first {late[0]}); alpha "
            "selection must never see the final-test period"
        )
    return dates


def _check_training_slice(
    training: AlphaDataset,
    *,
    cutoff: date,
    final_test_start: date,
    context: str,
    allow_final_test: bool = False,
) -> tuple[date, date]:
    """Assert the two time invariants of a fit and return its date bounds.

    Args:
        training: Training panel of the version.
        cutoff: First scoring signal date; every training label must exit
            strictly before it.
        final_test_start: Locked start of the final-test window.
        context: Human-readable location (``fold/month``) for the message.
        allow_final_test: ``True`` only for :func:`run_alpha_final_test`, where
            design §10.2 permits retraining on realized data inside the test
            period. It disables the final-test-start guard and nothing else.

    Returns:
        ``(last_training_signal_date, last_training_label_exit)``.

    Raises:
        DataContractError: If the slice is empty, holds a label that is not
            fully realized before ``cutoff``, or reaches the final-test period
            while the final test may not be scored.
    """
    if training.n_rows == 0:
        raise DataContractError(
            f"{context}: no labelled training row is realized before {cutoff}; "
            "the monthly retrain cannot be fitted"
        )
    last_signal = training.frame[COL_SIGNAL_DATE].max()
    last_exit = training.frame[COL_EXIT_DATE].max()
    if last_signal >= cutoff:
        raise DataContractError(
            f"{context}: training panel reaches signal date {last_signal}, which is "
            f"not strictly earlier than the retraining cutoff {cutoff}"
        )
    if last_exit >= cutoff:
        raise DataContractError(
            f"{context}: a training label exits on {last_exit}, at or after the "
            f"retraining cutoff {cutoff}; its exit VWAP is not yet known"
        )
    if not allow_final_test and last_signal >= final_test_start:
        raise DataContractError(
            f"{context}: training panel reaches signal date {last_signal} inside the "
            f"locked final-test period starting {final_test_start}"
        )
    return last_signal, last_exit


# --------------------------------------------------------------------------- #
# Monthly versions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _MonthUnit:
    """One model version: the fold it is attributed to and its scoring dates."""

    fold: str
    month: tuple[int, int]
    dates: tuple[date, ...]


@dataclass(frozen=True, slots=True)
class _MonthlyScores:
    """Output of the shared monthly loop, before the artifact is assembled."""

    scores: pl.DataFrame
    versions: pl.DataFrame
    group_diagnostics: pl.DataFrame
    training_end_date: date
    max_label_exit_date: date
    runtime_seconds: float


def _validation_units(folds: Sequence[TemporalFold]) -> list[_MonthUnit]:
    """One unit per (fold, calendar month) of the validation schedule."""
    return [
        _MonthUnit(fold=fold.name, month=key, dates=dates)
        for fold in folds
        for key, dates in _months(fold).items()
    ]


def _final_test_units(dates: Sequence[date]) -> list[_MonthUnit]:
    """One unit per calendar month of the locked final-test window."""
    return [
        _MonthUnit(fold=FINAL_TEST_FOLD, month=key, dates=values)
        for key, values in _month_groups(dates).items()
    ]


def _require_monthly_retrain(model_spec: AlphaModelSpec) -> None:
    """Both entry points must retrain on the first signal date of every month."""
    if not model_spec.config.folds.monthly_retrain:
        raise DataContractError(
            "config.folds.monthly_retrain must be true; the validation protocol "
            "retrains on the first signal date of every month (design §10.2)"
        )


def _expected_rows(
    dataset: AlphaDataset, dates: Sequence[date], *, scope: str
) -> int:
    """Number of dataset rows on ``dates``; every one of them must be scored."""
    present = set(dataset.frame[COL_SIGNAL_DATE].unique().to_list())
    absent = [value for value in dates if value not in present]
    if absent:
        raise DataContractError(
            f"{len(absent)} {scope} signal date(s) have no dataset row (first "
            f"{absent[0]}); every {scope} date must be scored"
        )
    return dataset.frame.filter(
        pl.col(COL_SIGNAL_DATE).is_in(list(dates))
    ).height


def _run_monthly_versions(
    dataset: AlphaDataset,
    model_spec: AlphaModelSpec,
    units: Sequence[_MonthUnit],
    *,
    feature_names: tuple[str, ...],
    config_hash: str,
    model_id: str,
    final_test_start: date,
    allow_final_test: bool,
) -> _MonthlyScores:
    """Fit one model version per unit and score that unit's dates.

    This is the single implementation of the monthly retraining contract:
    :func:`run_alpha_walkforward` and :func:`run_alpha_final_test` only differ in
    which units they hand in and whether final-test dates are permitted.

    Args:
        dataset: Full point-in-time panel.
        model_spec: Candidate configuration.
        units: Model versions to fit, in order.
        feature_names: Resolved ordered model inputs.
        config_hash: Hash stamped into every version row.
        model_id: Base id of every version.
        final_test_start: Locked final-test start.
        allow_final_test: ``True`` only for the final-test entry point.

    Raises:
        DataContractError: On a score-count mismatch, a label-realization
            violation or a final-test violation.
    """
    max_years = model_spec.max_training_years
    scored = _with_features(dataset, feature_names)

    score_frames: list[pl.DataFrame] = []
    version_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    training_ends: list[date] = []
    label_exits: list[date] = []
    started = time.perf_counter()

    for unit in units:
        dates = unit.dates
        month_first_signal = dates[0]
        context = f"{unit.fold}/{_month_label(unit.month)}"
        training = _with_features(
            dataset.training_slice(month_first_signal, max_years), feature_names
        )
        last_train_signal, last_label_exit = _check_training_slice(
            training,
            cutoff=month_first_signal,
            final_test_start=final_test_start,
            context=context,
            allow_final_test=allow_final_test,
        )
        month_dataset = _subset(scored, dates)
        version_id = f"{model_id}:{_month_label(unit.month)}"

        averaged: np.ndarray | None = None
        best_iterations: list[int] = []
        for seed in model_spec.seeds:
            model = model_spec.build_model(seed)
            model.fit(training)
            raw = (
                model.score(month_dataset)
                .sort(list(_KEYS))[COL_RAW_SCORE]
                .to_numpy()
                .astype(np.float64, copy=False)
            )
            if raw.size != month_dataset.n_rows:
                raise DataContractError(
                    f"{context}: seed {seed} produced {raw.size} score(s) for "
                    f"{month_dataset.n_rows} row(s)"
                )
            best_iterations.append(int(model.best_iteration))
            averaged = raw if averaged is None else averaged + raw
        assert averaged is not None  # non-empty seeds are validated by the spec
        averaged = averaged / len(model_spec.seeds)

        month_scores = score_frame(
            month_dataset, averaged, model_id
        ).with_columns(
            pl.lit(version_id, dtype=pl.String).alias(COL_MODEL_VERSION),
            pl.lit(unit.fold, dtype=pl.String).alias(COL_FOLD),
        )

        score_frames.append(month_scores.select(list(SCORE_TABLE_COLUMNS)))
        version_rows.append(
            {
                COL_FOLD: unit.fold,
                COL_MODEL_VERSION: version_id,
                COL_MODEL_ID: model_id,
                COL_CONFIG_HASH: config_hash,
                "month_start": date(unit.month[0], unit.month[1], 1),
                "first_signal_date": dates[0],
                "last_signal_date": dates[-1],
                "n_signal_dates": len(dates),
                "n_scored_rows": month_scores.height,
                COL_TRAIN_END_DATE: last_train_signal,
                "train_first_signal_date": training.frame[COL_SIGNAL_DATE].min(),
                "n_train_rows": training.n_rows,
                "n_train_groups": training.n_groups,
                "max_label_exit_date": last_label_exit,
                "best_iteration": max(best_iterations),
                "seeds": ",".join(str(seed) for seed in model_spec.seeds),
            }
        )
        training_ends.append(last_train_signal)
        label_exits.append(last_label_exit)

        per_group = (
            month_scores.group_by(COL_SIGNAL_DATE)
            .agg(
                pl.len().cast(pl.Int64).alias("n_rows"),
                pl.col(COL_RAW_SCORE).mean().alias("raw_score_mean"),
                pl.col(COL_RAW_SCORE).std(ddof=1).alias("raw_score_std"),
                pl.col(COL_RAW_SCORE).n_unique().alias("n_distinct_raw_scores"),
            )
            .sort(COL_SIGNAL_DATE)
            .with_columns(
                pl.lit(unit.fold, dtype=pl.String).alias(COL_FOLD),
                pl.lit(version_id, dtype=pl.String).alias(COL_MODEL_VERSION),
                pl.lit(training.n_rows, dtype=pl.Int64).alias("n_train_rows"),
                pl.lit(last_label_exit, dtype=pl.Date).alias("max_label_exit_date"),
            )
        )
        group_rows.extend(per_group.iter_rows(named=True))

    scores = pl.concat(score_frames, how="vertical").sort(list(_KEYS))
    return _MonthlyScores(
        scores=scores,
        versions=pl.DataFrame(version_rows, schema=_version_schema()),
        group_diagnostics=pl.DataFrame(
            group_rows, schema=_group_schema(), orient="row"
        ).sort([COL_SIGNAL_DATE, COL_MODEL_VERSION]),
        training_end_date=max(training_ends),
        max_label_exit_date=max(label_exits),
        runtime_seconds=float(time.perf_counter() - started),
    )


def _assemble_artifact(
    dataset: AlphaDataset,
    model_spec: AlphaModelSpec,
    monthly: _MonthlyScores,
    *,
    feature_names: tuple[str, ...],
    config_hash: str,
    model_id: str,
    dates: Sequence[date],
    expected_rows: int,
    scope: str,
) -> ScoreArtifact:
    """Check score coverage and build the :class:`ScoreArtifact`.

    Args:
        dataset: Scored dataset (carries the version tag).
        model_spec: Candidate configuration.
        monthly: Output of :func:`_run_monthly_versions`.
        feature_names: Resolved ordered model inputs.
        config_hash: Hash stamped into every version row.
        model_id: Base id of every version.
        dates: Scored signal dates.
        expected_rows: Dataset rows on ``dates``.
        scope: ``"validation"`` or ``"final test"``, used in error messages.

    Raises:
        DataContractError: On a duplicate key or an incomplete score table.
    """
    scores = monthly.scores
    duplicated = scores.select(list(_KEYS)).is_duplicated()
    if bool(duplicated.any()):
        examples = scores.filter(duplicated).head(3).select(list(_KEYS)).rows()
        raise DataContractError(
            f"{int(duplicated.sum())} duplicate (signal_date, ts_code) score row(s), "
            f"first {examples}; every {scope} prediction must appear exactly once"
        )
    if scores.height != expected_rows:
        raise DataContractError(
            f"the walk-forward emitted {scores.height} score row(s) but the dataset "
            f"holds {expected_rows} row(s) on the {len(dates)} {scope} signal date(s); "
            f"every {scope} row must be scored exactly once"
        )
    return ScoreArtifact(
        model=model_spec.model,
        model_id=model_id,
        config_hash=config_hash,
        feature_names=feature_names,
        scores=scores,
        versions=monthly.versions,
        group_diagnostics=monthly.group_diagnostics,
        training_end_date=monthly.training_end_date,
        max_label_exit_date=monthly.max_label_exit_date,
        dataset_version=dataset.dataset_version,
        runtime_seconds=monthly.runtime_seconds,
    )


# --------------------------------------------------------------------------- #
# Coordinator
# --------------------------------------------------------------------------- #
def run_alpha_walkforward(
    dataset: AlphaDataset,
    folds: list[TemporalFold],
    model_spec: AlphaModelSpec,
) -> ScoreArtifact:
    """Retrain ``model_spec`` month by month and score every validation row.

    Args:
        dataset: Point-in-time alpha panel covering at least the validation
            windows; only its rows are scored and only labels realized before
            each monthly cutoff are trained on.
        folds: Annual folds from
            :func:`~cvar_portfolio.alpha.dataset.make_annual_folds`. Their
            validation signal dates must be disjoint and precede the final-test
            start.
        model_spec: Candidate configuration (model, one grid parameter set,
            seeds, optional feature subset).

    Returns:
        :class:`ScoreArtifact` with every validation prediction exactly once,
        plus the per-version and per-group diagnostics.

    Raises:
        DataContractError: On a validation date missing from the dataset, a
            score-count mismatch, a label-realization or final-test violation.
        TypeError: If ``dataset``/``model_spec`` have the wrong type.
        ValueError: If ``folds`` is empty.
    """
    if not isinstance(dataset, AlphaDataset):
        raise TypeError(
            f"dataset must be an AlphaDataset, got {type(dataset).__name__}"
        )
    if not isinstance(model_spec, AlphaModelSpec):
        raise TypeError(
            f"model_spec must be an AlphaModelSpec, got {type(model_spec).__name__}"
        )
    if not folds:
        raise ValueError("folds must hold at least one annual fold")
    for fold in folds:
        if not isinstance(fold, TemporalFold):
            raise TypeError(
                f"folds must hold TemporalFold records, got {type(fold).__name__}"
            )
    _require_monthly_retrain(model_spec)

    final_test_start = model_spec.final_test_start
    feature_names = _resolved_features(dataset, model_spec)
    config_hash = model_spec.identity_hash(feature_names)
    model_id = model_spec.model_id

    validation_dates = _validation_dates(folds, final_test_start)
    expected_rows = _expected_rows(dataset, validation_dates, scope="validation")
    monthly = _run_monthly_versions(
        dataset,
        model_spec,
        _validation_units(folds),
        feature_names=feature_names,
        config_hash=config_hash,
        model_id=model_id,
        final_test_start=final_test_start,
        allow_final_test=False,
    )
    return _assemble_artifact(
        dataset,
        model_spec,
        monthly,
        feature_names=feature_names,
        config_hash=config_hash,
        model_id=model_id,
        dates=validation_dates,
        expected_rows=expected_rows,
        scope="validation",
    )


def run_alpha_final_test(
    dataset: AlphaDataset,
    model_spec: AlphaModelSpec,
    *,
    start: date,
    end: date,
    allow_final_test: bool = False,
) -> ScoreArtifact:
    """Retrain ``model_spec`` month by month across the locked final-test window.

    Design §10.2 permits retraining inside the test period on data whose labels
    are already realized, so this entry point runs the *same* monthly loop as
    :func:`run_alpha_walkforward` with two differences: the scoring dates are
    the dataset's signal dates inside the locked window, and the final-test
    start guard of each training slice is disabled. Every other guard -- the
    retraining cutoff, the label-exit cutoff, the score coverage -- is unchanged,
    so no version can train on a label whose exit VWAP is not yet known.

    Args:
        dataset: Point-in-time alpha panel covering the whole locked window.
        model_spec: Candidate configuration.
        start: Must equal ``config.folds.final_test_start``.
        end: Must equal ``config.folds.final_test_end``.
        allow_final_test: Explicit acknowledgement that the frozen configuration
            is being scored on the locked period. ``False`` raises before any
            data is touched.

    Returns:
        :class:`ScoreArtifact` whose ``dates`` are exactly the dataset's signal
        dates in ``[start, end]``, with one prediction per
        ``(signal_date, ts_code)`` and the same ``model_id`` and per-version
        schema as the validation walk-forward. Every version is attributed to
        the :data:`FINAL_TEST_FOLD` label.

    Raises:
        DataContractError: If ``allow_final_test`` is false, the window is not
            the locked one, the dataset has no signal date inside it, or a
            label-realization/score-coverage invariant fails.
        TypeError: If ``dataset``/``model_spec``/``start``/``end`` have the
            wrong type.
    """
    if not allow_final_test:
        raise DataContractError(
            "run_alpha_final_test requires allow_final_test=True: the locked "
            "final test may only be scored once the configuration "
            "(hyperparameters, thresholds, state names and the primary comparison) "
            "is frozen"
        )
    if not isinstance(dataset, AlphaDataset):
        raise TypeError(
            f"dataset must be an AlphaDataset, got {type(dataset).__name__}"
        )
    if not isinstance(model_spec, AlphaModelSpec):
        raise TypeError(
            f"model_spec must be an AlphaModelSpec, got {type(model_spec).__name__}"
        )
    for name, value in (("start", start), ("end", end)):
        if isinstance(value, datetime) or not isinstance(value, date):
            raise TypeError(f"{name} must be a date, got {type(value).__name__}")

    folds = model_spec.config.folds
    if start != folds.final_test_start or end != folds.final_test_end:
        raise DataContractError(
            "the final test window must be exactly the locked "
            f"{folds.final_test_start}..{folds.final_test_end} of config.folds; "
            f"got {start}..{end}"
        )
    _require_monthly_retrain(model_spec)

    feature_names = _resolved_features(dataset, model_spec)
    config_hash = model_spec.identity_hash(feature_names)
    model_id = model_spec.model_id

    dates = tuple(
        sorted(
            value
            for value in dataset.frame[COL_SIGNAL_DATE].unique().to_list()
            if start <= value <= end
        )
    )
    if not dates:
        raise DataContractError(
            f"the dataset holds no signal date inside the locked final-test "
            f"window {start}..{end}; the final test cannot be scored"
        )
    expected_rows = _expected_rows(dataset, dates, scope="final test")
    monthly = _run_monthly_versions(
        dataset,
        model_spec,
        _final_test_units(dates),
        feature_names=feature_names,
        config_hash=config_hash,
        model_id=model_id,
        final_test_start=folds.final_test_start,
        allow_final_test=True,
    )
    return _assemble_artifact(
        dataset,
        model_spec,
        monthly,
        feature_names=feature_names,
        config_hash=config_hash,
        model_id=model_id,
        dates=dates,
        expected_rows=expected_rows,
        scope="final test",
    )


def _version_schema() -> dict[str, pl.DataType]:
    return {
        COL_FOLD: pl.String,
        COL_MODEL_VERSION: pl.String,
        COL_MODEL_ID: pl.String,
        COL_CONFIG_HASH: pl.String,
        "month_start": pl.Date,
        "first_signal_date": pl.Date,
        "last_signal_date": pl.Date,
        "n_signal_dates": pl.Int64,
        "n_scored_rows": pl.Int64,
        COL_TRAIN_END_DATE: pl.Date,
        "train_first_signal_date": pl.Date,
        "n_train_rows": pl.Int64,
        "n_train_groups": pl.Int64,
        "max_label_exit_date": pl.Date,
        "best_iteration": pl.Int64,
        "seeds": pl.String,
    }


def _group_schema() -> dict[str, pl.DataType]:
    return {
        COL_FOLD: pl.String,
        COL_MODEL_VERSION: pl.String,
        COL_SIGNAL_DATE: pl.Date,
        "n_rows": pl.Int64,
        "raw_score_mean": pl.Float64,
        "raw_score_std": pl.Float64,
        "n_distinct_raw_scores": pl.Int64,
        "n_train_rows": pl.Int64,
        "max_label_exit_date": pl.Date,
    }
