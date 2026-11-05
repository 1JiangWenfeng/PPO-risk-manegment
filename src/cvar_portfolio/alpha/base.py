"""Shared alpha-model protocol, score layout and layout guards (design §9.1).

Every alpha model -- fixed factors, LambdaRank and the regression ablation --
implements the same tiny contract so the walk-forward coordinator can swap them
without special cases:

``fit(dataset)``
    Train on a date-sorted :class:`~cvar_portfolio.alpha.dataset.AlphaDataset`.
    The fixed-factor model has nothing to estimate and just validates its
    inputs; the LightGBM models additionally accept an optional keyword
    ``validation`` dataset used only for early stopping.
``score(dataset)``
    Return exactly one row per ``(signal_date, ts_code)`` of the scored panel,
    sorted by those keys, with the columns

    * ``raw_score`` -- model output in its native units (never a return
      forecast for the ranker, never produced from ``forward_vwap_return``);
    * ``score_percentile`` -- within-date rank in ``[0, 1]`` where the best raw
      score maps to ``1.0`` and the worst to ``0.0``; ties are broken by
      ``ts_code`` ascending before the percentile is taken, and a null raw
      score (no valid factor) yields a null percentile;
    * ``model_id`` -- a stable, configuration-derived identifier such as
      ``fixed_factor_v1`` or ``lambdarank_ab12cd34`` so an artifact can be
      traced back to the settings that produced it.

The grouping guard is the single place that decides whether a panel can be fed
to LightGBM: the declared ``group_sizes``/``group_dates`` must describe the
frame's contiguous date blocks exactly, and the frame must be sorted by
``(signal_date, ts_code)``. A declared layout that merely sums to the right row
count (but splits dates differently) raises instead of silently training on
mixed query groups.
"""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
import polars as pl

from ..config import canonical_json
from ..contracts import (
    COL_SCORE_PERCENTILE,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
)

__all__ = [
    "AlphaModel",
    "COL_MODEL_ID",
    "COL_RAW_SCORE",
    "MODEL_SCORE_COLUMNS",
    "assert_group_layout",
    "check_lightgbm_params",
    "config_fingerprint8",
    "design_matrix",
    "feature_importance_frame",
    "score_frame",
]

#: Native model output (ranker: unnormalised relevance score).
COL_RAW_SCORE = "raw_score"

#: Identifier of the configuration that produced a score row.
COL_MODEL_ID = "model_id"

#: Fixed column order of :meth:`AlphaModel.score`.
MODEL_SCORE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_RAW_SCORE,
    COL_SCORE_PERCENTILE,
    COL_MODEL_ID,
)


@runtime_checkable
class AlphaModel(Protocol):
    """Common fit/score contract of every stock-ranking model (design §9)."""

    @property
    def model_id(self) -> str:
        """Stable, configuration-derived identifier written into artifacts."""

    def fit(self, dataset: Any) -> "AlphaModel":
        """Train (or validate) on a date-sorted alpha dataset and return self."""

    def score(self, dataset: Any) -> pl.DataFrame:
        """Score every ``(signal_date, ts_code)`` row once, sorted by those keys."""


# --------------------------------------------------------------------------- #
# Layout guard
# --------------------------------------------------------------------------- #
def _block_layout(frame: pl.DataFrame) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    if frame.height == 0:
        return (), ()
    rle = frame[COL_SIGNAL_DATE].rle()
    dates = tuple(rle.struct.field("value").to_list())
    sizes = tuple(int(value) for value in rle.struct.field("len").to_list())
    return dates, sizes


def assert_group_layout(dataset: Any) -> tuple[int, ...]:
    """Return the frame's date-block sizes and prove they match the dataset.

    LightGBM interprets ``group`` positionally over the rows it receives, so a
    layout that sums correctly but splits a date in the middle would mix two
    query groups. This guard rejects such a dataset (and any unsorted frame)
    before a booster is constructed.

    Raises:
        TypeError: If ``dataset.frame`` is not a polars DataFrame.
        ValueError: If the frame is empty, its dates are not contiguous and
            ascending, ``ts_code`` is not ascending inside a date, or the
            declared ``group_sizes``/``group_dates`` do not match the observed
            date blocks.
    """
    frame = getattr(dataset, "frame", None)
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(
            "alpha dataset must expose a polars DataFrame 'frame', got "
            f"{type(frame).__name__}"
        )
    if frame.height == 0:
        raise ValueError("cannot fit an alpha model on an empty dataset")
    dates, sizes = _block_layout(frame)
    if len(set(dates)) != len(dates):
        raise ValueError(
            "signal dates are not contiguous: a date appears in more than one "
            "row block, so LightGBM query groups would be split"
        )
    if list(dates) != sorted(dates):
        raise ValueError(
            "frame is not sorted by ascending signal_date; LightGBM group "
            "lengths rely on date blocks"
        )
    previous_date = pl.col(COL_SIGNAL_DATE).shift(1)
    previous_code = pl.col(COL_TS_CODE).shift(1)
    unsorted_codes = frame.filter(
        previous_date.is_not_null()
        & (pl.col(COL_SIGNAL_DATE) == previous_date)
        & (pl.col(COL_TS_CODE) < previous_code)
    )
    if unsorted_codes.height:
        raise ValueError(
            f"frame is not sorted by (signal_date, ts_code): {unsorted_codes.height} "
            "row(s) break the order used for deterministic rank tie-breaks"
        )

    declared_sizes = tuple(int(value) for value in getattr(dataset, "group_sizes", ()))
    if sum(declared_sizes) != frame.height:
        raise ValueError(
            f"declared group sizes sum to {sum(declared_sizes)} but the frame holds "
            f"{frame.height} rows; LightGBM query groups must cover every row"
        )
    if declared_sizes != sizes:
        raise ValueError(
            "declared group sizes do not match the date-sorted row counts: "
            f"declared {list(declared_sizes)}, observed {list(sizes)}"
        )
    declared_dates = tuple(getattr(dataset, "group_dates", dates))
    if declared_dates != dates:
        raise ValueError(
            "declared group dates do not match the date-sorted frame: "
            f"declared {list(declared_dates)[:3]}..., observed {list(dates)[:3]}..."
        )
    return sizes


# --------------------------------------------------------------------------- #
# Matrices and identifiers
# --------------------------------------------------------------------------- #
def design_matrix(dataset: Any, feature_names: tuple[str, ...]) -> np.ndarray:
    """Return the model input matrix in the fixed feature order.

    Raises:
        ValueError: If a feature column is missing or holds a non-finite value;
            the dataset builder already drops such rows, so a non-finite value
            here means a contract violation rather than missing data.
    """
    frame = dataset.frame
    names = tuple(feature_names)
    if not names:
        raise ValueError("the alpha model needs at least one feature")
    missing = [name for name in names if name not in frame.columns]
    if missing:
        raise ValueError(
            "alpha dataset is missing feature column(s): " + ", ".join(missing)
        )
    matrix = np.asarray(frame.select(names).to_numpy(), dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("feature selection did not produce a 2-D matrix")
    invalid = ~np.isfinite(matrix)
    if invalid.any():
        raise ValueError(
            f"alpha dataset has {int(invalid.sum())} non-finite feature value(s); "
            "the dataset builder must drop or reject them first"
        )
    return matrix


def config_fingerprint8(payload: Mapping[str, Any]) -> str:
    """Return the first eight hex characters of a canonical JSON SHA-256."""
    digest = hashlib.sha256(canonical_json(dict(payload)).encode("utf-8")).hexdigest()
    return digest[:8]


def check_lightgbm_params(params: Mapping[str, Any]) -> dict[str, float | int]:
    """Validate a hyperparameter mapping so the model id can hash it.

    Only plain numbers are accepted: a nested structure, a string or a boolean
    would make the frozen search space ambiguous and the canonical hash
    fragile.

    Raises:
        ValueError: If the mapping is empty, a key is not a non-empty string, or
            a value is not an ``int``/``float``.
    """
    checked: dict[str, float | int] = {}
    for name, value in params.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid LightGBM parameter name {name!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"LightGBM parameter {name!r} must be a number, got {value!r}"
            )
        checked[name] = value
    if not checked:
        raise ValueError("the LightGBM parameter set must not be empty")
    return checked


# --------------------------------------------------------------------------- #
# Score frame
# --------------------------------------------------------------------------- #
def _empty_score_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            COL_SIGNAL_DATE: pl.Date,
            COL_TS_CODE: pl.String,
            COL_RAW_SCORE: pl.Float64,
            COL_SCORE_PERCENTILE: pl.Float64,
            COL_MODEL_ID: pl.String,
        }
    )


def score_frame(dataset: Any, raw_scores: Any, model_id: str) -> pl.DataFrame:
    """Convert raw model outputs into the shared score artifact.

    Args:
        dataset: Dataset whose keys define the output rows.
        raw_scores: One finite-or-null value per row of ``dataset.frame``, in
            the same row order.
        model_id: Stable identifier stamped on every row.

    Returns:
        A frame sorted by ``(signal_date, ts_code)`` with
        :data:`MODEL_SCORE_COLUMNS`. The percentile is computed inside each
        ``signal_date`` over the finite raw scores only: the best score gets
        ``1.0``, the worst ``0.0``, and ties are ordered by ``ts_code``
        ascending (smaller code = worse rank). A date with a single valid score
        maps it to ``1.0``; rows without a valid score keep a null percentile.
    """
    frame = dataset.frame
    raw = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if raw.size != frame.height:
        raise ValueError(
            f"received {raw.size} raw score(s) for {frame.height} dataset row(s)"
        )
    if frame.height == 0:
        return _empty_score_frame()

    keys = frame.select(COL_SIGNAL_DATE, COL_TS_CODE)
    if keys.is_duplicated().any():
        raise ValueError("dataset frame has duplicate (signal_date, ts_code) keys")

    candidate = keys.with_columns(pl.Series("_value", raw, dtype=pl.Float64))
    cleaned = candidate.with_columns(
        pl.when(pl.col("_value").is_not_null() & pl.col("_value").is_finite())
        .then(pl.col("_value"))
        .otherwise(None)
        .alias("_value")
    )
    ordered = cleaned.sort(
        [COL_SIGNAL_DATE, "_value", COL_TS_CODE], nulls_last=True
    )
    ranked = ordered.with_columns(
        pl.col("_value")
        .rank(method="ordinal")
        .over(COL_SIGNAL_DATE)
        .cast(pl.Float64)
        .alias("_rank"),
        pl.col("_value").count().over(COL_SIGNAL_DATE).cast(pl.Float64).alias("_count"),
    )
    percentile = (
        pl.when(pl.col("_value").is_null())
        .then(None)
        .when(pl.col("_count") > 1)
        .then((pl.col("_rank") - 1.0) / (pl.col("_count") - 1.0))
        .otherwise(1.0)
    )
    return (
        ranked.with_columns(
            pl.col("_value").alias(COL_RAW_SCORE),
            percentile.cast(pl.Float64).alias(COL_SCORE_PERCENTILE),
            pl.lit(model_id, dtype=pl.String).alias(COL_MODEL_ID),
        )
        .sort([COL_SIGNAL_DATE, COL_TS_CODE])
        .select(list(MODEL_SCORE_COLUMNS))
    )


def feature_importance_frame(
    importance_gain: Any, importance_split: Any, feature_names: tuple[str, ...]
) -> pl.DataFrame:
    """Diagnostic frame ``feature / gain / split`` aligned with the model inputs."""
    gain = np.asarray(importance_gain, dtype=np.float64).reshape(-1)
    split = np.asarray(importance_split, dtype=np.int64).reshape(-1)
    if gain.size != len(feature_names) or split.size != len(feature_names):
        raise ValueError("feature importances do not match the feature list")
    return pl.DataFrame(
        {
            "feature": list(feature_names),
            "gain": gain,
            "split": split,
        }
    )
