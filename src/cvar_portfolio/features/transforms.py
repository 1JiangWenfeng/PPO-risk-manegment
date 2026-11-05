"""Per-date winsorisation and cross-sectional z-scoring (design §9.2 and §16).

The design fixes the transform every continuous stock feature must go through
on each signal date, inside the current model universe:

1. non-finite values (``±inf`` and ``NaN``) are replaced by null *before* any
   quantile is taken, so an infinite price artefact cannot drag the cross
   section;
2. the column is clipped to its own ``lower``/``upper`` empirical quantiles
   (linear interpolation, computed within that date only);
3. the clipped value is z-scored with the mean and **population** standard
   deviation (``ddof=0``) of the *clipped* values of that date. Clipping first
   and standardising second matters: the clip moves outliers to the bounds, so
   the moments must be recomputed afterwards. The population choice is
   deliberate: the cross section of one date *is* the whole population being
   standardised, so no sample correction is applied and the transformed column
   has mean 0 and standard deviation 1 exactly (up to floating point);
4. a date whose (clipped) column has zero variance becomes ``0.0`` instead of
   raising, and the fact is recorded by
   :func:`winsorize_zscore_diagnostics` so the caller can log it
   (``alpha.zero_variance_policy = set_to_zero_and_log`` in ``configs/main.yaml``).
   Zero variance includes the numerically degenerate case: a standard
   deviation below :data:`ZERO_VARIANCE_RELATIVE_EPSILON` times the column scale
   is floating-point noise, not dispersion;
5. nulls stay null -- nothing is imputed -- and rows are never dropped or
   re-ordered.

Groups with fewer than three rows are transformed with the same rule: if the
standard deviation is positive the rows are z-scored, otherwise they become
zero. A single observation therefore becomes ``0.0`` (there is no cross
section to compare it against) and is flagged ``degenerate`` in diagnostics.
"""

from __future__ import annotations

import polars as pl

from ..contracts import COL_SIGNAL_DATE, DataContractError

__all__ = [
    "DEFAULT_LOWER_QUANTILE",
    "DEFAULT_UPPER_QUANTILE",
    "DATE_COLUMN",
    "winsorize_zscore_by_date",
    "winsorize_zscore_diagnostics",
]

#: Column every per-date transform groups on.
DATE_COLUMN = COL_SIGNAL_DATE

#: Implementation defaults, aligned with ``config.alpha.winsorize_quantiles``.
DEFAULT_LOWER_QUANTILE = 0.01
DEFAULT_UPPER_QUANTILE = 0.99

#: A cross section whose standard deviation is below this fraction of its own
#: scale (``1 + |mean|``) cannot be distinguished from floating-point noise and
#: is treated as zero variance, i.e. set to 0.0 exactly like a constant column.
#: This matters for derived ratios such as ``hl_range_20`` that are legitimately
#: constant across names but differ in the last bits of the mantissa.
ZERO_VARIANCE_RELATIVE_EPSILON = 1.0e-12

_ROW_INDEX = "__transform_row__"


def _validate(frame: pl.DataFrame, columns: list[str], lower: float, upper: float) -> None:
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"frame must be a polars DataFrame, got {type(frame).__name__}")
    if DATE_COLUMN not in frame.columns:
        raise DataContractError(
            f"frame must contain the {DATE_COLUMN!r} column to group the transform by"
        )
    if not columns:
        raise DataContractError("columns must not be empty")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise DataContractError(
            "frame is missing transform column(s): " + ", ".join(missing)
        )
    if len(set(columns)) != len(columns):
        raise DataContractError("columns must not contain duplicates")
    if not 0.0 <= lower < upper <= 1.0:
        raise DataContractError(
            "winsorize quantiles must satisfy 0 <= lower < upper <= 1, got "
            f"lower={lower}, upper={upper}"
        )


def _clean(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Cast the transformed columns to Float64 and turn non-finite values into null."""
    return frame.with_columns(
        [
            pl.when(pl.col(column).cast(pl.Float64, strict=False).is_finite())
            .then(pl.col(column).cast(pl.Float64, strict=False))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(column)
            for column in columns
        ]
    )


def _quantile_bounds(
    cleaned: pl.DataFrame, columns: list[str], lower: float, upper: float
) -> pl.DataFrame:
    """One row per date with the two clip bounds of every column."""
    aggregations: list[pl.Expr] = []
    for column in columns:
        value = pl.col(column)
        aggregations += [
            value.quantile(lower, interpolation="linear").alias(f"__qlo__{column}"),
            value.quantile(upper, interpolation="linear").alias(f"__qhi__{column}"),
        ]
    return cleaned.group_by(DATE_COLUMN).agg(aggregations)


def _clipped(
    cleaned: pl.DataFrame, columns: list[str], lower: float, upper: float
) -> pl.DataFrame:
    """Join the per-date bounds and materialise ``__clip__<column>``."""
    bounds = _quantile_bounds(cleaned, columns, lower, upper)
    expressions = [
        pl.col(column)
        .clip(
            lower_bound=pl.col(f"__qlo__{column}"),
            upper_bound=pl.col(f"__qhi__{column}"),
        )
        .alias(f"__clip__{column}")
        for column in columns
    ]
    return cleaned.join(bounds, on=DATE_COLUMN, how="left").with_columns(expressions)


def _clipped_stats(
    clipped: pl.DataFrame, columns: list[str]
) -> pl.DataFrame:
    """One row per date with the moments of every clipped column."""
    aggregations: list[pl.Expr] = [pl.len().alias("__rows__")]
    for column in columns:
        value = pl.col(f"__clip__{column}")
        aggregations += [
            value.mean().alias(f"__mean__{column}"),
            value.std(ddof=0).alias(f"__std__{column}"),
            value.count().alias(f"__count__{column}"),
        ]
    return clipped.group_by(DATE_COLUMN).agg(aggregations)


def winsorize_zscore_by_date(
    frame: pl.DataFrame,
    columns: list[str],
    *,
    lower: float = DEFAULT_LOWER_QUANTILE,
    upper: float = DEFAULT_UPPER_QUANTILE,
) -> pl.DataFrame:
    """Winsorise then cross-sectionally z-score ``columns`` within each date.

    Args:
        frame: Frame with a ``signal_date`` column; every other column is
            preserved untouched and in its original order.
        columns: Numeric feature columns to transform in place.
        lower: Lower quantile of the per-date winsorisation (default 1%).
        upper: Upper quantile of the per-date winsorisation (default 99%).

    Returns:
        A new frame with the same rows (same order, same height) where each
        transformed column holds ``clip(x, q_low, q_high)`` z-scored with the
        mean and population standard deviation of the clipped values of that
        date. Nulls stay null, non-finite inputs become null, and a
        zero-variance date becomes 0.0.

    Raises:
        DataContractError: If the date or a requested column is missing, or the
            quantiles are not ordered inside ``[0, 1]``.
    """
    _validate(frame, columns, lower, upper)
    if frame.height == 0:
        return frame.with_columns(
            [pl.col(column).cast(pl.Float64, strict=False) for column in columns]
        )

    cleaned = _clean(frame.with_row_index(_ROW_INDEX), columns)
    clipped = _clipped(cleaned, columns, lower, upper)
    stats = _clipped_stats(clipped, columns)
    joined = clipped.join(stats, on=DATE_COLUMN, how="left")

    expressions: list[pl.Expr] = []
    for column in columns:
        std = pl.col(f"__std__{column}")
        mean = pl.col(f"__mean__{column}")
        tolerance = ZERO_VARIANCE_RELATIVE_EPSILON * (1.0 + mean.abs())
        expressions.append(
            pl.when(pl.col(column).is_null())
            .then(pl.lit(None, dtype=pl.Float64))
            .when(std.is_null() | (std <= tolerance))
            .then(pl.lit(0.0))
            .otherwise((pl.col(f"__clip__{column}") - mean) / std)
            .alias(column)
        )

    transformed = joined.with_columns(expressions).sort(_ROW_INDEX)
    return transformed.select([pl.col(column) for column in frame.columns])


def winsorize_zscore_diagnostics(
    frame: pl.DataFrame,
    columns: list[str],
    *,
    lower: float = DEFAULT_LOWER_QUANTILE,
    upper: float = DEFAULT_UPPER_QUANTILE,
) -> pl.DataFrame:
    """Long-form per ``(signal_date, column)`` record of the transform inputs.

    Returns one row per date and transformed column with ``n_rows``,
    ``n_observed`` (non-null after non-finite cleanup), the clip bounds, and
    the mean and population standard deviation of the clipped values, plus two
    flags: ``zero_variance`` (at least two observations and a standard
    deviation no larger than :data:`ZERO_VARIANCE_RELATIVE_EPSILON` times the
    column scale, so the transformed column is 0.0) and ``degenerate`` (fewer
    than two observations, so nothing can be standardised). Callers log the
    ``zero_variance`` rows as required by the design; the transform itself
    never raises on them.
    """
    _validate(frame, columns, lower, upper)
    cleaned = _clean(frame, columns)
    clipped = _clipped(cleaned, columns, lower, upper)
    stats = _clipped_stats(clipped, columns).join(
        _quantile_bounds(cleaned, columns, lower, upper), on=DATE_COLUMN, how="left"
    )

    frames: list[pl.DataFrame] = []
    for column in columns:
        frames.append(
            stats.select(
                pl.col(DATE_COLUMN),
                pl.lit(column, dtype=pl.String).alias("column"),
                pl.col("__rows__").alias("n_rows"),
                pl.col(f"__count__{column}").alias("n_observed"),
                pl.col(f"__qlo__{column}").alias("q_low"),
                pl.col(f"__qhi__{column}").alias("q_high"),
                pl.col(f"__mean__{column}").alias("mean"),
                pl.col(f"__std__{column}").alias("std"),
            )
        )
    diagnostics = pl.concat(frames, how="vertical_relaxed").with_columns(
        (
            (pl.col("n_observed") >= 2)
            & pl.col("std").is_not_null()
            & (
                pl.col("std")
                <= ZERO_VARIANCE_RELATIVE_EPSILON * (1.0 + pl.col("mean").abs())
            )
        ).alias("zero_variance"),
        (pl.col("n_observed") < 2).alias("degenerate"),
    )
    return diagnostics.select(
        [
            DATE_COLUMN,
            "column",
            "n_rows",
            "n_observed",
            "q_low",
            "q_high",
            "mean",
            "std",
            "zero_variance",
            "degenerate",
        ]
    ).sort([DATE_COLUMN, "column"])
