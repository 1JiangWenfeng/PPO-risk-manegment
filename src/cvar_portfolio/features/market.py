"""Exact weekly market-state features (design §8.1; plan Stage 2 Task 2).

The nine features below are frozen by the design. For a signal date ``t`` every
one of them is aggregated over that date's *model universe* ``U_t`` (the Stage 1
weekly universe rows flagged ``eligible``) and over trading dates counted back
from ``t`` on the observed calendar -- never a rolling window of rows, so a
suspended name cannot shift a window boundary.

Definitions (``m_d`` is the equal-weight market return of date ``d``: the mean
of ``pct_chg / 100`` over the names of ``U_t`` that have a usable row on ``d``,
i.e. a positive finite ``close`` and a finite ``pct_chg``):

===================== ======================================================
``mkt_ret_5``         ``prod(1 + m_d) - 1`` over the last 5 dates
``mkt_ret_20``        ``prod(1 + m_d) - 1`` over the last 20 dates
``mkt_vol_20``        population std of ``m_d`` over 20 dates x ``sqrt(252)``
``mkt_dd_60``         equal-weight NAV from ``m_d`` over 60 dates; the NAV
                      path starts at 1.0 before the window, so
                      ``dd = NAV_t / max(NAV) - 1 <= 0``
``mkt_advance_share_5``   mean over 5 dates of the share of ``U_t`` names with
                      ``pct_chg > 0``
``mkt_extreme_decline_5`` mean over 5 dates of the share with
                      ``pct_chg <= -5`` (**inclusive**)
``mkt_dispersion_5``  mean over 5 dates of the cross-sectional std (ddof=0) of
                      ``pct_chg / 100``
``mkt_amt_log_ratio`` ``log(mean daily total amt over 5) -
                      log(mean daily total amt over 20)``
``mkt_turn_log_ratio`` same for ``turn``
===================== ======================================================

Window policy: if fewer than the required number of trading dates exists before
``t``, the feature is null -- the window is never silently shrunk. The same
applies when a date inside the window has no usable cross section at all.

Diagnostics: ``n_names`` (size of ``U_t``), ``n_missing_return_rows`` (rows of
``U_t`` names inside the trailing 60-date window whose ``close`` is not
positive or whose ``pct_chg`` is unusable -- they are excluded from every
statistic and counted here), and ``market_feature_version``.

Point-in-time contract: the panel is truncated at ``max(signal_date)`` and every
window ends at the signal date, so a later row can never reach an earlier
signal date. ``tests/unit/features/test_market_features.py`` pins both the
formulas and the invariance.

Standardisation (:func:`standardize_market_features`) uses the **training
window** mean and population standard deviation only and clips to ``[-5, 5]``
(design §8.1); applying it to the training frame itself yields the fitting
matrix of the HMM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Mapping

import numpy as np
import polars as pl

from ..contracts import (
    COL_AMT,
    COL_CLOSE,
    COL_ELIGIBLE,
    COL_PCT_CHG,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_TURN,
    DataContractError,
)
from ..data.calendar import to_date_expr

__all__ = [
    "MARKET_FEATURE_NAMES",
    "MARKET_FEATURE_VERSION",
    "MarketFeatureScaling",
    "build_weekly_market_features",
    "fit_market_feature_scaling",
    "standardize_market_features",
]

#: Ordered §8.1 feature names; the HMM consumes exactly this list.
MARKET_FEATURE_NAMES: tuple[str, ...] = (
    "mkt_ret_5",
    "mkt_ret_20",
    "mkt_vol_20",
    "mkt_dd_60",
    "mkt_advance_share_5",
    "mkt_extreme_decline_5",
    "mkt_dispersion_5",
    "mkt_amt_log_ratio",
    "mkt_turn_log_ratio",
)

#: Version tag written on every emitted row.
MARKET_FEATURE_VERSION = "market_features_v1"

COL_N_NAMES = "n_names"
COL_N_MISSING_RETURN_ROWS = "n_missing_return_rows"
COL_MARKET_FEATURE_VERSION = "market_feature_version"

#: Design §8.1 clip for the train-window z-score.
ZSCORE_CLIP = 5.0

_SHORT_WINDOW = 5
_MEDIUM_WINDOW = 20
_LONG_WINDOW = 60
_ANNUALIZATION = math.sqrt(252.0)
#: Percent threshold of the "extreme decline" share (inclusive).
_EXTREME_DECLINE_PCT = -5.0

_PANEL_INPUT_COLUMNS: tuple[str, ...] = (
    COL_TS_CODE,
    COL_TRADE_DATE,
    COL_CLOSE,
    COL_PCT_CHG,
    COL_AMT,
    COL_TURN,
)

_UNIVERSE_COLUMNS: tuple[str, ...] = (COL_SIGNAL_DATE, COL_TS_CODE)


# --------------------------------------------------------------------------- #
# Input preparation
# --------------------------------------------------------------------------- #
def _empty_frame() -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        COL_SIGNAL_DATE: pl.Date,
        **{name: pl.Float64 for name in MARKET_FEATURE_NAMES},
        COL_N_NAMES: pl.Int64,
        COL_N_MISSING_RETURN_ROWS: pl.Int64,
        COL_MARKET_FEATURE_VERSION: pl.String,
    }
    return pl.DataFrame(schema=schema)


def _normalize_universes(
    universes: pl.DataFrame,
) -> tuple[list[date], dict[date, list[str]]]:
    """Return the sorted signal dates and the eligible names of each date."""
    if not isinstance(universes, pl.DataFrame):
        raise TypeError(
            f"universes must be a polars DataFrame, got {type(universes).__name__}"
        )
    missing = [column for column in _UNIVERSE_COLUMNS if column not in universes.columns]
    if missing:
        raise DataContractError(
            "universes is missing required column(s): " + ", ".join(missing)
        )
    parsed = universes.with_columns(to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE))
    if parsed[COL_SIGNAL_DATE].null_count():
        raise DataContractError("universes contains unparsable signal_date value(s)")

    # Every signal date of the table gets its own output row (even when it has
    # no eligible name); only the eligible rows define the model universe U_t.
    signal_dates = parsed[COL_SIGNAL_DATE].unique().sort().to_list()
    if COL_ELIGIBLE in parsed.columns:
        parsed = parsed.filter(pl.col(COL_ELIGIBLE).fill_null(False))
    parsed = parsed.select(COL_SIGNAL_DATE, COL_TS_CODE).drop_nulls().unique()

    grouped = (
        parsed.group_by(COL_SIGNAL_DATE)
        .agg(pl.col(COL_TS_CODE).sort().alias("__codes__"))
        .sort(COL_SIGNAL_DATE)
    )
    members: dict[date, list[str]] = {
        row[COL_SIGNAL_DATE]: row["__codes__"] for row in grouped.iter_rows(named=True)
    }
    return signal_dates, members


def _prepare_daily(panel: pl.LazyFrame, cutoff: date) -> pl.DataFrame:
    """Select the label-free input columns, truncate and sort by date."""
    if not isinstance(panel, pl.LazyFrame):
        raise TypeError(f"panel must be a polars LazyFrame, got {type(panel).__name__}")
    available = panel.collect_schema().names()
    missing = [column for column in _PANEL_INPUT_COLUMNS if column not in available]
    if missing:
        raise DataContractError("panel is missing required column(s): " + ", ".join(missing))

    frame = (
        panel.select(list(_PANEL_INPUT_COLUMNS))  # y_ret_1d is never projected
        .with_columns(to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE))
        .collect()
    )
    if frame[COL_TRADE_DATE].null_count():
        raise DataContractError("panel has unparsable trade_date value(s)")
    frame = frame.filter(pl.col(COL_TRADE_DATE) <= cutoff)
    if frame.height == 0:
        return frame
    frame = frame.with_columns(
        [
            pl.col(column).cast(pl.Float64, strict=False)
            for column in (COL_CLOSE, COL_PCT_CHG, COL_AMT, COL_TURN)
        ]
    )
    return frame.sort(COL_TRADE_DATE, maintain_order=True)


def _date_index(daily: pl.DataFrame) -> tuple[list[date], dict[date, tuple[int, int]]]:
    """Row offsets of every trade date inside the date-sorted panel."""
    counts = (
        daily.group_by(COL_TRADE_DATE)
        .agg(pl.len().alias("__rows__"))
        .sort(COL_TRADE_DATE)
    )
    dates = counts[COL_TRADE_DATE].to_list()
    rows = counts["__rows__"].to_list()
    offsets: dict[date, tuple[int, int]] = {}
    start = 0
    for trade_date, count in zip(dates, rows, strict=True):
        offsets[trade_date] = (start, start + count)
        start += count
    return dates, offsets


# --------------------------------------------------------------------------- #
# Per-date cross-section
# --------------------------------------------------------------------------- #
def _valid_row() -> pl.Expr:
    """A row usable as a market return observation."""
    return (
        (pl.col(COL_CLOSE) > 0.0).fill_null(False)
        & pl.col(COL_CLOSE).is_finite().fill_null(False)
        & pl.col(COL_PCT_CHG).is_not_null()
        & pl.col(COL_PCT_CHG).is_finite()
    )


def _daily_cross_section(slice_rows: pl.DataFrame, members: list[str]) -> pl.DataFrame:
    """One row per trade date with the aggregates every feature needs."""
    valid = _valid_row()
    prepared = slice_rows.filter(pl.col(COL_TS_CODE).is_in(members)).with_columns(
        valid.alias("__valid__"),
        pl.when(valid)
        .then(pl.col(COL_PCT_CHG) / 100.0)
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__ret__"),
        pl.when(pl.col(COL_AMT).is_not_null() & pl.col(COL_AMT).is_finite())
        .then(pl.col(COL_AMT))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__amt__"),
        pl.when(pl.col(COL_TURN).is_not_null() & pl.col(COL_TURN).is_finite())
        .then(pl.col(COL_TURN))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("__turn__"),
    )
    return prepared.group_by(COL_TRADE_DATE).agg(
        pl.len().alias("n_rows"),
        pl.col("__valid__").sum().alias("n_valid"),
        (pl.col("__valid__") & (pl.col(COL_PCT_CHG) > 0.0))
        .sum()
        .alias("n_positive"),
        (pl.col("__valid__") & (pl.col(COL_PCT_CHG) <= _EXTREME_DECLINE_PCT))
        .sum()
        .alias("n_decline"),
        pl.col("__ret__").mean().alias("ret_mean"),
        pl.col("__ret__").std(ddof=0).alias("ret_std"),
        pl.col("__amt__").sum().alias("amt_sum"),
        pl.col("__amt__").count().alias("amt_count"),
        pl.col("__turn__").sum().alias("turn_sum"),
        pl.col("__turn__").count().alias("turn_count"),
    )


def _window_columns(
    cross_section: pl.DataFrame, window: list[date]
) -> dict[str, np.ndarray]:
    """Align the per-date aggregates onto ``window`` (missing dates -> NaN)."""
    by_date = {row[COL_TRADE_DATE]: row for row in cross_section.iter_rows(named=True)}
    columns = (
        "n_rows",
        "n_valid",
        "n_positive",
        "n_decline",
        "ret_mean",
        "ret_std",
        "amt_sum",
        "amt_count",
        "turn_sum",
        "turn_count",
    )
    values: dict[str, list[float]] = {column: [] for column in columns}
    for trade_date in window:
        row = by_date.get(trade_date)
        for column in columns:
            value = None if row is None else row[column]
            values[column].append(math.nan if value is None else float(value))
    return {column: np.asarray(items, dtype=float) for column, items in values.items()}


# --------------------------------------------------------------------------- #
# Feature formulas
# --------------------------------------------------------------------------- #
def _tail(values: np.ndarray, length: int) -> np.ndarray | None:
    """Last ``length`` finite values, or ``None`` when the window is not full."""
    if values.size < length:
        return None
    tail = values[-length:]
    if not np.all(np.isfinite(tail)):
        return None
    return tail


def _log_ratio(values: np.ndarray) -> float:
    short = _tail(values, _SHORT_WINDOW)
    long = _tail(values, _MEDIUM_WINDOW)
    if short is None or long is None:
        return math.nan
    mean_short = float(short.mean())
    mean_long = float(long.mean())
    if mean_short <= 0.0 or mean_long <= 0.0:
        return math.nan
    return math.log(mean_short) - math.log(mean_long)


def _share_mean(values: np.ndarray, valid: np.ndarray) -> float:
    """Mean over 5 dates of ``count / valid``; null when a date has none."""
    counts = _tail(values, _SHORT_WINDOW)
    if counts is None:
        return math.nan
    denominators = _tail(valid, _SHORT_WINDOW)
    if denominators is None or np.any(denominators <= 0.0):
        return math.nan
    return float((counts / denominators).mean())


def _features_from_window(columns: dict[str, np.ndarray]) -> dict[str, float | None]:
    """Evaluate the nine §8.1 formulas from the aligned window aggregates."""
    means = columns["ret_mean"]
    valid = columns["n_valid"]

    result: dict[str, float | None] = {name: None for name in MARKET_FEATURE_NAMES}

    five = _tail(means, _SHORT_WINDOW)
    if five is not None:
        result["mkt_ret_5"] = math.prod(1.0 + value for value in five) - 1.0

    twenty = _tail(means, _MEDIUM_WINDOW)
    if twenty is not None:
        result["mkt_ret_20"] = math.prod(1.0 + value for value in twenty) - 1.0
        result["mkt_vol_20"] = float(np.std(twenty, ddof=0)) * _ANNUALIZATION

    sixty = _tail(means, _LONG_WINDOW)
    if sixty is not None:
        nav = np.concatenate(([1.0], np.cumprod(1.0 + sixty)))
        result["mkt_dd_60"] = float(nav[-1] / nav.max() - 1.0)

    advance = _share_mean(columns["n_positive"], valid)
    result["mkt_advance_share_5"] = None if math.isnan(advance) else advance
    decline = _share_mean(columns["n_decline"], valid)
    result["mkt_extreme_decline_5"] = None if math.isnan(decline) else decline

    dispersion = _tail(columns["ret_std"], _SHORT_WINDOW)
    denominators = _tail(valid, _SHORT_WINDOW)
    if (
        dispersion is not None
        and denominators is not None
        and bool(np.all(denominators > 0.0))
    ):
        result["mkt_dispersion_5"] = float(dispersion.mean())

    amt_ratio = _log_ratio(columns["amt_sum"])
    result["mkt_amt_log_ratio"] = None if math.isnan(amt_ratio) else amt_ratio
    turn_ratio = _log_ratio(columns["turn_sum"])
    result["mkt_turn_log_ratio"] = None if math.isnan(turn_ratio) else turn_ratio

    return result


def build_weekly_market_features(
    panel: pl.LazyFrame, universes: pl.DataFrame
) -> pl.DataFrame:
    """Build the nine §8.1 market features, one row per signal date.

    Args:
        panel: Normalized daily panel (Stage 1). Only ``ts_code``,
            ``trade_date``, ``close``, ``pct_chg``, ``amt`` and ``turn`` are
            read; the label column is never projected.
        universes: Stage 1 weekly universe with ``signal_date``, ``ts_code``
            and (optionally) ``eligible``. Only eligible rows form ``U_t``; a
            date with no eligible name still yields its own all-null row.

    Returns:
        One row per distinct ``signal_date`` in ``universes`` (ascending) with
        :data:`MARKET_FEATURE_NAMES`, ``n_names``, ``n_missing_return_rows``
        and ``market_feature_version``.

    Raises:
        DataContractError: If a required column is missing, a date cannot be
            parsed, or a signal date is not an observed trading date.
    """
    signal_dates, members = _normalize_universes(universes)
    if not signal_dates:
        return _empty_frame()

    cutoff = max(signal_dates)
    daily = _prepare_daily(panel, cutoff)
    if daily.height == 0:
        rows = [
            {
                COL_SIGNAL_DATE: signal_date,
                **{name: None for name in MARKET_FEATURE_NAMES},
                COL_N_NAMES: len(members.get(signal_date, [])),
                COL_N_MISSING_RETURN_ROWS: 0,
                COL_MARKET_FEATURE_VERSION: MARKET_FEATURE_VERSION,
            }
            for signal_date in signal_dates
        ]
        return pl.DataFrame(
            rows,
            schema={
                COL_SIGNAL_DATE: pl.Date,
                **{name: pl.Float64 for name in MARKET_FEATURE_NAMES},
                COL_N_NAMES: pl.Int64,
                COL_N_MISSING_RETURN_ROWS: pl.Int64,
                COL_MARKET_FEATURE_VERSION: pl.String,
            },
        )

    calendar, offsets = _date_index(daily)

    rows = []
    for signal_date in signal_dates:
        if signal_date not in offsets:
            raise DataContractError(
                f"signal_date {signal_date.isoformat()} has no panel rows; the "
                "weekly market features require observed trading dates"
            )
        position = calendar.index(signal_date)
        low = max(0, position - _LONG_WINDOW + 1)
        window = calendar[low : position + 1]
        start, _ = offsets[window[0]]
        _, stop = offsets[window[-1]]
        window_members = members.get(signal_date, [])
        if window_members:
            cross_section = _daily_cross_section(
                daily.slice(start, stop - start), window_members
            )
        else:
            cross_section = pl.DataFrame(
                schema={
                    COL_TRADE_DATE: pl.Date,
                    "n_rows": pl.Int64,
                    "n_valid": pl.Int64,
                    "n_positive": pl.Int64,
                    "n_decline": pl.Int64,
                    "ret_mean": pl.Float64,
                    "ret_std": pl.Float64,
                    "amt_sum": pl.Float64,
                    "amt_count": pl.UInt32,
                    "turn_sum": pl.Float64,
                    "turn_count": pl.UInt32,
                }
            )
        columns = _window_columns(cross_section, window)
        features = _features_from_window(columns)
        missing = int(np.nansum(columns["n_rows"] - columns["n_valid"]))
        rows.append(
            {
                COL_SIGNAL_DATE: signal_date,
                **features,
                COL_N_NAMES: len(window_members),
                COL_N_MISSING_RETURN_ROWS: missing,
                COL_MARKET_FEATURE_VERSION: MARKET_FEATURE_VERSION,
            }
        )

    return pl.DataFrame(
        rows,
        schema={
            COL_SIGNAL_DATE: pl.Date,
            **{name: pl.Float64 for name in MARKET_FEATURE_NAMES},
            COL_N_NAMES: pl.Int64,
            COL_N_MISSING_RETURN_ROWS: pl.Int64,
            COL_MARKET_FEATURE_VERSION: pl.String,
        },
    ).sort(COL_SIGNAL_DATE)


# --------------------------------------------------------------------------- #
# Train-window standardisation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class MarketFeatureScaling:
    """Train-window mean / population std of the market features."""

    means: Mapping[str, float]
    stds: Mapping[str, float]

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        return _apply_scaling(frame, self.means, self.stds)


def _scaling_columns(train: pl.DataFrame, apply: pl.DataFrame) -> list[str]:
    if not isinstance(train, pl.DataFrame) or not isinstance(apply, pl.DataFrame):
        raise TypeError("train and apply must be polars DataFrames")
    columns = [
        name
        for name in MARKET_FEATURE_NAMES
        if name in train.columns and name in apply.columns
    ]
    if not columns:
        raise DataContractError(
            "train and apply share no market feature column of "
            f"{list(MARKET_FEATURE_NAMES)}"
        )
    return columns


def fit_market_feature_scaling(train: pl.DataFrame) -> MarketFeatureScaling:
    """Fit the z-score parameters on ``train`` only (design §8.1)."""
    if not isinstance(train, pl.DataFrame):
        raise TypeError(f"train must be a polars DataFrame, got {type(train).__name__}")
    columns = [name for name in MARKET_FEATURE_NAMES if name in train.columns]
    if not columns:
        raise DataContractError(
            "train contains none of the market feature columns "
            f"{list(MARKET_FEATURE_NAMES)}"
        )
    prepared = train.select(
        [
            pl.when(pl.col(name).cast(pl.Float64, strict=False).is_finite())
            .then(pl.col(name).cast(pl.Float64, strict=False))
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(name)
            for name in columns
        ]
    )
    stats = prepared.select(
        [
            expression
            for name in columns
            for expression in (
                pl.col(name).mean().alias(f"__mean__{name}"),
                pl.col(name).std(ddof=0).alias(f"__std__{name}"),
            )
        ]
    ).row(0, named=True)
    means = {}
    stds = {}
    for name in columns:
        mean = stats[f"__mean__{name}"]
        std = stats[f"__std__{name}"]
        means[name] = 0.0 if mean is None else float(mean)
        stds[name] = 0.0 if std is None else float(std)
    return MarketFeatureScaling(means=means, stds=stds)


def _apply_scaling(
    frame: pl.DataFrame, means: Mapping[str, float], stds: Mapping[str, float]
) -> pl.DataFrame:
    expressions = []
    for name, mean in means.items():
        if name not in frame.columns:
            continue
        std = stds[name]
        tolerance = 1e-12 * (1.0 + abs(mean))
        value = pl.col(name).cast(pl.Float64, strict=False)
        clean = (
            pl.when(value.is_finite())
            .then(value)
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
        if std <= tolerance:
            expressions.append(
                pl.when(clean.is_null())
                .then(pl.lit(None, dtype=pl.Float64))
                .otherwise(pl.lit(0.0))
                .alias(name)
            )
        else:
            expressions.append(
                ((clean - mean) / std).clip(-ZSCORE_CLIP, ZSCORE_CLIP).alias(name)
            )
    return frame.with_columns(expressions)


def standardize_market_features(train: pl.DataFrame, apply: pl.DataFrame) -> pl.DataFrame:
    """Z-score ``apply`` with the **training-window** moments and clip to ±5.

    Only :data:`MARKET_FEATURE_NAMES` are transformed; every other column of
    ``apply`` (``signal_date``, ``n_names``, ...) passes through unchanged and
    the column order is preserved. Null and non-finite values stay null; a
    zero-variance training column becomes ``0.0`` instead of raising.

    Args:
        train: Training-window rows; only this frame may provide the moments.
        apply: Rows to standardise (training rows themselves when fitting the
            HMM on the training window).

    Returns:
        A copy of ``apply`` with the shared market features standardised.
    """
    columns = _scaling_columns(train, apply)
    scaling = fit_market_feature_scaling(train.select(columns))
    return scaling.transform(apply)
