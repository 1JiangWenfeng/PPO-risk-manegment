"""Point-in-time weekly stock features (design §9.2, §16; plan Stage 2 Task 1).

``build_weekly_stock_feature_table`` returns **raw** features, one row per
``(signal_date, ts_code)``; ``build_weekly_stock_features`` additionally applies
the frozen per-date transform of :mod:`cvar_portfolio.features.transforms`
(1%/99% winsorisation then a cross-sectional z-score) to every continuous
feature column, which is the matrix Stage 3 consumes.

Point-in-time contract
----------------------
The panel is truncated to ``trade_date <= max(signal_date)`` *before* any
statistic is computed, and every window is strictly backward-looking over the
stock's own valid observations (a valid observation is positive ``volume``,
positive ``amt`` and positive ``close``; the panel keeps non-positive rows and
they are simply not observations). A row at a later trade date therefore
cannot change an earlier signal date: the appended row is either beyond the
truncation bound or only enters windows that end after it. Both cases are
pinned by ``tests/unit/features/test_stock_features.py``.

Window definitions (``n`` is a number of *daily returns*, so ``ret_n`` consumes
``n + 1`` valid closes; a window with fewer observations yields null, never a
partial statistic):

* ``ret_n`` = ``close_t / close_{t-n} - 1``; ``reversal_5`` = ``-ret_5``;
* ``vol_n`` = population standard deviation (``ddof=0``) of the ``n`` daily
  returns times ``sqrt(252)``;
* ``downside_vol_n`` = ``sqrt(mean(negative_return^2)) * sqrt(252)`` over the
  negative returns inside the window (0.0 when none are negative);
* ``mdd_n`` = ``-(min(close / running_max(close) - 1))`` over the window, so it
  is ``>= 0``;
* ``hl_range_20`` / ``close_vwap_dev_20`` = mean of ``(high-low)/close`` and
  ``(close-vwap)/vwap`` over 20 observations (non-positive inputs excluded);
* ``log_X_20``, ``X_change`` (= ``log(mean_5 / mean_20)``) and
  ``X_stability_20`` (= ``std_20 / mean_20``, population std) for
  ``amt``/``volume``/``turn``;
* ``amihud_20`` = mean of ``|daily_return| / amt`` over 20 observations scaled
  by ``1e8``;
* ``beta_60`` = ``cov(r_stock, r_market) / var(r_market)`` and
  ``resid_vol_60`` = ``std(r_stock - beta * r_market) * sqrt(252)`` over the
  trailing 60 paired observations, using population moments.

Market proxy: the equal-weight market return of a date is the mean of
``pct_chg / 100`` across that date's model universe. When ``signal_dates``
carries the Stage 1 weekly universe (``ts_code`` and, optionally, ``eligible``)
the names eligible in that ISO week are used; otherwise -- or for dates whose
week has no universe row -- all names present in the panel on that date are
used (documented fallback, no fabrication).

Universe contract: when ``signal_dates`` contains ``ts_code`` it is treated as
the point-in-time universe table and only its ``eligible`` rows (all rows when
the flag is absent) are emitted, because §9.2 standardises inside the current
model universe. With only a ``signal_date`` column, every name that already has
a panel row at or before that date is emitted.

The label column ``y_ret_1d`` is never selected from the panel (column pruning
happens in the lazy scan) and never appears in :data:`STOCK_FEATURE_NAMES`; both
facts are asserted at import time and again when the builder runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from ..config import ExperimentConfig
from ..contracts import (
    COL_AMT,
    COL_CLOSE,
    COL_ELIGIBLE,
    COL_HIGH,
    COL_LOW,
    COL_PCT_CHG,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_TURN,
    COL_VOLUME,
    COL_VWAP,
    COL_Y_RET_1D,
    LABEL_ONLY_COLUMNS,
    DataContractError,
)
from ..data.calendar import ISO_WEEK_FORMAT, to_date_expr
from .transforms import winsorize_zscore_by_date

__all__ = [
    "FEATURE_VERSION",
    "REGIME_PROBABILITY_COLUMNS",
    "STOCK_FEATURE_NAMES",
    "build_weekly_stock_feature_table",
    "build_weekly_stock_features",
]

#: Version tag written on every emitted row (Stage 3 pins it in its manifest).
FEATURE_VERSION = "stock_features_v1"

RETURN_FEATURE_NAMES: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    "ret_120",
    "reversal_5",
)
VOLATILITY_FEATURE_NAMES: tuple[str, ...] = ("vol_5", "vol_20", "vol_60")
DOWNSIDE_FEATURE_NAMES: tuple[str, ...] = (
    "downside_vol_5",
    "downside_vol_20",
    "downside_vol_60",
)
DRAWDOWN_FEATURE_NAMES: tuple[str, ...] = ("mdd_20", "mdd_60")
STRUCTURE_FEATURE_NAMES: tuple[str, ...] = ("hl_range_20", "close_vwap_dev_20")
LIQUIDITY_FEATURE_NAMES: tuple[str, ...] = (
    "log_amt_20",
    "amt_change",
    "amt_stability_20",
    "log_volume_20",
    "volume_change",
    "volume_stability_20",
    "log_turn_20",
    "turn_change",
    "turn_stability_20",
)
ILLIQUIDITY_FEATURE_NAMES: tuple[str, ...] = ("amihud_20",)
MARKET_FEATURE_NAMES: tuple[str, ...] = ("beta_60", "resid_vol_60")

#: Ordered continuous feature names; Stage 3 imports this exact list.
STOCK_FEATURE_NAMES: tuple[str, ...] = (
    *RETURN_FEATURE_NAMES,
    *VOLATILITY_FEATURE_NAMES,
    *DOWNSIDE_FEATURE_NAMES,
    *DRAWDOWN_FEATURE_NAMES,
    *STRUCTURE_FEATURE_NAMES,
    *LIQUIDITY_FEATURE_NAMES,
    *ILLIQUIDITY_FEATURE_NAMES,
    *MARKET_FEATURE_NAMES,
)

#: Three-state HMM probabilities, filled only when a table is injected.
REGIME_PROBABILITY_COLUMNS: tuple[str, ...] = ("p_low", "p_normal", "p_stress")

COL_FEATURE_VERSION = "feature_version"
COL_FEATURES_COMPLETE = "features_complete"

_RETURN_WINDOWS: tuple[int, ...] = (1, 5, 10, 20, 60, 120)
_VOLATILITY_WINDOWS: tuple[int, ...] = (5, 20, 60)
_DOWNSIDE_WINDOWS: tuple[int, ...] = (5, 20, 60)
_DRAWDOWN_WINDOWS: tuple[int, ...] = (20, 60)
_SHORT_WINDOW = 5
_LONG_WINDOW = 20
_STRUCTURE_WINDOW = 20
_BETA_WINDOW = 60
_ANNUALIZATION = math.sqrt(252.0)
_AMIHUD_SCALE = 1.0e8

#: Market proxy column (internal).
COL_MARKET_RETURN = "mkt_ret"

_PANEL_INPUT_COLUMNS: tuple[str, ...] = (
    COL_TS_CODE,
    COL_TRADE_DATE,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VWAP,
    COL_PCT_CHG,
    COL_VOLUME,
    COL_AMT,
    COL_TURN,
)

_PANEL_NUMERIC_COLUMNS: tuple[str, ...] = tuple(
    column for column in _PANEL_INPUT_COLUMNS if column not in (COL_TS_CODE, COL_TRADE_DATE)
)


def _assert_label_isolation() -> None:
    """Fail loudly if a label-only column ever becomes a model input."""
    leaked_names = set(STOCK_FEATURE_NAMES) & set(LABEL_ONLY_COLUMNS)
    leaked_inputs = set(_PANEL_INPUT_COLUMNS) & set(LABEL_ONLY_COLUMNS)
    if leaked_names or leaked_inputs:
        raise RuntimeError(
            "label leakage guard: label-only column(s) "
            f"{sorted(leaked_names | leaked_inputs)} must never be a stock feature"
        )
    if COL_Y_RET_1D in STOCK_FEATURE_NAMES or COL_Y_RET_1D in _PANEL_INPUT_COLUMNS:
        raise RuntimeError(
            f"{COL_Y_RET_1D!r} is a label (design §16) and must never enter the "
            "feature matrix"
        )


_assert_label_isolation()


@dataclass(frozen=True, slots=True)
class _Schedule:
    """Normalised signal dates plus the universe pairs they imply."""

    dates: pl.DataFrame
    pairs: pl.DataFrame | None
    membership: pl.DataFrame | None


def _empty_schedule() -> _Schedule:
    return _Schedule(
        dates=pl.DataFrame(schema={COL_SIGNAL_DATE: pl.Date}),
        pairs=None,
        membership=None,
    )


def _normalize_signal_dates(signal_dates: pl.DataFrame) -> _Schedule:
    if not isinstance(signal_dates, pl.DataFrame):
        raise TypeError(
            f"signal_dates must be a polars DataFrame, got {type(signal_dates).__name__}"
        )
    if COL_SIGNAL_DATE not in signal_dates.columns:
        raise DataContractError(
            f"signal_dates must contain a {COL_SIGNAL_DATE!r} column (design §6)"
        )
    parsed = signal_dates.with_columns(
        to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE)
    )
    if parsed[COL_SIGNAL_DATE].null_count():
        raise DataContractError("signal_dates contains unparsable signal_date value(s)")

    if COL_TS_CODE in parsed.columns:
        selected = parsed
        if COL_ELIGIBLE in parsed.columns:
            selected = parsed.filter(pl.col(COL_ELIGIBLE).fill_null(False))
        pairs = (
            selected.select(COL_SIGNAL_DATE, COL_TS_CODE)
            .drop_nulls()
            .unique()
            .sort([COL_TS_CODE, COL_SIGNAL_DATE])
        )
        if pairs.height == 0:
            return _Schedule(
                dates=pl.DataFrame(schema={COL_SIGNAL_DATE: pl.Date}),
                pairs=pairs,
                membership=None,
            )
        membership = (
            pairs.select(
                pl.col(COL_SIGNAL_DATE).dt.strftime(ISO_WEEK_FORMAT).alias("_week_id"),
                pl.col(COL_TS_CODE),
            )
            .unique()
            .sort(["_week_id", COL_TS_CODE])
        )
        dates = pairs.select(COL_SIGNAL_DATE).unique().sort(COL_SIGNAL_DATE)
        return _Schedule(dates=dates, pairs=pairs, membership=membership)

    dates = parsed.select(COL_SIGNAL_DATE).unique().sort(COL_SIGNAL_DATE)
    return _Schedule(dates=dates, pairs=None, membership=None)


def _empty_feature_frame() -> pl.DataFrame:
    schema: dict[str, pl.DataType] = {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        COL_FEATURE_VERSION: pl.String,
        **{name: pl.Float64 for name in STOCK_FEATURE_NAMES},
        **{name: pl.Float64 for name in REGIME_PROBABILITY_COLUMNS},
        COL_FEATURES_COMPLETE: pl.Boolean,
    }
    return pl.DataFrame(schema=schema)


def _prepare_panel(panel: pl.LazyFrame, cutoff: date) -> pl.DataFrame:
    """Select the (label-free) input columns and truncate at ``cutoff``."""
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
    return frame.with_columns(
        [pl.col(column).cast(pl.Float64, strict=False) for column in _PANEL_NUMERIC_COLUMNS]
    ).sort([COL_TS_CODE, COL_TRADE_DATE])


def _market_daily_returns(
    daily: pl.DataFrame, membership: pl.DataFrame | None
) -> pl.DataFrame:
    """Equal-weight market return per trade date (see module docstring)."""
    returns = (
        daily.select(
            COL_TS_CODE,
            COL_TRADE_DATE,
            (pl.col(COL_PCT_CHG) / 100.0).alias(COL_MARKET_RETURN),
        )
        .filter(
            pl.col(COL_MARKET_RETURN).is_not_null() & pl.col(COL_MARKET_RETURN).is_finite()
        )
    )
    if membership is not None and membership.height:
        keyed = returns.with_columns(
            pl.col(COL_TRADE_DATE).dt.strftime(ISO_WEEK_FORMAT).alias("_week_id")
        )
        returns = keyed.join(membership, on=["_week_id", COL_TS_CODE], how="inner")
    return (
        returns.group_by(COL_TRADE_DATE)
        .agg(pl.col(COL_MARKET_RETURN).mean().alias(COL_MARKET_RETURN))
        .sort(COL_TRADE_DATE)
    )


def _valid_observation() -> pl.Expr:
    return (
        (pl.col(COL_VOLUME) > 0).fill_null(False)
        & (pl.col(COL_AMT) > 0).fill_null(False)
        & (pl.col(COL_CLOSE) > 0).fill_null(False)
    )


def _base_observations(daily: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
    observations = (
        daily.filter(_valid_observation())
        .select(
            COL_TS_CODE,
            COL_TRADE_DATE,
            COL_HIGH,
            COL_LOW,
            COL_CLOSE,
            COL_VWAP,
            COL_AMT,
            COL_VOLUME,
            COL_TURN,
        )
        .join(market, on=COL_TRADE_DATE, how="left")
        .sort([COL_TS_CODE, COL_TRADE_DATE])
    )
    previous_close = pl.col(COL_CLOSE).shift(1).over(COL_TS_CODE)
    return observations.with_columns(
        (pl.col(COL_CLOSE) / previous_close - 1.0).alias("ret_1")
    )


def _rolling(expression: pl.Expr, window: int, *, mean: bool) -> pl.Expr:
    if mean:
        return expression.rolling_mean(window, min_samples=window).over(COL_TS_CODE)
    return expression.rolling_std(window, min_samples=window, ddof=0).over(COL_TS_CODE)


def _family_frame(
    observations: pl.DataFrame, expressions: list[pl.Expr]
) -> pl.DataFrame:
    """Evaluate one feature family and keep only its keys and final columns."""
    names = [expression.meta.output_name() for expression in expressions]
    return observations.with_columns(expressions).select(
        [COL_TS_CODE, COL_TRADE_DATE, *names]
    )


def _return_features(observations: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    for window in _RETURN_WINDOWS:
        expressions.append(
            (
                pl.col(COL_CLOSE)
                / pl.col(COL_CLOSE).shift(window).over(COL_TS_CODE)
                - 1.0
            ).alias(f"ret_{window}")
        )
    five_day = pl.col(COL_CLOSE) / pl.col(COL_CLOSE).shift(5).over(COL_TS_CODE) - 1.0
    expressions.append((-five_day).alias("reversal_5"))
    return _family_frame(observations, expressions)


def _volatility_features(observations: pl.DataFrame) -> pl.DataFrame:
    returns = pl.col("ret_1")
    expressions: list[pl.Expr] = [
        (_rolling(returns, window, mean=False) * _ANNUALIZATION).alias(f"vol_{window}")
        for window in _VOLATILITY_WINDOWS
    ]

    negative_squared = returns.clip(upper_bound=0.0) ** 2
    negative_count = (returns < 0).cast(pl.Float64, strict=False)
    for window in _DOWNSIDE_WINDOWS:
        squared_sum = (
            negative_squared.rolling_sum(window, min_samples=window).over(COL_TS_CODE)
        )
        count = negative_count.rolling_sum(window, min_samples=window).over(COL_TS_CODE)
        expressions.append(
            (
                pl.when(count.is_null())
                .then(pl.lit(None, dtype=pl.Float64))
                .when(count == 0.0)
                .then(pl.lit(0.0))
                .otherwise((squared_sum / count).sqrt())
                * _ANNUALIZATION
            ).alias(f"downside_vol_{window}")
        )
    return _family_frame(observations, expressions)


def _rolling_max_drawdown(close: np.ndarray, window: int) -> np.ndarray:
    """``-(min(close / running_max - 1))`` over each trailing window."""
    result = np.full(close.size, np.nan)
    if close.size >= window:
        windows = sliding_window_view(close, window)
        running_max = np.maximum.accumulate(windows, axis=1)
        result[window - 1 :] = 1.0 - (windows / running_max).min(axis=1)
    return result


def _drawdown_features(observations: pl.DataFrame) -> pl.DataFrame:
    closes = observations[COL_CLOSE].to_numpy()
    codes = observations[COL_TS_CODE].to_numpy()
    columns = {name: np.full(closes.size, np.nan) for name in DRAWDOWN_FEATURE_NAMES}
    if closes.size:
        starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
        stops = np.r_[starts[1:], closes.size]
        for start, stop in zip(starts, stops, strict=True):
            segment = closes[start:stop]
            for window in _DRAWDOWN_WINDOWS:
                columns[f"mdd_{window}"][start:stop] = _rolling_max_drawdown(
                    segment, window
                )
    return observations.select(COL_TS_CODE, COL_TRADE_DATE).with_columns(
        [
            pl.Series(name, values, nan_to_null=True)
            for name, values in columns.items()
        ]
    )


def _structure_features(observations: pl.DataFrame) -> pl.DataFrame:
    finite_high_low = (
        (pl.col(COL_HIGH) > 0).fill_null(False) & (pl.col(COL_LOW) > 0).fill_null(False)
    )
    hl_range = (
        pl.when(finite_high_low)
        .then((pl.col(COL_HIGH) - pl.col(COL_LOW)) / pl.col(COL_CLOSE))
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    vwap_deviation = (
        pl.when((pl.col(COL_VWAP) > 0).fill_null(False))
        .then((pl.col(COL_CLOSE) - pl.col(COL_VWAP)) / pl.col(COL_VWAP))
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    return _family_frame(
        observations,
        [
            _rolling(hl_range, _STRUCTURE_WINDOW, mean=True).alias("hl_range_20"),
            _rolling(vwap_deviation, _STRUCTURE_WINDOW, mean=True).alias(
                "close_vwap_dev_20"
            ),
        ],
    )


def _liquidity_features(observations: pl.DataFrame) -> pl.DataFrame:
    expressions: list[pl.Expr] = []
    for name, column in (("amt", COL_AMT), ("volume", COL_VOLUME), ("turn", COL_TURN)):
        value = (
            pl.when((pl.col(column) > 0).fill_null(False))
            .then(pl.col(column))
            .otherwise(pl.lit(None, dtype=pl.Float64))
        )
        long_mean = _rolling(value, _LONG_WINDOW, mean=True)
        long_std = _rolling(value, _LONG_WINDOW, mean=False)
        short_mean = _rolling(value, _SHORT_WINDOW, mean=True)
        expressions += [
            long_mean.log1p().alias(f"log_{name}_20"),
            (short_mean / long_mean).log().alias(f"{name}_change"),
            (long_std / long_mean).alias(f"{name}_stability_20"),
        ]
    amihud = _rolling(
        pl.col("ret_1").abs() / pl.col(COL_AMT), _LONG_WINDOW, mean=True
    ) * _AMIHUD_SCALE
    expressions.append(amihud.alias("amihud_20"))
    return _family_frame(observations, expressions)


def _market_features(observations: pl.DataFrame) -> pl.DataFrame:
    stock = pl.col("ret_1")
    market = pl.col(COL_MARKET_RETURN)
    paired = (
        stock.is_not_null()
        & market.is_not_null()
        & stock.is_finite()
        & market.is_finite()
    )
    stock_paired = (
        pl.when(paired).then(stock).otherwise(pl.lit(None, dtype=pl.Float64))
    )
    market_paired = (
        pl.when(paired).then(market).otherwise(pl.lit(None, dtype=pl.Float64))
    )

    def window_sum(expression: pl.Expr) -> pl.Expr:
        return expression.rolling_sum(_BETA_WINDOW, min_samples=_BETA_WINDOW).over(
            COL_TS_CODE
        )

    count = float(_BETA_WINDOW)
    mean_stock = window_sum(stock_paired) / count
    mean_market = window_sum(market_paired) / count
    mean_stock_squared = window_sum(stock_paired * stock_paired) / count
    mean_market_squared = window_sum(market_paired * market_paired) / count
    mean_cross = window_sum(stock_paired * market_paired) / count

    covariance = mean_cross - mean_stock * mean_market
    variance_market = mean_market_squared - mean_market * mean_market
    variance_stock = mean_stock_squared - mean_stock * mean_stock
    beta = (
        pl.when(variance_market > 0.0)
        .then(covariance / variance_market)
        .otherwise(pl.lit(None, dtype=pl.Float64))
    )
    residual_variance = (variance_stock - beta * beta * variance_market).clip(
        lower_bound=0.0
    )
    return _family_frame(
        observations,
        [
            beta.alias("beta_60"),
            (residual_variance.sqrt() * _ANNUALIZATION).alias("resid_vol_60"),
        ],
    )


_FEATURE_FAMILIES: tuple[Callable[[pl.DataFrame], pl.DataFrame], ...] = (
    _return_features,
    _volatility_features,
    _drawdown_features,
    _structure_features,
    _liquidity_features,
    _market_features,
)


def _panel_pairs(daily: pl.DataFrame, dates: pl.DataFrame) -> pl.DataFrame:
    """Every name that already has a panel row at or before each signal date."""
    first_seen = daily.group_by(COL_TS_CODE).agg(
        pl.col(COL_TRADE_DATE).min().alias("_first_trade_date")
    )
    return (
        dates.join(first_seen, how="cross")
        .filter(pl.col("_first_trade_date") <= pl.col(COL_SIGNAL_DATE))
        .select(COL_SIGNAL_DATE, COL_TS_CODE)
        .sort([COL_TS_CODE, COL_SIGNAL_DATE])
    )


def _at_signal_dates(pairs: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """Backward as-of join of row-level features onto the signal-date pairs."""
    names = [
        column
        for column in features.columns
        if column not in (COL_TS_CODE, COL_TRADE_DATE)
    ]
    joined = pairs.join_asof(
        features.sort([COL_TS_CODE, COL_TRADE_DATE]),
        left_on=COL_SIGNAL_DATE,
        right_on=COL_TRADE_DATE,
        by=COL_TS_CODE,
        strategy="backward",
        coalesce=False,
        check_sortedness=False,
    )
    return joined.select(names)


def _attach_regime(
    frame: pl.DataFrame, regime_probs: pl.DataFrame | None
) -> pl.DataFrame:
    """Left-join the injected HMM probabilities; never fabricate them."""
    if regime_probs is None:
        return frame.with_columns(
            [
                pl.lit(None, dtype=pl.Float64).alias(column)
                for column in REGIME_PROBABILITY_COLUMNS
            ]
        )
    if not isinstance(regime_probs, pl.DataFrame):
        raise TypeError(
            f"regime_probs must be a polars DataFrame, got {type(regime_probs).__name__}"
        )
    missing = [
        column
        for column in (COL_SIGNAL_DATE, *REGIME_PROBABILITY_COLUMNS)
        if column not in regime_probs.columns
    ]
    if missing:
        raise DataContractError(
            "regime_probs is missing required column(s): " + ", ".join(missing)
        )
    probabilities = regime_probs.with_columns(
        to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE),
        *[pl.col(column).cast(pl.Float64, strict=False) for column in REGIME_PROBABILITY_COLUMNS],
    )
    keys = [COL_SIGNAL_DATE] + ([COL_TS_CODE] if COL_TS_CODE in probabilities.columns else [])
    probabilities = probabilities.select([*keys, *REGIME_PROBABILITY_COLUMNS]).unique(
        subset=keys, keep="last"
    )
    return frame.join(probabilities, on=keys, how="left")


def build_weekly_stock_feature_table(
    panel: pl.LazyFrame,
    signal_dates: pl.DataFrame,
    config: ExperimentConfig,
    *,
    regime_probs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Return raw point-in-time stock features per ``(signal_date, ts_code)``.

    Args:
        panel: Normalized daily panel (Stage 1). The label column is never read.
        signal_dates: At minimum a ``signal_date`` column; when it also carries
            ``ts_code`` (and optionally ``eligible``) it is used as the Stage 1
            weekly universe and only eligible rows are emitted.
        config: Frozen experiment configuration (``configs/main.yaml``).
        regime_probs: Optional ``(signal_date[, ts_code], p_low, p_normal,
            p_stress)`` table. Without it the three probability columns stay
            null and are excluded from ``features_complete``.

    Returns:
        One row per pair with the ordered :data:`STOCK_FEATURE_NAMES`, the three
        regime probabilities, ``feature_version`` and a boolean
        ``features_complete`` (every required feature non-null and finite).
        No standardisation is applied here; use
        :func:`build_weekly_stock_features` for the Stage 3 matrix.

    Raises:
        DataContractError: If the panel or the signal dates violate the
            contracts described in the module docstring.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError(
            f"config must be an ExperimentConfig, got {type(config).__name__}"
        )
    _assert_label_isolation()

    schedule = _normalize_signal_dates(signal_dates)
    if schedule.dates.height == 0:
        return _empty_feature_frame()
    if schedule.pairs is not None and schedule.pairs.height == 0:
        return _empty_feature_frame()

    cutoff = schedule.dates[COL_SIGNAL_DATE].max()
    daily = _prepare_panel(panel, cutoff)
    if daily.height == 0:
        return _empty_feature_frame()

    market = _market_daily_returns(daily, schedule.membership)
    observations = _base_observations(daily, market)

    pairs = (
        schedule.pairs
        if schedule.pairs is not None
        else _panel_pairs(daily, schedule.dates)
    )
    if pairs.height == 0:
        return _empty_feature_frame()

    parts = [_at_signal_dates(pairs, family(observations)) for family in _FEATURE_FAMILIES]
    heights = {part.height for part in parts}
    if heights != {pairs.height}:
        raise DataContractError(
            "internal alignment error: feature family height "
            f"{sorted(heights)} does not match the {pairs.height} signal-date pairs"
        )
    raw = pl.concat([pairs, *parts], how="horizontal_extend")
    raw = _attach_regime(raw, regime_probs)

    required = list(STOCK_FEATURE_NAMES)
    if regime_probs is not None:
        required += list(REGIME_PROBABILITY_COLUMNS)
    completeness = pl.all_horizontal(
        [pl.col(column).is_not_null() & pl.col(column).is_finite() for column in required]
    )

    return (
        raw.with_columns(
            pl.lit(FEATURE_VERSION, dtype=pl.String).alias(COL_FEATURE_VERSION),
            completeness.alias(COL_FEATURES_COMPLETE),
        )
        .select(
            [
                COL_SIGNAL_DATE,
                COL_TS_CODE,
                COL_FEATURE_VERSION,
                *STOCK_FEATURE_NAMES,
                *REGIME_PROBABILITY_COLUMNS,
                COL_FEATURES_COMPLETE,
            ]
        )
        .sort([COL_SIGNAL_DATE, COL_TS_CODE])
    )


def build_weekly_stock_features(
    panel: pl.LazyFrame,
    signal_dates: pl.DataFrame,
    config: ExperimentConfig,
    *,
    regime_probs: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Stage 3 input matrix: raw features plus the frozen per-date transform.

    Calls :func:`build_weekly_stock_feature_table` and then winsorises and
    cross-sectionally z-scores every column of :data:`STOCK_FEATURE_NAMES`
    inside each signal date, using ``config.alpha.winsorize_quantiles``. The
    regime probabilities, ``feature_version`` and ``features_complete`` are
    never transformed.
    """
    table = build_weekly_stock_feature_table(
        panel, signal_dates, config, regime_probs=regime_probs
    )
    if table.height == 0:
        return table
    lower, upper = config.alpha.winsorize_quantiles
    return winsorize_zscore_by_date(
        table, list(STOCK_FEATURE_NAMES), lower=lower, upper=upper
    )
