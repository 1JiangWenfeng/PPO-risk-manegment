"""Point-in-time weekly model universe (design sections 6, 7.1 and 16).

For one signal date the eligibility pipeline is applied in the frozen order
and stops at the first failure:

1. at least ``min_history_days`` (252) valid observations strictly before the
   signal date, where valid means ``volume > 0 and amt > 0``;
2. at least ``recent20_min`` (18) valid observations among the last 20 trading
   dates of the calendar, inclusive of the signal date;
3. at least ``recent5_min`` (4) valid observations among the last 5 trading
   dates, inclusive;
4. the signal-day row itself must trade (positive volume and amount);
5. required features must be complete -- a ``features_complete`` boolean column
   may be injected by Stage 2; when absent every name is treated as complete;
6. the surviving names are ranked by the trailing-20-day average amount
   (mean over valid observations only) descending, ties by ``ts_code``
   ascending, and the first ``universe.size`` names are kept. Names below the
   cutoff are kept in the table with ``below_liquidity_cutoff`` so the
   exclusion ledger is complete; short pools are never padded.

All windows are anchored on the *calendar* trading dates, never on a stock's
own observation count, so a suspended name cannot borrow history it does not
have. The panel is truncated at the as-of date before any statistic is
computed, which makes appending future rows a no-op for earlier dates.

The implementation evaluates every ``(ts_code, signal_date)`` pair with three
as-of joins against per-stock cumulative counters instead of scanning the
panel once per date; the result is identical to concatenating single-date
calls and is what :func:`build_weekly_universes` returns.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl

from ..config import ExperimentConfig
from ..contracts import (
    CALENDAR_COLUMNS,
    COL_AMT,
    COL_AVG_AMT_20,
    COL_ELIGIBLE,
    COL_EXCLUSION_REASON,
    COL_IS_SIGNAL_DATE,
    COL_LIQUIDITY_RANK,
    COL_NEXT_TRADE_DATE,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_VOLUME,
    ArtifactManifest,
    DataContractError,
)
from ..paths import resolve_output
from .calendar import to_date_expr
from .panel import _manifest_sidecar, ensure_artifact_root

__all__ = [
    "EXCLUSION_FEATURES_INCOMPLETE",
    "EXCLUSION_INSUFFICIENT_HISTORY",
    "EXCLUSION_LIQUIDITY_CUTOFF",
    "EXCLUSION_NOT_TRADING_ON_SIGNAL",
    "EXCLUSION_REASONS",
    "EXCLUSION_RECENT20_INCOMPLETE",
    "EXCLUSION_RECENT5_INCOMPLETE",
    "FEATURES_COMPLETE_COLUMN",
    "build_universe",
    "build_weekly_universes",
    "normalize_calendar",
    "panel_trade_dates",
    "summarize_universe",
    "write_table_artifact",
]

#: Optional boolean panel column injected by Stage 2 once features exist.
FEATURES_COMPLETE_COLUMN = "features_complete"

EXCLUSION_INSUFFICIENT_HISTORY = "insufficient_history"
EXCLUSION_RECENT20_INCOMPLETE = "recent20_incomplete"
EXCLUSION_RECENT5_INCOMPLETE = "recent5_incomplete"
EXCLUSION_NOT_TRADING_ON_SIGNAL = "not_trading_on_signal"
EXCLUSION_FEATURES_INCOMPLETE = "features_incomplete"
EXCLUSION_LIQUIDITY_CUTOFF = "below_liquidity_cutoff"

#: Stable exclusion vocabulary; the order is the evaluation order.
EXCLUSION_REASONS: tuple[str, ...] = (
    EXCLUSION_INSUFFICIENT_HISTORY,
    EXCLUSION_RECENT20_INCOMPLETE,
    EXCLUSION_RECENT5_INCOMPLETE,
    EXCLUSION_NOT_TRADING_ON_SIGNAL,
    EXCLUSION_FEATURES_INCOMPLETE,
    EXCLUSION_LIQUIDITY_CUTOFF,
)

_PANEL_REQUIRED_COLUMNS: tuple[str, ...] = (
    COL_TS_CODE,
    COL_TRADE_DATE,
    COL_VOLUME,
    COL_AMT,
)

_UNIVERSE_SCHEMA: dict[str, pl.DataType] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_TS_CODE: pl.String,
    COL_AVG_AMT_20: pl.Float64,
    COL_LIQUIDITY_RANK: pl.Int64,
    COL_ELIGIBLE: pl.Boolean,
    COL_EXCLUSION_REASON: pl.String,
}


def _empty_universe() -> pl.DataFrame:
    return pl.DataFrame(schema=_UNIVERSE_SCHEMA)


def normalize_calendar(calendar: pl.DataFrame) -> pl.DataFrame:
    """Validate a trading-calendar frame and return it sorted with parsed dates."""
    if not isinstance(calendar, pl.DataFrame):
        raise TypeError(f"calendar must be a polars DataFrame, got {type(calendar).__name__}")
    missing = [column for column in CALENDAR_COLUMNS if column not in calendar.columns]
    if missing:
        raise DataContractError(
            "calendar is missing required column(s): " + ", ".join(missing)
        )
    frame = calendar.select(list(CALENDAR_COLUMNS)).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE),
        to_date_expr(COL_NEXT_TRADE_DATE).alias(COL_NEXT_TRADE_DATE),
        pl.col(COL_IS_SIGNAL_DATE).cast(pl.Boolean, strict=False).alias(COL_IS_SIGNAL_DATE),
    ).sort(COL_TRADE_DATE)
    if frame[COL_TRADE_DATE].null_count():
        raise DataContractError("calendar has unparsable trade_date value(s)")
    if frame[COL_TRADE_DATE].n_unique() != frame.height:
        raise DataContractError("calendar has duplicate trade_date value(s)")
    if frame[COL_IS_SIGNAL_DATE].null_count() or frame.height == 0:
        raise DataContractError("calendar has no usable is_signal_date values")
    return frame


def panel_trade_dates(panel: pl.LazyFrame) -> set[date]:
    """Return the distinct parsed ``trade_date`` values of ``panel``."""
    if not isinstance(panel, pl.LazyFrame):
        raise TypeError(f"panel must be a polars LazyFrame, got {type(panel).__name__}")
    schema = panel.collect_schema()
    if COL_TRADE_DATE not in schema.names():
        raise DataContractError(f"panel is missing required column {COL_TRADE_DATE!r}")
    if COL_TS_CODE not in schema.names():
        raise DataContractError(f"panel is missing required column {COL_TS_CODE!r}")
    series = panel.select(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE)
    ).unique().collect()[COL_TRADE_DATE]
    if series.null_count():
        raise DataContractError("panel has unparsable trade_date value(s)")
    return set(series.to_list())


def _check_panel_schema(panel: pl.LazyFrame) -> tuple[list[str], bool]:
    schema = panel.collect_schema()
    names = schema.names()
    missing = [column for column in _PANEL_REQUIRED_COLUMNS if column not in names]
    if missing:
        raise DataContractError(
            "panel is missing required column(s): " + ", ".join(missing)
        )
    has_features = FEATURES_COMPLETE_COLUMN in names
    columns = list(_PANEL_REQUIRED_COLUMNS) + ([FEATURES_COMPLETE_COLUMN] if has_features else [])
    return columns, has_features


def _signal_schedule(
    calendar: pl.DataFrame, config: ExperimentConfig, dates: tuple[date, ...]
) -> pl.DataFrame:
    """Signal dates with the trailing-window boundary dates of the calendar."""
    universe = config.universe
    schedule = (
        calendar.with_columns(
            pl.col(COL_TRADE_DATE).shift(universe.recent20_days).alias("_boundary20"),
            pl.col(COL_TRADE_DATE).shift(universe.recent5_days).alias("_boundary5"),
        )
        .filter(pl.col(COL_TRADE_DATE).is_in(list(dates)))
        .select(
            pl.col(COL_TRADE_DATE).alias(COL_SIGNAL_DATE),
            pl.col("_boundary20"),
            pl.col("_boundary5"),
        )
    )
    scheduled = set(schedule[COL_SIGNAL_DATE].to_list())
    unknown = sorted(set(dates) - scheduled)
    if unknown:
        raise DataContractError(
            f"as-of date(s) not present in the trading calendar: {[d.isoformat() for d in unknown[:3]]}"
        )
    return schedule


def _asof_counters(
    prepared: pl.LazyFrame, schedule: pl.DataFrame
) -> pl.LazyFrame:
    """Join cumulative valid/amount counters onto every (stock, signal) pair."""
    codes = (
        prepared.select(pl.col(COL_TS_CODE)).unique().sort(COL_TS_CODE).collect()
    )
    grid = codes.join(schedule, how="cross").sort([COL_TS_CODE, COL_SIGNAL_DATE])

    ordered = prepared.sort([COL_TS_CODE, COL_TRADE_DATE])

    signal_match = ordered.select(
        [
            COL_TS_CODE,
            COL_TRADE_DATE,
            pl.col("_cum_valid").alias("_cum_valid_signal"),
            pl.col("_cum_amt").alias("_cum_amt_signal"),
            pl.col("_valid").alias("_valid_signal"),
            pl.col("_signal_ok").alias("_signal_ok_signal"),
            pl.col("_features_complete").alias("_features_signal"),
        ]
    )
    joined = grid.lazy().join_asof(
        signal_match,
        left_on=COL_SIGNAL_DATE,
        right_on=COL_TRADE_DATE,
        by=COL_TS_CODE,
        strategy="backward",
        coalesce=False,
        check_sortedness=False,
    ).rename({COL_TRADE_DATE: "_matched_date"})

    boundary20 = ordered.select(
        [
            COL_TS_CODE,
            COL_TRADE_DATE,
            pl.col("_cum_valid").alias("_cum_valid_b20"),
            pl.col("_cum_amt").alias("_cum_amt_b20"),
        ]
    )
    joined = joined.join_asof(
        boundary20,
        left_on="_boundary20",
        right_on=COL_TRADE_DATE,
        by=COL_TS_CODE,
        strategy="backward",
        coalesce=False,
        check_sortedness=False,
    ).rename({COL_TRADE_DATE: "_b20_matched"})

    boundary5 = ordered.select(
        [
            COL_TS_CODE,
            COL_TRADE_DATE,
            pl.col("_cum_valid").alias("_cum_valid_b5"),
            pl.col("_cum_amt").alias("_cum_amt_b5"),
        ]
    )
    joined = joined.join_asof(
        boundary5,
        left_on="_boundary5",
        right_on=COL_TRADE_DATE,
        by=COL_TS_CODE,
        strategy="backward",
        coalesce=False,
        check_sortedness=False,
    ).rename({COL_TRADE_DATE: "_b5_matched"})

    return joined.filter(pl.col("_matched_date").is_not_null())


def _universe_for_dates(
    panel: pl.LazyFrame,
    calendar: pl.DataFrame,
    config: ExperimentConfig,
    dates: tuple[date, ...],
) -> pl.DataFrame:
    if not dates:
        return _empty_universe()
    universe = config.universe
    prepared_columns, has_features = _check_panel_schema(panel)
    cutoff = max(dates)

    frame = panel.select(prepared_columns).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE)
    )
    null_dates = frame.select(pl.col(COL_TRADE_DATE).null_count()).collect().item()
    if null_dates:
        raise DataContractError(f"panel has {null_dates} unparsable trade_date value(s)")
    frame = frame.filter(pl.col(COL_TRADE_DATE) <= cutoff)

    cal = normalize_calendar(calendar)
    known_dates = set(cal[COL_TRADE_DATE].to_list())
    unknown = sorted(set(panel_trade_dates(frame)) - known_dates)
    if unknown:
        raise DataContractError(
            "panel has trade date(s) absent from the trading calendar, e.g. "
            + ", ".join(d.isoformat() for d in unknown[:3])
        )
    schedule = _signal_schedule(cal, config, dates)

    valid = (pl.col(COL_VOLUME) > 0).fill_null(False) & (pl.col(COL_AMT) > 0).fill_null(False)
    signal_ok = pl.lit(True)
    if universe.require_positive_signal_volume:
        signal_ok = signal_ok & (pl.col(COL_VOLUME) > 0).fill_null(False)
    if universe.require_positive_signal_amount:
        signal_ok = signal_ok & (pl.col(COL_AMT) > 0).fill_null(False)
    features = (
        pl.col(FEATURES_COMPLETE_COLUMN).cast(pl.Boolean, strict=False)
        if has_features
        else pl.lit(True)
    )

    prepared = (
        frame.with_columns(
            valid.cast(pl.Int64).alias("_valid"),
            pl.when(valid).then(pl.col(COL_AMT)).otherwise(pl.lit(0.0)).alias("_valid_amt"),
            signal_ok.alias("_signal_ok"),
            features.alias("_features_complete"),
        )
        .sort([COL_TS_CODE, COL_TRADE_DATE])
        .with_columns(
            pl.col("_valid").cum_sum().over(COL_TS_CODE).alias("_cum_valid"),
            pl.col("_valid_amt").cum_sum().over(COL_TS_CODE).alias("_cum_amt"),
        )
        .select(
            [
                COL_TS_CODE,
                COL_TRADE_DATE,
                "_cum_valid",
                "_cum_amt",
                "_valid",
                "_signal_ok",
                "_features_complete",
            ]
        )
    )

    joined = _asof_counters(prepared, schedule)

    cum_signal = pl.col("_cum_valid_signal").fill_null(0)
    cum_amt_signal = pl.col("_cum_amt_signal").fill_null(0.0)
    valid20 = cum_signal - pl.col("_cum_valid_b20").fill_null(0)
    valid5 = cum_signal - pl.col("_cum_valid_b5").fill_null(0)
    amt20_sum = cum_amt_signal - pl.col("_cum_amt_b20").fill_null(0.0)
    has_signal_row = pl.col("_matched_date") == pl.col(COL_SIGNAL_DATE)

    evaluated = joined.with_columns(
        (
            cum_signal
            - pl.when(has_signal_row)
            .then(pl.col("_valid_signal").fill_null(0))
            .otherwise(0)
        ).alias("_prior_valid"),
        valid20.alias("_valid20"),
        valid5.alias("_valid5"),
        pl.when(valid20 > 0).then(amt20_sum / valid20).otherwise(None).alias(COL_AVG_AMT_20),
        (has_signal_row & pl.col("_signal_ok_signal").fill_null(False)).alias("_trading_ok"),
        pl.col("_features_signal").fill_null(False).alias("_features_ok"),
    ).with_columns(
        pl.when(pl.col("_prior_valid") < universe.min_history_days)
        .then(pl.lit(EXCLUSION_INSUFFICIENT_HISTORY))
        .when(pl.col("_valid20") < universe.recent20_min)
        .then(pl.lit(EXCLUSION_RECENT20_INCOMPLETE))
        .when(pl.col("_valid5") < universe.recent5_min)
        .then(pl.lit(EXCLUSION_RECENT5_INCOMPLETE))
        .when(~pl.col("_trading_ok"))
        .then(pl.lit(EXCLUSION_NOT_TRADING_ON_SIGNAL))
        .when(~pl.col("_features_ok"))
        .then(pl.lit(EXCLUSION_FEATURES_INCOMPLETE))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias(COL_EXCLUSION_REASON)
    )

    evaluated_frame = evaluated.collect()

    candidates = (
        evaluated_frame.filter(pl.col(COL_EXCLUSION_REASON).is_null())
        .sort(
            [COL_SIGNAL_DATE, COL_AVG_AMT_20, COL_TS_CODE],
            descending=[False, True, False],
        )
        .with_columns(
            pl.col(COL_TS_CODE)
            .cum_count()
            .over(COL_SIGNAL_DATE)
            .cast(pl.Int64)
            .alias(COL_LIQUIDITY_RANK)
        )
        .select([COL_SIGNAL_DATE, COL_TS_CODE, COL_LIQUIDITY_RANK])
    )

    ranked = evaluated_frame.join(
        candidates, on=[COL_SIGNAL_DATE, COL_TS_CODE], how="left"
    )
    ranked = ranked.with_columns(
        (
            pl.col(COL_LIQUIDITY_RANK).is_not_null()
            & (pl.col(COL_LIQUIDITY_RANK) <= universe.size)
        ).alias(COL_ELIGIBLE)
    ).with_columns(
        pl.when(pl.col(COL_ELIGIBLE))
        .then(pl.lit(None, dtype=pl.String))
        .when(pl.col(COL_LIQUIDITY_RANK).is_not_null())
        .then(pl.lit(EXCLUSION_LIQUIDITY_CUTOFF))
        .otherwise(pl.col(COL_EXCLUSION_REASON))
        .alias(COL_EXCLUSION_REASON)
    )

    return ranked.select(
        [
            pl.col(COL_SIGNAL_DATE),
            pl.col(COL_TS_CODE),
            pl.col(COL_AVG_AMT_20).cast(pl.Float64),
            pl.col(COL_LIQUIDITY_RANK).cast(pl.Int64),
            pl.col(COL_ELIGIBLE).cast(pl.Boolean),
            pl.col(COL_EXCLUSION_REASON).cast(pl.String),
        ]
    ).sort(
        [COL_SIGNAL_DATE, COL_ELIGIBLE, COL_LIQUIDITY_RANK, COL_TS_CODE],
        descending=[False, True, False, False],
        nulls_last=True,
    )


def build_universe(
    panel: pl.LazyFrame,
    calendar: pl.DataFrame,
    *,
    as_of_date: date,
    config: ExperimentConfig,
) -> pl.DataFrame:
    """Return the point-in-time model universe evaluated at ``as_of_date``.

    The table keeps every evaluated name (eligible or not) so exclusion
    reasons are auditable; ``eligible`` marks the top ``config.universe.size``
    by trailing-20-day average amount. Names that have no panel row at or
    before the as-of date are not listed yet and are omitted entirely.
    """
    if not isinstance(as_of_date, date) or hasattr(as_of_date, "hour"):
        raise TypeError(f"as_of_date must be a datetime.date, got {as_of_date!r}")
    if as_of_date not in panel_trade_dates(panel):
        raise DataContractError(f"as-of date {as_of_date} has no rows in the panel")
    return _universe_for_dates(panel, calendar, config, (as_of_date,))


def build_weekly_universes(
    panel: pl.LazyFrame,
    calendar: pl.DataFrame,
    config: ExperimentConfig,
) -> pl.DataFrame:
    """Concatenated per-signal-date universes for every observed signal date."""
    cal = normalize_calendar(calendar)
    observed = panel_trade_dates(panel)
    dates = tuple(
        trade_date
        for trade_date in cal.filter(pl.col(COL_IS_SIGNAL_DATE))[COL_TRADE_DATE].to_list()
        if trade_date in observed
    )
    return _universe_for_dates(panel, cal, config, dates)


def summarize_universe(
    universe: pl.DataFrame, config: ExperimentConfig
) -> pl.DataFrame:
    """Per-date count of evaluated / eligible names and of each exclusion reason."""
    if universe.height == 0:
        return pl.DataFrame(
            schema={
                COL_SIGNAL_DATE: pl.Date,
                "n_evaluated": pl.UInt32,
                "n_eligible": pl.UInt32,
                **{f"n_{reason}": pl.UInt32 for reason in EXCLUSION_REASONS},
                "below_top_n": pl.Boolean,
            }
        )
    aggregations: list[pl.Expr] = [
        pl.len().alias("n_evaluated"),
        pl.col(COL_ELIGIBLE).sum().alias("n_eligible"),
    ]
    aggregations += [
        (pl.col(COL_EXCLUSION_REASON) == reason).sum().alias(f"n_{reason}")
        for reason in EXCLUSION_REASONS
    ]
    return (
        universe.group_by(COL_SIGNAL_DATE)
        .agg(aggregations)
        .sort(COL_SIGNAL_DATE)
        .with_columns(
            (pl.col("n_eligible") < config.universe.size).alias("below_top_n")
        )
    )


def write_table_artifact(
    frame: pl.DataFrame,
    path: str | Path,
    *,
    config: ExperimentConfig,
    date_column: str = COL_SIGNAL_DATE,
    as_of_date: date | None = None,
    source_hash: str | None = None,
) -> ArtifactManifest:
    """Write ``frame`` as parquet plus a manifest sidecar; return the manifest."""
    if frame.height == 0:
        raise DataContractError(f"refusing to write an empty artifact: {path}")
    if date_column not in frame.columns:
        raise DataContractError(f"artifact frame has no {date_column!r} column")
    destination = ensure_artifact_root(resolve_output(path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(destination)

    first = frame[date_column].min()
    last = frame[date_column].max()
    manifest = ArtifactManifest.build(
        destination,
        as_of_date=as_of_date if as_of_date is not None else last,
        schema_version=config.project.schema_version,
        config_hash=config.fingerprint(),
    )
    manifest = replace(manifest, date_range=(first, last), source_hash=source_hash)
    _manifest_sidecar(destination).write_text(manifest.to_json(), encoding="utf-8")
    return manifest
