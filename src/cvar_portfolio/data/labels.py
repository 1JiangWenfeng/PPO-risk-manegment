"""Execution-aligned weekly labels (design sections 6, 9.1 and 16).

A label for signal date ``t`` is the VWAP return from the *next market trading
date* of ``t`` (entry) to the next market trading date of the *next signal
date* (exit). Both dates come from the trading calendar, so a holiday-shortened
week still yields one signal and one next-market-day execution, and a
suspended stock never shifts its own entry or exit date.

If the entry or exit row is missing or its ``vwap`` is non-positive, only that
stock-week label is dropped; the remaining members of the query group keep
their labels. Query groups with fewer than two surviving labels are omitted
and audited, because a cross-sectional bin cannot be formed from one name.

``relevance_20`` is the equal-frequency label of design section 9.1: within a
signal date the surviving labels are ordered by ``(forward_vwap_return
ascending, ts_code ascending)`` and mapped to ``0..19``, so the best observed
return always receives ``label_range[1]`` (19) and the worst receives 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from ..config import ExperimentConfig
from ..contracts import (
    COL_ELIGIBLE,
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_VWAP,
    WEEKLY_LABEL_COLUMNS,
    ArtifactManifest,
    DataContractError,
    sha256_file,
)
from ..paths import resolve_output
from .calendar import to_date_expr
from .panel import ensure_artifact_root
from .universe import (
    build_weekly_universes,
    normalize_calendar,
    summarize_universe,
    write_table_artifact,
)

__all__ = [
    "LABEL_DROP_EXIT_VWAP",
    "LABEL_DROP_ENTRY_VWAP",
    "LABEL_DROP_GROUP",
    "LABEL_DROP_MISSING_ENTRY_ROW",
    "LABEL_DROP_MISSING_EXIT_ROW",
    "LABEL_DROP_NO_EXECUTION_DATE",
    "LABEL_DROP_REASONS",
    "LABEL_MIN_GROUP_SIZE",
    "LabelBuild",
    "Stage1Artifacts",
    "build_label_table",
    "build_stage1_artifacts",
    "build_weekly_labels",
]

LABEL_DROP_NO_EXECUTION_DATE = "no_execution_date"
LABEL_DROP_MISSING_ENTRY_ROW = "missing_entry_row"
LABEL_DROP_MISSING_EXIT_ROW = "missing_exit_row"
LABEL_DROP_ENTRY_VWAP = "nonpositive_entry_vwap"
LABEL_DROP_EXIT_VWAP = "nonpositive_exit_vwap"
LABEL_DROP_GROUP = "group_below_min_labels"

#: Stable drop vocabulary, in evaluation order.
LABEL_DROP_REASONS: tuple[str, ...] = (
    LABEL_DROP_NO_EXECUTION_DATE,
    LABEL_DROP_MISSING_ENTRY_ROW,
    LABEL_DROP_MISSING_EXIT_ROW,
    LABEL_DROP_ENTRY_VWAP,
    LABEL_DROP_EXIT_VWAP,
    LABEL_DROP_GROUP,
)

#: Design section 6: a one-name query group cannot form a cross-sectional rank.
LABEL_MIN_GROUP_SIZE = 2

_LABEL_SCHEMA: dict[str, pl.DataType] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_TS_CODE: pl.String,
    COL_ENTRY_DATE: pl.Date,
    COL_EXIT_DATE: pl.Date,
    COL_FORWARD_VWAP_RETURN: pl.Float64,
    COL_RELEVANCE_20: pl.Int64,
}

_DROP_SCHEMA: dict[str, pl.DataType] = {
    COL_SIGNAL_DATE: pl.Date,
    "reason": pl.String,
    "count": pl.Int64,
}


def _empty_labels() -> pl.DataFrame:
    return pl.DataFrame(schema=_LABEL_SCHEMA)


def _empty_drops() -> pl.DataFrame:
    return pl.DataFrame(schema=_DROP_SCHEMA)


@dataclass(frozen=True, slots=True)
class LabelBuild:
    """Label table plus the per-date drop ledger."""

    labels: pl.DataFrame
    drops: pl.DataFrame


@dataclass(slots=True)
class Stage1Artifacts:
    """Written Stage 1 artifacts, their manifests, and the audit frames."""

    manifests: dict[str, ArtifactManifest]
    universe: pl.DataFrame
    labels: pl.DataFrame
    universe_diagnostics: pl.DataFrame
    label_drops: pl.DataFrame


def _signal_schedule(calendar: pl.DataFrame) -> pl.DataFrame:
    """Signal dates with entry (next trading date) and exit (next signal's entry)."""
    signals = calendar.filter(pl.col(COL_IS_SIGNAL_DATE)).sort(COL_TRADE_DATE)
    return signals.select(
        pl.col(COL_TRADE_DATE).alias(COL_SIGNAL_DATE),
        pl.col(COL_NEXT_TRADE_DATE).alias(COL_ENTRY_DATE),
        pl.col(COL_NEXT_TRADE_DATE).shift(-1).alias(COL_EXIT_DATE),
    )


def _check_panel(panel: pl.LazyFrame) -> pl.LazyFrame:
    if not isinstance(panel, pl.LazyFrame):
        raise TypeError(f"panel must be a polars LazyFrame, got {type(panel).__name__}")
    schema = panel.collect_schema()
    missing = [column for column in (COL_TS_CODE, COL_TRADE_DATE, COL_VWAP) if column not in schema.names()]
    if missing:
        raise DataContractError(
            "panel is missing required column(s): " + ", ".join(missing)
        )
    return panel.select([COL_TS_CODE, COL_TRADE_DATE, COL_VWAP]).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE)
    )


def _execution_prices(
    panel: pl.LazyFrame,
    execution_dates: list[date],
    column: str,
) -> pl.DataFrame:
    """Rows of ``panel`` on the scheduled execution dates, one per stock."""
    if not execution_dates:
        return pl.DataFrame(
            schema={
                COL_TS_CODE: pl.String,
                COL_TRADE_DATE: pl.Date,
                column: pl.Float64,
                f"{column}_row": pl.Boolean,
            }
        )
    frame = _check_panel(panel)
    null_dates = frame.select(pl.col(COL_TRADE_DATE).null_count()).collect().item()
    if null_dates:
        raise DataContractError(f"panel has {null_dates} unparsable trade_date value(s)")
    frame = frame.filter(pl.col(COL_TRADE_DATE).is_in(execution_dates))
    duplicated = (
        frame.group_by([COL_TS_CODE, COL_TRADE_DATE])
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    if duplicated:
        raise DataContractError(
            "panel has duplicate (ts_code, trade_date) rows on scheduled execution "
            "dates; refusing to fan out labels"
        )
    return frame.select(
        [
            COL_TS_CODE,
            COL_TRADE_DATE,
            pl.col(COL_VWAP).alias(column),
            pl.lit(True).alias(f"{column}_row"),
        ]
    ).collect()


def build_label_table(
    universe: pl.DataFrame,
    panel: pl.LazyFrame,
    calendar: pl.DataFrame,
    config: ExperimentConfig,
) -> LabelBuild:
    """Build the weekly label table from an already computed universe."""
    if not isinstance(universe, pl.DataFrame):
        raise TypeError(f"universe must be a polars DataFrame, got {type(universe).__name__}")
    missing = [
        column
        for column in (COL_SIGNAL_DATE, COL_TS_CODE, COL_ELIGIBLE)
        if column not in universe.columns
    ]
    if missing:
        raise DataContractError(
            "universe is missing required column(s): " + ", ".join(missing)
        )

    cal = normalize_calendar(calendar)
    eligible = (
        universe.select(
            to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE),
            pl.col(COL_TS_CODE),
            pl.col(COL_ELIGIBLE).cast(pl.Boolean, strict=False),
        )
        .filter(pl.col(COL_ELIGIBLE).fill_null(False))
        .select([COL_SIGNAL_DATE, COL_TS_CODE])
    )
    if eligible.height == 0:
        return LabelBuild(labels=_empty_labels(), drops=_empty_drops())

    frame = eligible.join(_signal_schedule(cal), on=COL_SIGNAL_DATE, how="left")
    late = frame.filter(
        pl.col(COL_ENTRY_DATE).is_not_null() & (pl.col(COL_ENTRY_DATE) <= pl.col(COL_SIGNAL_DATE))
    )
    if late.height:
        raise DataContractError(
            f"{late.height} label(s) would enter at or before their signal date; "
            "the trading calendar must be strictly forward looking"
        )

    entry_dates = [value for value in frame[COL_ENTRY_DATE].drop_nulls().unique().to_list()]
    exit_dates = [value for value in frame[COL_EXIT_DATE].drop_nulls().unique().to_list()]
    entry_rows = _execution_prices(panel, entry_dates, f"_{COL_ENTRY_DATE}_vwap")
    exit_rows = _execution_prices(panel, exit_dates, f"_{COL_EXIT_DATE}_vwap")

    merged = frame.join(
        entry_rows,
        left_on=[COL_TS_CODE, COL_ENTRY_DATE],
        right_on=[COL_TS_CODE, COL_TRADE_DATE],
        how="left",
    ).join(
        exit_rows,
        left_on=[COL_TS_CODE, COL_EXIT_DATE],
        right_on=[COL_TS_CODE, COL_TRADE_DATE],
        how="left",
    )

    entry_vwap = pl.col(f"_{COL_ENTRY_DATE}_vwap")
    exit_vwap = pl.col(f"_{COL_EXIT_DATE}_vwap")
    drop_reason = (
        pl.when(
            pl.col(COL_ENTRY_DATE).is_null() | pl.col(COL_EXIT_DATE).is_null()
        )
        .then(pl.lit(LABEL_DROP_NO_EXECUTION_DATE))
        .when(pl.col(f"_{COL_ENTRY_DATE}_vwap_row").is_null())
        .then(pl.lit(LABEL_DROP_MISSING_ENTRY_ROW))
        .when(pl.col(f"_{COL_EXIT_DATE}_vwap_row").is_null())
        .then(pl.lit(LABEL_DROP_MISSING_EXIT_ROW))
        .when(entry_vwap.is_null() | (entry_vwap <= 0))
        .then(pl.lit(LABEL_DROP_ENTRY_VWAP))
        .when(exit_vwap.is_null() | (exit_vwap <= 0))
        .then(pl.lit(LABEL_DROP_EXIT_VWAP))
        .otherwise(pl.lit(None, dtype=pl.String))
    )
    merged = merged.with_columns(drop_reason.alias("_drop_reason")).with_columns(
        pl.when(pl.col("_drop_reason").is_null())
        .then(exit_vwap / entry_vwap - 1.0)
        .otherwise(None)
        .cast(pl.Float64)
        .alias(COL_FORWARD_VWAP_RETURN)
    )

    dropped = (
        merged.filter(pl.col("_drop_reason").is_not_null())
        .group_by([COL_SIGNAL_DATE, "_drop_reason"])
        .agg(pl.len().cast(pl.Int64).alias("count"))
        .rename({"_drop_reason": "reason"})
    )

    valid = merged.filter(pl.col("_drop_reason").is_null()).select(
        [
            COL_SIGNAL_DATE,
            COL_TS_CODE,
            COL_ENTRY_DATE,
            COL_EXIT_DATE,
            COL_FORWARD_VWAP_RETURN,
        ]
    )
    sizes = valid.group_by(COL_SIGNAL_DATE).agg(pl.len().alias("_group_size"))
    small = sizes.filter(pl.col("_group_size") < LABEL_MIN_GROUP_SIZE)
    group_drops = small.select(
        pl.col(COL_SIGNAL_DATE),
        pl.lit(LABEL_DROP_GROUP).alias("reason"),
        pl.col("_group_size").cast(pl.Int64).alias("count"),
    )
    valid = (
        valid.join(sizes, on=COL_SIGNAL_DATE, how="left")
        .filter(pl.col("_group_size") >= LABEL_MIN_GROUP_SIZE)
        .drop("_group_size")
    )

    bins = config.alpha.label_bins
    group_size = pl.len().over(COL_SIGNAL_DATE).cast(pl.Int64)
    rank0 = (
        pl.col(COL_TS_CODE).cum_count().over(COL_SIGNAL_DATE).cast(pl.Int64) - 1
    )
    # Equal-frequency bins (design section 9.1). For groups at least as large as
    # the bin count, floor(rank0 * bins / n) already puts the best return in the
    # top bin and the worst in bin 0. A smaller group cannot reach the top bin
    # with that formula, so it is stretched over the full 0..bins-1 range to keep
    # the stated invariant (best -> bins-1, worst -> 0); every group has at
    # least LABEL_MIN_GROUP_SIZE members, so ``group_size - 1`` is positive.
    binned = (
        pl.when(group_size >= bins)
        .then(rank0 * bins // group_size)
        .otherwise(rank0 * (bins - 1) // (group_size - 1))
    )
    labels = (
        valid.sort([COL_SIGNAL_DATE, COL_FORWARD_VWAP_RETURN, COL_TS_CODE])
        .with_columns(
            pl.min_horizontal(binned, pl.lit(bins - 1))
            .cast(pl.Int64)
            .alias(COL_RELEVANCE_20)
        )
        .select(list(WEEKLY_LABEL_COLUMNS))
        .sort([COL_SIGNAL_DATE, COL_TS_CODE])
    )

    drops = (
        pl.concat(
            [
                dropped.select([COL_SIGNAL_DATE, "reason", "count"]),
                group_drops.select([COL_SIGNAL_DATE, "reason", "count"]),
            ],
            how="vertical",
        )
        .sort([COL_SIGNAL_DATE, "reason"])
        if dropped.height or group_drops.height
        else _empty_drops()
    )
    return LabelBuild(labels=labels, drops=drops)


def build_weekly_labels(
    panel: pl.LazyFrame, calendar: pl.DataFrame, config: ExperimentConfig
) -> pl.DataFrame:
    """Full Stage 1 label table from the raw panel and calendar.

    The universe is rebuilt internally so the function is self-contained; the
    artifact writer reuses :func:`build_label_table` to avoid building it twice.
    """
    universe = build_weekly_universes(panel, calendar, config)
    return build_label_table(universe, panel, calendar, config).labels


def build_stage1_artifacts(
    panel: str | Path | pl.LazyFrame,
    calendar: str | Path | pl.DataFrame,
    out_dir: str | Path,
    config: ExperimentConfig,
    *,
    source_hash: str | None = None,
    write_labels: bool = True,
) -> Stage1Artifacts:
    """Persist the weekly universe and label tables with manifests.

    ``panel``/``calendar`` may be file paths (parquet) or in-memory frames. The
    output directory must resolve inside a gitignored artifact root. With
    ``write_labels=False`` only the universe table is written (``--stage
    universe``), and the returned label frames are empty.
    """
    if isinstance(panel, (str, Path)):
        panel_lf = pl.scan_parquet(panel)
        source_hash = source_hash or sha256_file(panel)
    else:
        panel_lf = panel

    if isinstance(calendar, (str, Path)):
        calendar_frame = pl.read_parquet(calendar)
    else:
        calendar_frame = calendar

    universe = build_weekly_universes(panel_lf, calendar_frame, config)
    diagnostics = summarize_universe(universe, config)
    if write_labels:
        label_build = build_label_table(universe, panel_lf, calendar_frame, config)
    else:
        label_build = LabelBuild(labels=_empty_labels(), drops=_empty_drops())

    out = ensure_artifact_root(resolve_output(out_dir))
    out.mkdir(parents=True, exist_ok=True)

    universe_path = out / "universe" / "weekly_universe.parquet"
    manifests = {
        "universe": write_table_artifact(
            universe, universe_path, config=config, source_hash=source_hash
        )
    }

    diagnostics_path = universe_path.with_name("universe_diagnostics.json")
    diagnostics_path.write_text(diagnostics.write_json(), encoding="utf-8")

    if write_labels:
        labels_path = out / "labels" / "weekly_labels.parquet"
        manifests["labels"] = write_table_artifact(
            label_build.labels, labels_path, config=config, source_hash=source_hash
        )
        drops_path = labels_path.with_name("label_drops.json")
        drops_path.write_text(label_build.drops.write_json(), encoding="utf-8")

    return Stage1Artifacts(
        manifests=manifests,
        universe=universe,
        labels=label_build.labels,
        universe_diagnostics=diagnostics,
        label_drops=label_build.drops,
    )
