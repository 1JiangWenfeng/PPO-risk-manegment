"""Read-only audit of the raw A-share parquet.

The audit answers the questions Stage 1 must settle *before* any feature or
model code runs (design sections 4.1, 4.2 and 18):

* structural contract -- row count, key uniqueness, date parseability, dtypes;
* label semantics -- does ``y_ret_1d`` equal the next observed close-to-close
  return of that stock?
* price/turnover pathologies -- null and non-positive counts, OHLC ordering,
  ``vwap`` inside ``[low, high]``, ``pct_chg / 100`` versus the same-day close
  return;
* unresolved data semantics -- adjusted-price method, volume/amount units,
  corporate actions, trading status and the exchange-calendar cross-check.
  These are reported as explicit warnings, never silently assumed correct.

Contract violations (missing columns, duplicate ``(ts_code, trade_date)`` keys,
unparsable dates, impossible units) raise :class:`DataContractError`. Mere
pathologies (non-positive execution fields, OHLC inconsistencies) are counted
and reported but never drop rows -- the cleaned panel keeps them so later
stages can exclude and count them explicitly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import polars as pl

from ..contracts import (
    COL_AMT,
    COL_CLOSE,
    COL_HIGH,
    COL_LOW,
    COL_OPEN,
    COL_PCT_CHG,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_VOLUME,
    COL_VWAP,
    COL_Y_RET_1D,
    SOURCE_COLUMNS,
    DataContractError,
    sha256_file,
)
from .calendar import to_date_expr

__all__ = [
    "LEAD_RETURN_TOLERANCE",
    "NONPOSITIVE_COLUMNS",
    "PCT_CHG_DEVIATION_THRESHOLD",
    "ColumnProfile",
    "DataAuditReport",
    "LeadReturnCheck",
    "OhlcCheck",
    "PctChangeCheck",
    "UNRESOLVED_SEMANTICS",
    "UnresolvedItem",
    "audit_source",
    "check_price_and_label_scale",
]

#: Absolute tolerance for ``y_ret_1d`` versus the lead close return.
LEAD_RETURN_TOLERANCE = 1e-8

#: A ``pct_chg / 100`` deviation larger than this is counted as a mismatch
#: (50 basis points, the threshold used in the historical audit notes).
PCT_CHG_DEVIATION_THRESHOLD = 0.005

#: Columns whose non-positive values must be counted and preserved.
PRICE_COLUMNS: tuple[str, ...] = (COL_OPEN, COL_HIGH, COL_LOW, COL_CLOSE)
EXECUTION_COLUMNS: tuple[str, ...] = (COL_VWAP, COL_VOLUME, COL_AMT)
NONPOSITIVE_COLUMNS: tuple[str, ...] = PRICE_COLUMNS + EXECUTION_COLUMNS

#: Price scale guard: a median positive close outside this band means the file
#: is not in yuan-per-share and the pipeline must not proceed.
MIN_MEDIAN_PRICE = 1e-4
MAX_MEDIAN_PRICE = 1e7

#: Unit guards for the label: one-day returns are fractions, not percent.
MAX_MEDIAN_ABS_LABEL = 0.5
MAX_ABS_LABEL = 10.0


@dataclass(frozen=True, slots=True)
class UnresolvedItem:
    """A data semantic that this audit cannot certify."""

    key: str
    description: str
    severity: str = "warning"


#: Reported on every audit run; corresponds to ``AGENTS.md`` section 8.
UNRESOLVED_SEMANTICS: tuple[UnresolvedItem, ...] = (
    UnresolvedItem(
        key="adjusted_price_method",
        description=(
            "Adjustment method of open/high/low/close/vwap is not certified: close is "
            "not a raw yuan-per-share price (month-end anchors reject that reading) and "
            "the specific forward/backward adjustment algorithm is unknown."
        ),
    ),
    UnresolvedItem(
        key="volume_unit",
        description=(
            "volume unit (shares vs lots) is not certified; historical trials suggest "
            "shares, but no exchange/broker statement has confirmed it."
        ),
    ),
    UnresolvedItem(
        key="amount_unit",
        description=(
            "amt unit (yuan vs thousand yuan vs ten-thousand yuan) is not certified, so "
            "liquidity ranking is only comparable within the same unit assumption."
        ),
    ),
    UnresolvedItem(
        key="corporate_actions",
        description=(
            "Dividend, split and rights-issue event ledger is not certified against the "
            "real source; only synthetic bookkeeping has been validated."
        ),
    ),
    UnresolvedItem(
        key="trading_status",
        description=(
            "ST, suspension, limit-up/limit-down, delisting and newly-listed status are "
            "absent from the source; tradability is proxied by non-positive/zero fields."
        ),
    ),
    UnresolvedItem(
        key="exchange_calendar_cross_check",
        description=(
            "The observed trade_date set has not been cross-checked against an official "
            "SSE/SZSE calendar; missing or extra sessions cannot be detected yet."
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class ColumnProfile:
    """Per-column structural profile."""

    name: str
    dtype: str
    null_count: int
    nonpositive_count: int | None = None


@dataclass(frozen=True, slots=True)
class LeadReturnCheck:
    """``y_ret_1d`` versus the next observed close-to-close return per stock."""

    compared_rows: int
    match_rows: int
    match_rate: float
    tolerance: float
    worst_deviation: float
    null_label_rows: int


@dataclass(frozen=True, slots=True)
class OhlcCheck:
    """Row-wise OHLC ordering and VWAP envelope diagnostics."""

    low_above_open_or_close: int
    high_below_open_or_close: int
    low_above_high: int
    vwap_inside_low_high_rows: int
    vwap_inside_low_high_share: float


@dataclass(frozen=True, slots=True)
class PctChangeCheck:
    """``pct_chg / 100`` versus the same-day close-to-close return."""

    compared_rows: int
    clean_compared_rows: int
    raw_deviation_over_50bps: int
    clean_deviation_over_50bps: int
    within_1bp_share: float
    worst_deviation: float
    excluded_nonpositive_price_rows: int


@dataclass(frozen=True, slots=True)
class DataAuditReport:
    """Full audit record for one source parquet."""

    source_path: str
    source_hash: str
    row_count: int
    distinct_ts_codes: int
    distinct_trade_dates: int
    min_trade_date: Any
    max_trade_date: Any
    columns: tuple[ColumnProfile, ...]
    duplicate_key_count: int
    null_counts: dict[str, int]
    nonpositive_counts: dict[str, int]
    lead_return: LeadReturnCheck
    ohlc: OhlcCheck
    pct_change: PctChangeCheck
    unresolved: tuple[UnresolvedItem, ...] = field(default=UNRESOLVED_SEMANTICS)
    warnings: tuple[str, ...] = ()

    @property
    def dtype_map(self) -> dict[str, str]:
        return {column.name: column.dtype for column in self.columns}

    @property
    def unresolved_keys(self) -> tuple[str, ...]:
        return tuple(item.key for item in self.unresolved)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (dates as ISO strings)."""
        return {
            "source_path": self.source_path,
            "source_hash": self.source_hash,
            "row_count": self.row_count,
            "distinct_ts_codes": self.distinct_ts_codes,
            "distinct_trade_dates": self.distinct_trade_dates,
            "min_trade_date": _iso(self.min_trade_date),
            "max_trade_date": _iso(self.max_trade_date),
            "columns": [
                {
                    "name": column.name,
                    "dtype": column.dtype,
                    "null_count": column.null_count,
                    "nonpositive_count": column.nonpositive_count,
                }
                for column in self.columns
            ],
            "duplicate_key_count": self.duplicate_key_count,
            "null_counts": dict(self.null_counts),
            "nonpositive_counts": dict(self.nonpositive_counts),
            "lead_return": _dataclass_dict(self.lead_return),
            "ohlc": _dataclass_dict(self.ohlc),
            "pct_change": _dataclass_dict(self.pct_change),
            "unresolved": [
                {"key": item.key, "description": item.description, "severity": item.severity}
                for item in self.unresolved
            ],
            "warnings": list(self.warnings),
        }

    def to_json(self) -> str:
        """Return a canonical JSON string (sorted keys, UTF-8 text)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)


def _iso(value: Any) -> str | None:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _dataclass_dict(value: Any) -> dict[str, Any]:
    return {item.name: getattr(value, item.name) for item in fields(value)}


def _require_columns(schema: pl.Schema) -> None:
    missing = [column for column in SOURCE_COLUMNS if column not in schema.names()]
    if missing:
        raise DataContractError(
            "source parquet is missing required column(s): " + ", ".join(missing)
        )
    unexpected = [name for name in schema.names() if name not in SOURCE_COLUMNS]
    if unexpected:
        raise DataContractError(
            "source parquet has unexpected column(s) not covered by the data contract: "
            + ", ".join(unexpected)
        )


def _scan(path: Path) -> pl.LazyFrame:
    scan = pl.scan_parquet(path)
    _require_columns(scan.collect_schema())
    return scan.select(list(SOURCE_COLUMNS)).with_columns(
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE)
    )


def _shape(lf: pl.LazyFrame) -> dict[str, Any]:
    return (
        lf.select(
            pl.len().alias("rows"),
            pl.col(COL_TS_CODE).n_unique().alias("codes"),
            pl.col(COL_TRADE_DATE).n_unique().alias("days"),
            pl.col(COL_TRADE_DATE).min().alias("min_date"),
            pl.col(COL_TRADE_DATE).max().alias("max_date"),
            pl.col(COL_TRADE_DATE).null_count().alias("null_dates"),
        )
        .collect()
        .row(0, named=True)
    )


def _duplicate_rows(lf: pl.LazyFrame) -> int:
    """Return the number of rows beyond the first occurrence of each key."""
    extra = (
        lf.group_by([COL_TS_CODE, COL_TRADE_DATE])
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum().alias("extra"))
        .collect()
        .item()
    )
    return int(extra or 0)


def _null_counts(lf: pl.LazyFrame) -> dict[str, int]:
    frame = lf.select([pl.col(column).null_count().alias(column) for column in SOURCE_COLUMNS])
    row = frame.collect().row(0, named=True)
    return {column: int(row[column]) for column in SOURCE_COLUMNS}


def _nonpositive_counts(lf: pl.LazyFrame) -> dict[str, int]:
    frame = lf.select(
        [(pl.col(column) <= 0).sum().alias(column) for column in NONPOSITIVE_COLUMNS]
    )
    row = frame.collect().row(0, named=True)
    return {column: int(row[column]) for column in NONPOSITIVE_COLUMNS}


def _ohlc(lf: pl.LazyFrame) -> OhlcCheck:
    row = (
        lf.select(
            (pl.col(COL_LOW) > pl.min_horizontal(COL_OPEN, COL_CLOSE))
            .sum()
            .alias("low_above"),
            (pl.col(COL_HIGH) < pl.max_horizontal(COL_OPEN, COL_CLOSE))
            .sum()
            .alias("high_below"),
            (pl.col(COL_LOW) > pl.col(COL_HIGH)).sum().alias("low_gt_high"),
            (
                (pl.col(COL_VWAP) >= pl.col(COL_LOW))
                & (pl.col(COL_VWAP) <= pl.col(COL_HIGH))
            )
            .sum()
            .alias("vwap_inside"),
            pl.len().alias("rows"),
        )
        .collect()
        .row(0, named=True)
    )
    rows = int(row["rows"]) or 1
    return OhlcCheck(
        low_above_open_or_close=int(row["low_above"]),
        high_below_open_or_close=int(row["high_below"]),
        low_above_high=int(row["low_gt_high"]),
        vwap_inside_low_high_rows=int(row["vwap_inside"]),
        vwap_inside_low_high_share=float(row["vwap_inside"]) / rows,
    )


def _label_and_pct_change(lf: pl.LazyFrame) -> tuple[LeadReturnCheck, PctChangeCheck]:
    sorted_frame = lf.select(
        [COL_TS_CODE, COL_TRADE_DATE, COL_CLOSE, COL_PCT_CHG, COL_Y_RET_1D]
    ).sort([COL_TS_CODE, COL_TRADE_DATE])
    sorted_frame = sorted_frame.with_columns(
        pl.col(COL_CLOSE).shift(-1).over(COL_TS_CODE).alias("_lead_close"),
        pl.col(COL_CLOSE).shift(1).over(COL_TS_CODE).alias("_prev_close"),
    )

    lead_dev = (
        pl.col("_lead_close") / pl.col(COL_CLOSE) - 1.0 - pl.col(COL_Y_RET_1D)
    ).abs()
    pct_dev = (
        pl.col(COL_CLOSE) / pl.col("_prev_close") - 1.0 - pl.col(COL_PCT_CHG) / 100.0
    ).abs()
    clean_price = (pl.col("_prev_close") > 0) & (pl.col(COL_CLOSE) > 0)
    lead_valid = lead_dev.is_not_null() & lead_dev.is_finite()

    row = (
        sorted_frame.select(
            pl.col(COL_Y_RET_1D).null_count().alias("null_labels"),
            lead_valid.sum().alias("lead_compared"),
            (lead_valid & (lead_dev <= LEAD_RETURN_TOLERANCE)).sum().alias("lead_match"),
            lead_dev.filter(lead_valid).max().alias("lead_worst"),
            (pct_dev.is_not_null() & pct_dev.is_finite()).sum().alias("pct_compared"),
            clean_price.sum().alias("clean_rows"),
            (
                pct_dev.is_not_null()
                & pct_dev.is_finite()
                & ~clean_price
            )
            .sum()
            .alias("excluded_rows"),
            (pct_dev > PCT_CHG_DEVIATION_THRESHOLD).sum().alias("pct_raw_dev"),
            (
                (pct_dev > PCT_CHG_DEVIATION_THRESHOLD) & clean_price
            )
            .sum()
            .alias("pct_clean_dev"),
            (pct_dev <= 0.0001).filter(clean_price).sum().alias("within_1bp"),
            pct_dev.filter(clean_price & pct_dev.is_finite()).max().alias("pct_worst"),
        )
        .collect()
        .row(0, named=True)
    )

    lead_compared = int(row["lead_compared"])
    lead_match = int(row["lead_match"])
    clean_rows = int(row["clean_rows"]) or 1
    lead = LeadReturnCheck(
        compared_rows=lead_compared,
        match_rows=lead_match,
        match_rate=lead_match / lead_compared if lead_compared else 0.0,
        tolerance=LEAD_RETURN_TOLERANCE,
        worst_deviation=float(row["lead_worst"] or 0.0),
        null_label_rows=int(row["null_labels"]),
    )
    pct = PctChangeCheck(
        compared_rows=int(row["pct_compared"]),
        clean_compared_rows=int(row["clean_rows"]),
        raw_deviation_over_50bps=int(row["pct_raw_dev"]),
        clean_deviation_over_50bps=int(row["pct_clean_dev"]),
        within_1bp_share=float(row["within_1bp"] or 0) / clean_rows,
        worst_deviation=float(row["pct_worst"] or 0.0),
        excluded_nonpositive_price_rows=int(row["excluded_rows"]),
    )
    return lead, pct


def check_price_and_label_scale(lf: pl.LazyFrame) -> None:
    """Refuse sources whose price level or label unit is impossible."""
    row = (
        lf.select(
            pl.col(COL_CLOSE).filter(pl.col(COL_CLOSE) > 0).median().alias("median_close"),
            pl.col(COL_Y_RET_1D).abs().median().alias("median_abs_label"),
            pl.col(COL_Y_RET_1D).abs().max().alias("max_abs_label"),
        )
        .collect()
        .row(0, named=True)
    )
    median_close = row["median_close"]
    if median_close is None or not (
        MIN_MEDIAN_PRICE <= float(median_close) <= MAX_MEDIAN_PRICE
    ):
        raise DataContractError(
            "impossible price units: median positive close is "
            f"{median_close!r}, outside [{MIN_MEDIAN_PRICE}, {MAX_MEDIAN_PRICE}]"
        )
    median_abs_label = row["median_abs_label"]
    if median_abs_label is not None and float(median_abs_label) > MAX_MEDIAN_ABS_LABEL:
        raise DataContractError(
            "impossible return units: median |y_ret_1d| is "
            f"{median_abs_label!r}; labels must be fractions, not percent"
        )
    max_abs_label = row["max_abs_label"]
    if max_abs_label is not None and float(max_abs_label) > MAX_ABS_LABEL:
        raise DataContractError(
            f"impossible return units: max |y_ret_1d| is {max_abs_label!r}, "
            f"above the {MAX_ABS_LABEL} guard"
        )


def audit_source(path: Path) -> DataAuditReport:
    """Audit ``path`` without modifying it and return the measured report.

    Args:
        path: The raw parquet file (read only; never written).

    Returns:
        A :class:`DataAuditReport` with structural counts, label checks, price
        pathology counts and the unresolved data-semantics list.

    Raises:
        DataContractError: On missing/unexpected columns, unparsable dates,
            duplicate ``(ts_code, trade_date)`` keys or impossible units.
        FileNotFoundError: If ``path`` is not a file.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"source parquet not found: {source}")

    source_hash = sha256_file(source)
    schema = pl.scan_parquet(source).collect_schema()
    dtype_map = {name: str(dtype) for name, dtype in schema.items()}
    lf = _scan(source)

    shape = _shape(lf)
    if shape["null_dates"]:
        raise DataContractError(
            f"source has {shape['null_dates']} unparsable trade_date value(s)"
        )
    if shape["rows"] == 0:
        raise DataContractError(f"source parquet is empty: {source}")

    duplicates = _duplicate_rows(lf)
    if duplicates:
        raise DataContractError(
            f"source has {duplicates} duplicate (ts_code, trade_date) row(s); the "
            "pipeline stops instead of silently deduplicating"
        )

    check_price_and_label_scale(lf)

    null_counts = _null_counts(lf)
    nonpositive_counts = _nonpositive_counts(lf)
    ohlc = _ohlc(lf)
    lead, pct = _label_and_pct_change(lf)

    columns = tuple(
        ColumnProfile(
            name=name,
            dtype=dtype_map.get(name, "unknown"),
            null_count=null_counts[name],
            nonpositive_count=nonpositive_counts.get(name),
        )
        for name in SOURCE_COLUMNS
    )

    warnings: list[str] = []
    if ohlc.low_above_open_or_close:
        warnings.append(
            f"OHLC: {ohlc.low_above_open_or_close} row(s) have low > min(open, close)"
        )
    if ohlc.high_below_open_or_close:
        warnings.append(
            f"OHLC: {ohlc.high_below_open_or_close} row(s) have high < max(open, close)"
        )
    if ohlc.low_above_high:
        warnings.append(f"OHLC: {ohlc.low_above_high} row(s) have low > high")
    if ohlc.vwap_inside_low_high_share < 1.0:
        warnings.append(
            "VWAP: only "
            f"{ohlc.vwap_inside_low_high_share:.8f} of rows have low <= vwap <= high"
        )
    if pct.clean_deviation_over_50bps:
        warnings.append(
            f"pct_chg: {pct.clean_deviation_over_50bps} rows with positive prices deviate "
            f"more than 50bps from the same-day close return (worst {pct.worst_deviation:.6f})"
        )
    retained = ", ".join(
        f"{column}={count}"
        for column, count in nonpositive_counts.items()
        if count
    )
    if retained:
        warnings.append(
            "non-positive values retained (never dropped, units unverified): " + retained
        )
    warnings.append(
        "y_ret_1d matches the next observed close-to-close return for "
        f"{lead.match_rate:.6f} of {lead.compared_rows} comparable rows"
    )

    return DataAuditReport(
        source_path=str(source),
        source_hash=source_hash,
        row_count=int(shape["rows"]),
        distinct_ts_codes=int(shape["codes"]),
        distinct_trade_dates=int(shape["days"]),
        min_trade_date=shape["min_date"],
        max_trade_date=shape["max_date"],
        columns=columns,
        duplicate_key_count=duplicates,
        null_counts=null_counts,
        nonpositive_counts=nonpositive_counts,
        lead_return=lead,
        ohlc=ohlc,
        pct_change=pct,
        warnings=tuple(warnings),
    )
