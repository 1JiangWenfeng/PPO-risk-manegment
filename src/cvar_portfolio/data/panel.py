"""Normalized daily panel artifact.

The panel is the single board every later stage reads. It is a *lazy* scan of
the read-only source parquet that only:

1. casts ``ts_code`` to string (leading zeros preserved), ``trade_date`` to
   ``Date`` and the numeric fields to ``Float64``;
2. enforces the canonical schema :data:`DAILY_PANEL_COLUMNS`;
3. stops on missing/unexpected columns, unparsable dates, duplicate primary
   keys or impossible price/return units;
4. sorts by ``(ts_code, trade_date)`` and writes one parquet file plus a
   manifest sidecar.

Non-positive ``vwap`` / ``volume`` / ``amt`` rows are *kept* and reported as
warnings: Stage 1 excludes them explicitly downstream and counts the
exclusions, it never silently deletes source rows.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl

from ..config import ExperimentConfig
from ..contracts import (
    COL_TRADE_DATE,
    COL_TS_CODE,
    DAILY_PANEL_COLUMNS,
    SOURCE_COLUMNS,
    ArtifactManifest,
    DataContractError,
    sha256_file,
)
from ..paths import REPO_ROOT, PathEscapeError, resolve_output
from .audit import NONPOSITIVE_COLUMNS, check_price_and_label_scale
from .calendar import to_date_expr

__all__ = [
    "ARTIFACT_ROOTS",
    "build_daily_panel",
    "ensure_artifact_root",
    "read_manifest_sidecar",
]

#: Repository directories where generated artifacts may be written. All of them
#: are gitignored; anything else inside the repository is rejected so a typo
#: cannot commit a 400 MB derived table.
ARTIFACT_ROOTS: tuple[str, ...] = (
    "artifacts",
    "results",
    "models",
    "logs",
    ".pytest_tmp",
    "tmp",
)

NUMERIC_COLUMNS: tuple[str, ...] = tuple(
    column for column in SOURCE_COLUMNS if column not in (COL_TS_CODE, COL_TRADE_DATE)
)


def _manifest_sidecar(output: Path) -> Path:
    return output.with_name(output.name + ".manifest.json")


def read_manifest_sidecar(output: Path) -> dict[str, object]:
    """Return the JSON manifest sidecar written next to ``output``."""
    return json.loads(_manifest_sidecar(Path(output)).read_text(encoding="utf-8"))


def ensure_artifact_root(path: str | Path) -> Path:
    """Reject artifact paths outside the gitignored roots; return the resolved path."""
    path = resolve_output(path)
    relative = path.relative_to(REPO_ROOT)
    if not relative.parts or relative.parts[0] not in ARTIFACT_ROOTS:
        raise PathEscapeError(
            f"artifact path {path} must live under one of {list(ARTIFACT_ROOTS)} "
            "(gitignored output roots); refusing to write elsewhere in the repository"
        )
    return path


def _normalized(scan: pl.LazyFrame) -> pl.LazyFrame:
    schema = scan.collect_schema()
    missing = [column for column in SOURCE_COLUMNS if column not in schema.names()]
    if missing:
        raise DataContractError(
            "source parquet is missing required column(s): " + ", ".join(missing)
        )
    unexpected = [name for name in schema.names() if name not in SOURCE_COLUMNS]
    if unexpected:
        raise DataContractError(
            "source parquet has unexpected column(s) outside the data contract: "
            + ", ".join(unexpected)
        )
    normalized = scan.select(
        [
            pl.col(COL_TS_CODE).cast(pl.String).alias(COL_TS_CODE),
            to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE),
        ]
        + [pl.col(column).cast(pl.Float64).alias(column) for column in NUMERIC_COLUMNS]
    )
    produced = tuple(normalized.collect_schema().names())
    if produced != tuple(DAILY_PANEL_COLUMNS):
        raise DataContractError(
            "normalized panel schema does not match the canonical contract: "
            f"{list(produced)} vs {list(DAILY_PANEL_COLUMNS)}"
        )
    return normalized


def _assert_contract(lf: pl.LazyFrame) -> tuple[int, date, date]:
    stats = (
        lf.select(
            pl.len().alias("rows"),
            pl.col(COL_TRADE_DATE).null_count().alias("bad_dates"),
            pl.col(COL_TS_CODE).null_count().alias("bad_codes"),
            (pl.col(COL_TS_CODE) == "").sum().alias("empty_codes"),
            pl.col(COL_TRADE_DATE).min().alias("min_date"),
            pl.col(COL_TRADE_DATE).max().alias("max_date"),
        )
        .collect()
        .row(0, named=True)
    )
    if stats["bad_dates"]:
        raise DataContractError(
            f"source has {stats['bad_dates']} unparsable trade_date value(s)"
        )
    if stats["bad_codes"] or stats["empty_codes"]:
        raise DataContractError(
            "source has "
            f"{stats['bad_codes']} null and {stats['empty_codes']} empty ts_code value(s)"
        )
    if not stats["rows"]:
        raise DataContractError("source parquet is empty")

    duplicates = (
        lf.group_by([COL_TS_CODE, COL_TRADE_DATE])
        .len()
        .filter(pl.col("len") > 1)
        .select((pl.col("len") - 1).sum().alias("extra"))
        .collect()
        .item()
    )
    if duplicates:
        raise DataContractError(
            f"source has {int(duplicates)} duplicate (ts_code, trade_date) row(s); "
            "refusing to deduplicate silently"
        )

    check_price_and_label_scale(lf)
    return int(stats["rows"]), stats["min_date"], stats["max_date"]


def _report_nonpositive(lf: pl.LazyFrame) -> None:
    row = (
        lf.select(
            [(pl.col(column) <= 0).sum().alias(column) for column in NONPOSITIVE_COLUMNS]
        )
        .collect()
        .row(0, named=True)
    )
    retained = ", ".join(
        f"{column}={int(row[column])}" for column in NONPOSITIVE_COLUMNS if row[column]
    )
    if retained:
        warnings.warn(
            "daily panel retains non-positive execution fields (no rows dropped; "
            "units still unverified): " + retained,
            stacklevel=3,
        )


def build_daily_panel(
    source: Path,
    output: Path,
    config: ExperimentConfig,
) -> ArtifactManifest:
    """Normalize ``source`` into the canonical sorted daily panel at ``output``.

    Args:
        source: Read-only source parquet.
        output: Destination parquet path; must resolve inside a gitignored
            artifact root of this repository.
        config: Frozen experiment configuration (schema version, fingerprint).

    Returns:
        The :class:`ArtifactManifest` of the written file, including row count,
        date range, source hash and content hash.

    Raises:
        DataContractError: Missing/unexpected columns, unparsable dates,
            duplicate primary keys, impossible units, empty source.
        PathEscapeError: ``output`` outside the repository or outside the
            allowed artifact roots.
        FileNotFoundError: ``source`` does not exist.
    """
    src = Path(source)
    if not src.is_file():
        raise FileNotFoundError(f"source parquet not found: {src}")

    destination = resolve_output(output)
    ensure_artifact_root(destination)
    if destination.is_dir():
        raise DataContractError(
            f"panel output {destination} is a directory; a single parquet file is required"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    source_hash = sha256_file(src)
    lf = _normalized(pl.scan_parquet(src))
    expected_rows, min_date, max_date = _assert_contract(lf)
    _report_nonpositive(lf)

    sorted_lf = lf.sort([COL_TS_CODE, COL_TRADE_DATE])
    sorted_lf.sink_parquet(destination, row_group_size=250_000)

    manifest = ArtifactManifest.build(
        destination,
        as_of_date=max_date,
        schema_version=config.project.schema_version,
        config_hash=config.fingerprint(),
    )
    manifest = replace(
        manifest,
        row_count=manifest.row_count if manifest.row_count is not None else expected_rows,
        source_hash=source_hash,
        date_range=(min_date, max_date),
    )
    if manifest.row_count != expected_rows:
        raise DataContractError(
            f"written panel has {manifest.row_count} rows but the validated source "
            f"reported {expected_rows}"
        )
    if sha256_file(src) != source_hash:
        raise DataContractError(
            f"source parquet changed during the build ({src}); a read-only source is required"
        )

    _manifest_sidecar(destination).write_text(manifest.to_json(), encoding="utf-8")
    return manifest
