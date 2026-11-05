"""Shared data contracts for the research pipeline.

This module owns the *names* of every intermediate table column and the
:class:`ArtifactManifest` record attached to every generated artifact. Later
stages (panel, universe, labels, scores, weights, ledger) must import these
constants instead of re-typing literals, so that a column rename is a single
edit and a manifest is always available for auditing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .paths import relative_to_repo, resolve_output

__all__ = [
    "ACTUAL_WEIGHT_COLUMNS",
    "ArtifactManifest",
    "CALENDAR_COLUMNS",
    "COL_ACTUAL_WEIGHT",
    "COL_AMT",
    "COL_AVG_AMT_20",
    "COL_BUDGET",
    "COL_CASH",
    "COL_CASH_FLOW",
    "COL_CASH_FLOOR",
    "COL_CASH_WEIGHT",
    "COL_CLOSE",
    "COL_COST",
    "COL_CVAR_BUDGET",
    "COL_CVAR_BUDGET_VIOLATION",
    "COL_CVAR_RESIDUAL",
    "COL_ELIGIBLE",
    "COL_ENTRY_DATE",
    "COL_EXCLUSION_REASON",
    "COL_EXEC_DATE",
    "COL_EXIT_DATE",
    "COL_FILL_STATUS",
    "COL_FILLED_NOTIONAL",
    "COL_FILLED_WEIGHT",
    "COL_FORWARD_VWAP_RETURN",
    "COL_GAMMA",
    "COL_GROSS_EXPOSURE",
    "COL_HIGH",
    "COL_IS_INCUMBENT",
    "COL_IS_SIGNAL_DATE",
    "COL_IS_STALE",
    "COL_LIQUIDITY_RANK",
    "COL_LOW",
    "COL_MODEL",
    "COL_NAV",
    "COL_NEXT_TRADE_DATE",
    "COL_OBJECTIVE_VALUE",
    "COL_OPEN",
    "COL_PCT_CHG",
    "COL_RANK",
    "COL_RELEVANCE_20",
    "COL_SCORE",
    "COL_SCORE_PERCENTILE",
    "COL_SHARES",
    "COL_SIDE",
    "COL_SIGNAL_DATE",
    "COL_SOLVER_STATUS",
    "COL_STOCK_CAP",
    "COL_TARGET_WEIGHT",
    "COL_TRADE_DATE",
    "COL_TURN",
    "COL_TURNOVER",
    "COL_TS_CODE",
    "COL_UNFILLED_NOTIONAL",
    "COL_VOLUME",
    "COL_VWAP",
    "COL_WEEK_ID",
    "COL_Y_RET_1D",
    "DAILY_PANEL_COLUMNS",
    "DAILY_PANEL_FEATURE_COLUMNS",
    "DataContractError",
    "LABEL_ONLY_COLUMNS",
    "LEDGER_CASH_EVENT_COLUMNS",
    "LEDGER_POSITION_COLUMNS",
    "LEDGER_TRADE_COLUMNS",
    "SCORE_COLUMNS",
    "SOLVE_LOG_COLUMNS",
    "SOURCE_COLUMNS",
    "TARGET_WEIGHT_COLUMNS",
    "WEEKLY_LABEL_COLUMNS",
    "WEEKLY_UNIVERSE_COLUMNS",
    "sha256_file",
]

# --- identifiers -----------------------------------------------------------
COL_TS_CODE = "ts_code"
COL_TRADE_DATE = "trade_date"
COL_SIGNAL_DATE = "signal_date"
COL_EXEC_DATE = "exec_date"
COL_ENTRY_DATE = "entry_date"
COL_EXIT_DATE = "exit_date"
COL_WEEK_ID = "week_id"
COL_NEXT_TRADE_DATE = "next_trade_date"
COL_IS_SIGNAL_DATE = "is_signal_date"

# --- source price/volume fields -------------------------------------------
COL_OPEN = "open"
COL_HIGH = "high"
COL_LOW = "low"
COL_CLOSE = "close"
COL_VWAP = "vwap"
COL_PCT_CHG = "pct_chg"
COL_VOLUME = "volume"
COL_AMT = "amt"
COL_TURN = "turn"
COL_Y_RET_1D = "y_ret_1d"

# --- universe --------------------------------------------------------------
COL_AVG_AMT_20 = "avg_amt_20"
COL_LIQUIDITY_RANK = "liquidity_rank"
COL_ELIGIBLE = "eligible"
COL_EXCLUSION_REASON = "exclusion_reason"

# --- labels ----------------------------------------------------------------
COL_FORWARD_VWAP_RETURN = "forward_vwap_return"
COL_RELEVANCE_20 = "relevance_20"

# --- scores ----------------------------------------------------------------
COL_MODEL = "model"
COL_SCORE = "score"
COL_RANK = "rank"
COL_SCORE_PERCENTILE = "score_percentile"

# --- portfolio weights -----------------------------------------------------
COL_TARGET_WEIGHT = "target_weight"
COL_ACTUAL_WEIGHT = "actual_weight"
COL_CASH_WEIGHT = "cash_weight"
COL_IS_INCUMBENT = "is_incumbent"
COL_CAN_INCREASE = "can_increase"
COL_SHARES = "shares"
COL_IS_STALE = "is_stale"
COL_CASH_FLOOR = "cash_floor"
COL_STOCK_CAP = "stock_cap"
COL_BUDGET = "budget"
COL_GAMMA = "gamma"

# --- ledger / solver -------------------------------------------------------
COL_SOLVER_STATUS = "solver_status"
COL_SIDE = "side"
COL_FILL_STATUS = "fill_status"
COL_FILLED_NOTIONAL = "filled_notional"
COL_FILLED_WEIGHT = "filled_weight"
COL_UNFILLED_NOTIONAL = "unfilled_notional"
COL_COST = "cost"
COL_CASH = "cash"
COL_CASH_FLOW = "cash_flow"
COL_NAV = "nav"
COL_GROSS_EXPOSURE = "gross_exposure"
COL_TURNOVER = "turnover"
COL_OBJECTIVE_VALUE = "objective_value"
COL_CVAR_BUDGET = "cvar_budget"
COL_CVAR_BUDGET_VIOLATION = "cvar_budget_violation"
COL_CVAR_RESIDUAL = "cvar_residual"

#: Raw columns produced by the audited source parquet.
SOURCE_COLUMNS: tuple[str, ...] = (
    COL_TS_CODE,
    COL_TRADE_DATE,
    COL_OPEN,
    COL_HIGH,
    COL_LOW,
    COL_CLOSE,
    COL_VWAP,
    COL_PCT_CHG,
    COL_VOLUME,
    COL_AMT,
    COL_TURN,
    COL_Y_RET_1D,
)

#: Columns that may never enter a model feature matrix (label leakage guard).
LABEL_ONLY_COLUMNS: tuple[str, ...] = (COL_Y_RET_1D,)

#: Modelled feature columns of the normalized daily panel.
DAILY_PANEL_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    column for column in SOURCE_COLUMNS if column not in LABEL_ONLY_COLUMNS
)

#: Full normalized daily panel schema (features + label-only column).
DAILY_PANEL_COLUMNS: tuple[str, ...] = SOURCE_COLUMNS

#: Trading-calendar table.
CALENDAR_COLUMNS: tuple[str, ...] = (
    COL_TRADE_DATE,
    COL_WEEK_ID,
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
)

#: Weekly point-in-time model universe (design section 7.1).
WEEKLY_UNIVERSE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_AVG_AMT_20,
    COL_LIQUIDITY_RANK,
    COL_ELIGIBLE,
    COL_EXCLUSION_REASON,
)

#: Weekly execution-aligned labels (design section 6).
WEEKLY_LABEL_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
)

#: Model scores and ranking percentiles (design section 9.1).
SCORE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_MODEL,
    COL_SCORE,
    COL_RANK,
    COL_SCORE_PERCENTILE,
)

#: Target weights and their solve metadata (design sections 11-12).
TARGET_WEIGHT_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    COL_TARGET_WEIGHT,
    COL_CASH_WEIGHT,
    COL_IS_INCUMBENT,
    COL_CAN_INCREASE,
    COL_CASH_FLOOR,
    COL_STOCK_CAP,
    COL_BUDGET,
    COL_GAMMA,
    COL_SOLVER_STATUS,
)

#: Post-execution holding weights and daily valuation (design section 13).
ACTUAL_WEIGHT_COLUMNS: tuple[str, ...] = (
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_ACTUAL_WEIGHT,
    COL_SHARES,
    COL_CLOSE,
    COL_IS_STALE,
)

#: Trade-level execution ledger.
LEDGER_TRADE_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_EXEC_DATE,
    COL_TS_CODE,
    COL_SIDE,
    COL_TARGET_WEIGHT,
    COL_VWAP,
    COL_VOLUME,
    COL_AMT,
    COL_FILLED_NOTIONAL,
    COL_FILLED_WEIGHT,
    COL_UNFILLED_NOTIONAL,
    COL_COST,
    COL_FILL_STATUS,
)

#: Daily cash / NAV ledger.
LEDGER_POSITION_COLUMNS: tuple[str, ...] = (
    COL_TRADE_DATE,
    COL_CASH,
    COL_NAV,
    COL_GROSS_EXPOSURE,
    COL_COST,
)

#: Daily cash event ledger (dividends, costs, fills).
LEDGER_CASH_EVENT_COLUMNS: tuple[str, ...] = (
    COL_TRADE_DATE,
    "event",
    COL_TS_CODE,
    COL_CASH_FLOW,
    COL_COST,
    COL_CASH,
)

#: Optimizer solve log (design section 12.4).
SOLVE_LOG_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    COL_SOLVER_STATUS,
    "backend",
    COL_OBJECTIVE_VALUE,
    COL_CVAR_BUDGET,
    COL_CVAR_BUDGET_VIOLATION,
    COL_CVAR_RESIDUAL,
    COL_TURNOVER,
    "weight_sum_residual",
    "fallback_reason",
)


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of ``path`` (streamed, 1 MiB chunks)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DataContractError(ValueError):
    """Raised when the source or an artifact violates a data contract.

    Contract violations (duplicate primary keys, missing columns, unparsable
    dates, impossible units) stop the pipeline; they are never repaired by
    silently dropping rows.
    """



def _parquet_row_count(path: Path) -> int | None:
    if path.suffix.lower() != ".parquet":
        return None
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # pragma: no cover - unreadable parquet metadata
        return None


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Audit record written next to every generated artifact.

    ``content_hash`` is the SHA-256 of the artifact bytes (64 hex chars).
    ``created_utc`` is excluded from equality so two builds of identical bytes
    with identical metadata compare equal, which keeps fixture manifests
    deterministic.
    """

    #: Repository-relative POSIX path of the artifact.
    path: str
    as_of_date: date
    schema_version: str
    config_hash: str
    content_hash: str
    byte_size: int
    row_count: int | None = None
    source_hash: str | None = None
    date_range: tuple[date, date] | None = None
    created_utc: str = field(default="", compare=False)

    @classmethod
    def build(
        cls,
        path: Path,
        *,
        as_of_date: date,
        schema_version: str,
        config_hash: str,
    ) -> "ArtifactManifest":
        """Build a manifest for the artifact at ``path``.

        The path must exist and must resolve inside the repository; the byte
        hash and (for parquet) row count are read from the file itself.
        """
        resolved = resolve_output(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"artifact does not exist: {resolved}")
        return cls(
            path=relative_to_repo(resolved),
            as_of_date=as_of_date,
            schema_version=schema_version,
            config_hash=config_hash,
            content_hash=sha256_file(resolved),
            byte_size=resolved.stat().st_size,
            row_count=_parquet_row_count(resolved),
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (dates as ISO strings)."""
        payload: dict[str, Any] = {
            "path": self.path,
            "as_of_date": self.as_of_date.isoformat(),
            "schema_version": self.schema_version,
            "config_hash": self.config_hash,
            "content_hash": self.content_hash,
            "byte_size": self.byte_size,
            "row_count": self.row_count,
            "source_hash": self.source_hash,
            "date_range": (
                [self.date_range[0].isoformat(), self.date_range[1].isoformat()]
                if self.date_range
                else None
            ),
            "created_utc": self.created_utc,
        }
        return payload

    def to_json(self) -> str:
        """Return a stable canonical JSON string for manifest sidecar files."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)
