"""Shared artifact contracts: canonical column names, manifests and output paths."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cvar_portfolio import contracts
from cvar_portfolio.contracts import ArtifactManifest
from cvar_portfolio.paths import PathEscapeError, repo_root, resolve_output

COLUMN_CONTRACT_NAMES = (
    "SOURCE_COLUMNS",
    "DAILY_PANEL_COLUMNS",
    "DAILY_PANEL_FEATURE_COLUMNS",
    "WEEKLY_UNIVERSE_COLUMNS",
    "WEEKLY_LABEL_COLUMNS",
    "SCORE_COLUMNS",
    "TARGET_WEIGHT_COLUMNS",
    "ACTUAL_WEIGHT_COLUMNS",
    "LEDGER_TRADE_COLUMNS",
    "LEDGER_POSITION_COLUMNS",
    "LEDGER_CASH_EVENT_COLUMNS",
    "SOLVE_LOG_COLUMNS",
)


def _workdir() -> Path:
    directory = repo_root() / "artifacts" / f".pytest-manifest-{uuid.uuid4().hex}"
    directory.mkdir(parents=True)
    return directory


def test_output_path_cannot_escape_workspace() -> None:
    with pytest.raises(PathEscapeError):
        resolve_output(Path("..") / "escaped.txt")
    with pytest.raises(PathEscapeError):
        resolve_output(Path("artifacts") / ".." / ".." / "escaped.txt")
    with pytest.raises(PathEscapeError):
        resolve_output(Path("C:/Windows/not-ours.json"))
    with pytest.raises(PathEscapeError):
        resolve_output(repo_root().parent / "escaped.txt")


def test_output_path_stays_inside_workspace() -> None:
    resolved = resolve_output(Path("artifacts") / "stage1" / "panel.parquet")
    assert resolved.is_relative_to(repo_root())
    assert resolved == repo_root() / "artifacts" / "stage1" / "panel.parquet"
    # Normalisation inside the workspace is allowed; only escapes are rejected.
    assert resolve_output(Path("artifacts") / "a" / ".." / "b.json") == (
        repo_root() / "artifacts" / "b.json"
    )


def test_manifest_records_hashes_and_is_deterministic() -> None:
    workdir = _workdir()
    try:
        artifact = workdir / "sample.json"
        artifact.write_text('{"rows": 3}', encoding="utf-8")
        kwargs = {
            "as_of_date": date(2026, 9, 30),
            "schema_version": "1.0.0",
            "config_hash": "0123456789abcdef",
        }
        first = ArtifactManifest.build(artifact, **kwargs)
        second = ArtifactManifest.build(artifact, **kwargs)
        assert first == second
        assert first.content_hash == second.content_hash
        assert len(first.content_hash) == 64
        assert first.config_hash == "0123456789abcdef"
        assert first.schema_version == "1.0.0"
        assert first.as_of_date == date(2026, 9, 30)
        assert first.row_count is None
        assert first.byte_size == len('{"rows": 3}')
        assert first.path == artifact.relative_to(repo_root()).as_posix()
        assert first.date_range is None

        payload = first.to_dict()
        assert json.dumps(payload, ensure_ascii=False)
        assert payload["as_of_date"] == "2026-09-30"

        artifact.write_text('{"rows": 400}', encoding="utf-8")
        third = ArtifactManifest.build(artifact, **kwargs)
        assert third.content_hash != first.content_hash
        assert third.byte_size != first.byte_size
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def test_manifest_counts_parquet_rows_and_rejects_escapes() -> None:
    workdir = _workdir()
    try:
        parquet_path = workdir / "toy.parquet"
        pq.write_table(pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]}), parquet_path)
        manifest = ArtifactManifest.build(
            parquet_path,
            as_of_date=date(2025, 1, 31),
            schema_version="1.0.0",
            config_hash="deadbeefdeadbeef",
        )
        assert manifest.row_count == 3
        assert manifest.source_hash is None

        with pytest.raises(PathEscapeError):
            ArtifactManifest.build(
                Path("..") / "outside.parquet",
                as_of_date=date(2025, 1, 31),
                schema_version="1.0.0",
                config_hash="deadbeefdeadbeef",
            )
        with pytest.raises(FileNotFoundError):
            ArtifactManifest.build(
                workdir / "missing.parquet",
                as_of_date=date(2025, 1, 31),
                schema_version="1.0.0",
                config_hash="deadbeefdeadbeef",
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def test_canonical_column_contracts_are_unique_tuples() -> None:
    for name in COLUMN_CONTRACT_NAMES:
        columns = getattr(contracts, name)
        assert isinstance(columns, tuple), f"{name} must be a tuple"
        assert columns, f"{name} must not be empty"
        assert all(isinstance(column, str) and column for column in columns)
        assert len(set(columns)) == len(columns), f"{name} contains duplicates"


def test_key_columns_lead_each_contract() -> None:
    assert contracts.DAILY_PANEL_COLUMNS[:2] == (
        contracts.COL_TS_CODE,
        contracts.COL_TRADE_DATE,
    )
    assert contracts.WEEKLY_UNIVERSE_COLUMNS[:2] == (
        contracts.COL_SIGNAL_DATE,
        contracts.COL_TS_CODE,
    )
    assert contracts.WEEKLY_LABEL_COLUMNS[:2] == (
        contracts.COL_SIGNAL_DATE,
        contracts.COL_TS_CODE,
    )
    assert contracts.SCORE_COLUMNS[:2] == (
        contracts.COL_SIGNAL_DATE,
        contracts.COL_TS_CODE,
    )
    assert contracts.TARGET_WEIGHT_COLUMNS[:2] == (
        contracts.COL_SIGNAL_DATE,
        contracts.COL_TS_CODE,
    )
    assert contracts.ACTUAL_WEIGHT_COLUMNS[:2] == (
        contracts.COL_TRADE_DATE,
        contracts.COL_TS_CODE,
    )
    assert contracts.LEDGER_TRADE_COLUMNS[:2] == (
        contracts.COL_SIGNAL_DATE,
        contracts.COL_EXEC_DATE,
    )


def test_label_columns_are_excluded_from_feature_columns() -> None:
    assert contracts.LABEL_ONLY_COLUMNS == (contracts.COL_Y_RET_1D,)
    assert set(contracts.DAILY_PANEL_FEATURE_COLUMNS).isdisjoint(contracts.LABEL_ONLY_COLUMNS)
    assert set(contracts.DAILY_PANEL_COLUMNS) == set(
        contracts.DAILY_PANEL_FEATURE_COLUMNS
    ) | set(contracts.LABEL_ONLY_COLUMNS)
    assert contracts.COL_SIGNAL_DATE not in contracts.DAILY_PANEL_COLUMNS


def test_weekly_and_ledger_contracts_cover_design_fields() -> None:
    assert {
        contracts.COL_AVG_AMT_20,
        contracts.COL_LIQUIDITY_RANK,
        contracts.COL_ELIGIBLE,
        contracts.COL_EXCLUSION_REASON,
    } <= set(contracts.WEEKLY_UNIVERSE_COLUMNS)
    assert {
        contracts.COL_ENTRY_DATE,
        contracts.COL_EXIT_DATE,
        contracts.COL_FORWARD_VWAP_RETURN,
        contracts.COL_RELEVANCE_20,
    } <= set(contracts.WEEKLY_LABEL_COLUMNS)
    assert {
        contracts.COL_TARGET_WEIGHT,
        contracts.COL_CASH_WEIGHT,
        contracts.COL_SOLVER_STATUS,
        contracts.COL_BUDGET,
    } <= set(contracts.TARGET_WEIGHT_COLUMNS)
    assert {
        contracts.COL_ACTUAL_WEIGHT,
        contracts.COL_SHARES,
        contracts.COL_IS_STALE,
    } <= set(contracts.ACTUAL_WEIGHT_COLUMNS)
    assert {
        contracts.COL_SIDE,
        contracts.COL_FILLED_NOTIONAL,
        contracts.COL_UNFILLED_NOTIONAL,
        contracts.COL_COST,
    } <= set(contracts.LEDGER_TRADE_COLUMNS)
    assert {contracts.COL_CASH, contracts.COL_NAV} <= set(contracts.LEDGER_POSITION_COLUMNS)
    assert contracts.COL_CVAR_BUDGET_VIOLATION in contracts.SOLVE_LOG_COLUMNS
