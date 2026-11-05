"""Miniature end-to-end panel build: schema, ordering, determinism, read-only."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import DAILY_PANEL_COLUMNS, SOURCE_COLUMNS, DataContractError, sha256_file
from cvar_portfolio.data.panel import build_daily_panel
from cvar_portfolio.paths import REPO_ROOT

CLOSES = {
    "000001.SZ": (10.0, 11.0, 12.0, 11.5, 12.5),
    "600000.SH": (8.0, 8.4, 8.1, 8.6, 8.8),
}
DATES = ("20240102", "20240103", "20240104", "20240105", "20240108")


def _fixture_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for ts_code, closes in CLOSES.items():
        for position, (trade_date, close) in enumerate(zip(DATES, closes, strict=True)):
            previous = closes[position - 1] if position else close
            leader = closes[position + 1] if position + 1 < len(closes) else None
            rows.append(
                {
                    "ts_code": ts_code,
                    "trade_date": trade_date,
                    "open": close * 1.01,
                    "high": close * 1.02,
                    "low": close * 0.98,
                    "close": close,
                    # one non-positive execution field must survive the build
                    "vwap": -1.0 if (ts_code, position) == ("600000.SH", 3) else close,
                    "pct_chg": (close / previous - 1.0) * 100.0,
                    "volume": 1_000.0,
                    "amt": 1.0e6,
                    "turn": 0.5,
                    "y_ret_1d": None if leader is None else leader / close - 1.0,
                }
            )
    return rows


def _write_source(path: Path) -> Path:
    # deliberately shuffled so the builder has to sort
    frame = (
        pl.DataFrame(_fixture_rows())
        .select(list(SOURCE_COLUMNS))
        .sample(fraction=1.0, shuffle=True, seed=7)
    )
    frame.write_parquet(path)
    return path


def _build(tmp_path: Path, source: Path, name: str) -> tuple[object, Path, ExperimentConfig]:
    config = load_config(REPO_ROOT / "configs" / "main.yaml")
    output = tmp_path / name
    return build_daily_panel(source, output, config), output, config


def test_panel_is_sorted_with_canonical_schema(tmp_path: Path) -> None:
    source = _write_source(tmp_path / "source.parquet")

    manifest, output, _ = _build(tmp_path, source, "panel.parquet")

    panel = pl.read_parquet(output)
    assert panel.columns == list(DAILY_PANEL_COLUMNS)
    assert panel.schema["ts_code"] == pl.String
    assert panel.schema["trade_date"] == pl.Date
    for column in DAILY_PANEL_COLUMNS[2:]:
        assert panel.schema[column] == pl.Float64

    ordered = panel.with_columns(pl.int_range(pl.len()).alias("_row_order"))
    assert ordered.equals(ordered.sort(["ts_code", "trade_date"]))

    # nothing was dropped, including the non-positive vwap row
    assert panel.height == 10
    assert panel.filter(pl.col("vwap") <= 0).height == 1
    assert panel["y_ret_1d"].null_count() == 2

    assert manifest.row_count == 10
    assert manifest.date_range == (dt.date(2024, 1, 2), dt.date(2024, 1, 8))
    assert manifest.schema_version
    assert manifest.source_hash == sha256_file(source)


def test_manifest_hashes_are_deterministic_and_source_untouched(tmp_path: Path) -> None:
    source = _write_source(tmp_path / "source.parquet")
    before = sha256_file(source)

    first, _, config = _build(tmp_path, source, "panel_a.parquet")
    second, _, _ = _build(tmp_path, source, "panel_b.parquet")

    assert first.content_hash == second.content_hash
    assert first.byte_size == second.byte_size
    assert first.row_count == second.row_count
    assert first.config_hash == config.fingerprint()
    assert first.to_dict()["date_range"] == second.to_dict()["date_range"]
    assert sha256_file(source) == before


def test_missing_required_column_stops_the_build(tmp_path: Path) -> None:
    frame = pl.DataFrame(_fixture_rows()).drop("turn")
    source = tmp_path / "broken.parquet"
    frame.write_parquet(source)

    with pytest.raises(DataContractError, match="turn"):
        _build(tmp_path, source, "panel.parquet")


def test_duplicate_primary_keys_stop_the_build(tmp_path: Path) -> None:
    rows = _fixture_rows()
    rows.append(dict(rows[0]))
    source = tmp_path / "duplicated.parquet"
    pl.DataFrame(rows).select(list(SOURCE_COLUMNS)).write_parquet(source)

    with pytest.raises(DataContractError, match="duplicate"):
        _build(tmp_path, source, "panel.parquet")
