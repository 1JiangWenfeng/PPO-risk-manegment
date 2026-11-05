"""Stage 1 artifacts: universe + labels, deterministic manifests, append safety."""

from __future__ import annotations

import datetime as dt
import json

import polars as pl
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_SIGNAL_DATE,
    COL_TRADE_DATE,
    COL_TS_CODE,
    DAILY_PANEL_COLUMNS,
    SOURCE_COLUMNS,
    WEEKLY_LABEL_COLUMNS,
    WEEKLY_UNIVERSE_COLUMNS,
)
from cvar_portfolio.data.calendar import build_trading_calendar
from cvar_portfolio.data.labels import build_stage1_artifacts
from cvar_portfolio.paths import REPO_ROOT, resolve_output

N_DATES = 340
START = dt.date(2018, 1, 1)
CODES = ("000001.SZ", "000002.SZ", "600000.SH", "600004.SH")


def _dates(count: int = N_DATES) -> list[dt.date]:
    return [START + dt.timedelta(days=offset) for offset in range(count)]


def _rows(dates: list[dt.date]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for position, code in enumerate(CODES):
        for index, trade_date in enumerate(dates):
            close = 10.0 + position + 0.01 * index
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": trade_date,
                    "open": close * 1.001,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "vwap": close,
                    "pct_chg": 0.0,
                    "volume": 1_000.0,
                    "amt": 1.0e6 + position,
                    "turn": 0.5,
                    "y_ret_1d": 0.0,
                }
            )
    return rows


def _write_panel(path, dates: list[dt.date]):
    frame = pl.DataFrame(_rows(dates)).select(list(SOURCE_COLUMNS))
    frame.write_parquet(path)
    return path


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs" / "main.yaml")


def _stage1(tmp_path, config: ExperimentConfig, name: str, dates: list[dt.date]):
    panel_path = _write_panel(tmp_path / f"{name}_panel.parquet", dates)
    calendar = build_trading_calendar(pl.Series(list(dates)))
    out_dir = tmp_path / name
    artifacts = build_stage1_artifacts(panel_path, calendar, out_dir, config)
    return artifacts, out_dir, panel_path


def test_artifacts_are_written_with_full_manifests(tmp_path, config: ExperimentConfig) -> None:
    dates = _dates()
    artifacts, out_dir, _ = _stage1(tmp_path, config, "stage1", dates)

    universe_path = resolve_output(out_dir / "universe" / "weekly_universe.parquet")
    labels_path = resolve_output(out_dir / "labels" / "weekly_labels.parquet")
    assert universe_path.is_file()
    assert labels_path.is_file()

    universe = pl.read_parquet(universe_path)
    labels = pl.read_parquet(labels_path)
    assert universe.columns == list(WEEKLY_UNIVERSE_COLUMNS)
    assert labels.columns == list(WEEKLY_LABEL_COLUMNS)
    assert universe.height > 0
    assert labels.height > 0
    assert universe[COL_SIGNAL_DATE].max() <= dates[-1]
    assert labels[COL_ENTRY_DATE].min() > labels[COL_SIGNAL_DATE].min()

    for name, frame in (("universe", universe), ("labels", labels)):
        manifest = artifacts.manifests[name]
        assert manifest.row_count == frame.height
        assert manifest.config_hash == config.fingerprint()
        assert manifest.schema_version == config.project.schema_version
        assert len(manifest.content_hash) == 64
        assert manifest.date_range is not None
        sidecar = json.loads(
            (out_dir / name / f"weekly_{name}.parquet.manifest.json").read_text(encoding="utf-8")
        )
        assert sidecar["content_hash"] == manifest.content_hash
        assert sidecar["row_count"] == frame.height


def test_rebuild_produces_identical_content_hashes(tmp_path, config: ExperimentConfig) -> None:
    dates = _dates()
    first, _, _ = _stage1(tmp_path, config, "first", dates)
    second, _, _ = _stage1(tmp_path, config, "second", dates)

    assert first.manifests["universe"].content_hash == second.manifests["universe"].content_hash
    assert first.manifests["labels"].content_hash == second.manifests["labels"].content_hash
    assert first.manifests["universe"].row_count == second.manifests["universe"].row_count
    assert first.manifests["labels"].row_count == second.manifests["labels"].row_count


def test_appending_future_rows_leaves_earlier_artifacts_unchanged(
    tmp_path, config: ExperimentConfig
) -> None:
    dates = _dates()
    cutoff = dates[300]

    early, _, _ = _stage1(tmp_path, config, "early", [d for d in dates if d <= cutoff])
    full, _, _ = _stage1(tmp_path, config, "full", dates)

    early_universe = pl.read_parquet(resolve_output(tmp_path / "early" / "universe" / "weekly_universe.parquet"))
    full_universe = pl.read_parquet(resolve_output(tmp_path / "full" / "universe" / "weekly_universe.parquet"))
    assert early_universe.equals(
        full_universe.filter(pl.col(COL_SIGNAL_DATE) <= cutoff)
    )

    early_labels = pl.read_parquet(resolve_output(tmp_path / "early" / "labels" / "weekly_labels.parquet"))
    full_labels = pl.read_parquet(resolve_output(tmp_path / "full" / "labels" / "weekly_labels.parquet"))
    known = early_labels[COL_EXIT_DATE].max()
    assert known is not None
    assert early_labels.equals(full_labels.filter(pl.col(COL_EXIT_DATE) <= known))

    # and the panel itself was never touched
    assert early.manifests["universe"].row_count == early_universe.height
    assert full.manifests["labels"].row_count == full_labels.height


def test_panel_fixture_matches_the_canonical_schema(tmp_path) -> None:
    path = _write_panel(tmp_path / "panel.parquet", _dates(10))
    frame = pl.read_parquet(path)

    assert frame.columns == list(DAILY_PANEL_COLUMNS)
    assert frame.schema[COL_TRADE_DATE] == pl.Date
    assert frame.schema[COL_TS_CODE] == pl.String
