"""Audit contract tests: duplicates must stop, pathologies must be reported.

The fixtures are tiny parquet files written under ``tmp_path``; the real source
parquet is never touched by unit tests.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from cvar_portfolio.contracts import DataContractError, SOURCE_COLUMNS
from cvar_portfolio.data.audit import audit_source

DATES = ("20240102", "20240103", "20240104", "20240105", "20240108")
CLOSES = {
    "000001.SZ": (10.0, 10.5, 10.2, 10.8, 11.0),
    "000002.SZ": (20.0, 19.5, 19.8, 20.1, 20.4),
}
#: Index (ts_code, position) of the intentionally pathological row.
ANOMALY = ("000002.SZ", 2)


def _rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for ts_code, closes in CLOSES.items():
        for position, (trade_date, close) in enumerate(zip(DATES, closes, strict=True)):
            previous = closes[position - 1] if position else close
            leader = closes[position + 1] if position + 1 < len(closes) else None
            high = close * 1.02
            low = close * 0.98
            vwap = close * 1.005
            volume = 1_000.0
            amt = 1.0e6
            if (ts_code, position) == ANOMALY:
                # non-positive execution fields plus an OHLC / vwap violation
                high = close * 0.90
                vwap = -1.0
                volume = 0.0
                amt = -5.0
            rows.append(
                {
                    "ts_code": ts_code,
                    "trade_date": trade_date,
                    "open": close * 1.01,
                    "high": high,
                    "low": low,
                    "close": close,
                    "vwap": vwap,
                    "pct_chg": (close / previous - 1.0) * 100.0,
                    "volume": volume,
                    "amt": amt,
                    "turn": 0.5,
                    "y_ret_1d": None if leader is None else leader / close - 1.0,
                }
            )
    return rows


def _write_fixture(path: Path, rows: list[dict[str, object]]) -> Path:
    pl.DataFrame(rows).select(list(SOURCE_COLUMNS)).write_parquet(path)
    return path


def test_duplicate_primary_keys_raise(tmp_path: Path) -> None:
    rows = _rows()
    rows.append(dict(rows[0]))
    source = _write_fixture(tmp_path / "duplicated.parquet", rows)

    with pytest.raises(DataContractError, match="duplicate"):
        audit_source(source)


def test_nonpositive_execution_counts_are_reported_not_dropped(tmp_path: Path) -> None:
    source = _write_fixture(tmp_path / "clean.parquet", _rows())

    report = audit_source(source)

    assert report.row_count == 10
    assert report.duplicate_key_count == 0
    assert report.nonpositive_counts["vwap"] == 1
    assert report.nonpositive_counts["volume"] == 1
    assert report.nonpositive_counts["amt"] == 1
    assert report.nonpositive_counts["close"] == 0
    assert report.null_counts["y_ret_1d"] == 2


def test_lead_close_return_matches_label(tmp_path: Path) -> None:
    source = _write_fixture(tmp_path / "clean.parquet", _rows())

    check = audit_source(source).lead_return

    assert check.compared_rows == 8  # 2 stocks x 4 non-terminal rows
    assert check.match_rows == 8
    assert check.match_rate == 1.0
    assert check.worst_deviation == pytest.approx(0.0, abs=1e-12)


def test_unresolved_semantics_are_reported(tmp_path: Path) -> None:
    source = _write_fixture(tmp_path / "clean.parquet", _rows())

    report = audit_source(source)

    assert set(report.unresolved_keys) == {
        "adjusted_price_method",
        "volume_unit",
        "amount_unit",
        "corporate_actions",
        "trading_status",
        "exchange_calendar_cross_check",
    }
    assert all(item.severity == "warning" for item in report.unresolved)


def test_ohlc_and_vwap_violations_are_warnings(tmp_path: Path) -> None:
    source = _write_fixture(tmp_path / "clean.parquet", _rows())

    report = audit_source(source)

    assert report.ohlc.high_below_open_or_close == 1
    assert report.ohlc.low_above_open_or_close == 0
    assert report.ohlc.vwap_inside_low_high_share == pytest.approx(0.9)
    assert report.warnings  # violations must surface as warnings, not silence


def test_pct_change_deviation_count_is_measured(tmp_path: Path) -> None:
    rows = _rows()
    # rows[1] is the second date of the first stock, so a previous close exists
    # and the deviation is actually measurable.
    rows[1]["pct_chg"] = 12.0  # 700 bps away from the close-to-close return
    source = _write_fixture(tmp_path / "skewed.parquet", rows)

    check = audit_source(source).pct_change

    assert check.raw_deviation_over_50bps >= 1
    assert check.clean_deviation_over_50bps >= 1
    assert check.worst_deviation > 0.005
