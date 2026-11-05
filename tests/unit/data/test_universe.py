"""Point-in-time weekly universe: inclusive boundaries, ordering, invariance.

Each fixture is a tiny in-memory panel; the real parquet is never touched.
``date_index`` lists below are 0-based positions in ``_dates()`` so the
as-of date ``dates[255]`` always has 255 strictly prior calendar days.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import polars as pl
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_AVG_AMT_20,
    COL_ELIGIBLE,
    COL_EXCLUSION_REASON,
    COL_LIQUIDITY_RANK,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    WEEKLY_UNIVERSE_COLUMNS,
)
from cvar_portfolio.data.calendar import build_trading_calendar
from cvar_portfolio.data.universe import (
    EXCLUSION_FEATURES_INCOMPLETE,
    EXCLUSION_INSUFFICIENT_HISTORY,
    EXCLUSION_LIQUIDITY_CUTOFF,
    EXCLUSION_RECENT20_INCOMPLETE,
    EXCLUSION_RECENT5_INCOMPLETE,
    build_universe,
    summarize_universe,
)
from cvar_portfolio.paths import REPO_ROOT

N_DATES = 256
START = dt.date(2018, 1, 1)


def _dates(count: int = N_DATES) -> list[dt.date]:
    return [START + dt.timedelta(days=offset) for offset in range(count)]


def _spec(indices: range, *, amt: float = 100.0, invalid: tuple[int, ...] = ()) -> dict:
    """Map date index -> amt; ``None`` marks a row that is not valid trading."""
    return {index: (None if index in invalid else amt) for index in indices}


def _panel(
    dates: list[dt.date],
    stocks: dict[str, dict[int, float | None]],
    *,
    features_complete: str | None = None,
) -> pl.LazyFrame:
    rows: list[dict[str, object]] = []
    for ts_code, spec in stocks.items():
        for index in sorted(spec):
            amount = spec[index]
            valid = amount is not None
            row: dict[str, object] = {
                "ts_code": ts_code,
                "trade_date": dates[index],
                "volume": 1.0 if valid else 0.0,
                "amt": float(amount) if valid else 0.0,
            }
            if features_complete is not None:
                row["features_complete"] = ts_code != features_complete
            rows.append(row)
    return pl.DataFrame(rows).lazy()


def _calendar(dates: list[dt.date]) -> pl.DataFrame:
    return build_trading_calendar(pl.Series(list(dates)))


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs" / "main.yaml")


def _by_code(universe: pl.DataFrame) -> dict[str, dict[str, object]]:
    return {row[COL_TS_CODE]: row for row in universe.iter_rows(named=True)}


def test_history_boundary_is_inclusive(config: ExperimentConfig) -> None:
    dates = _dates()
    stocks = {
        "000001.SZ": _spec(range(0, 256)),  # 255 prior valid observations
        "000002.SZ": _spec(range(3, 256)),  # exactly 252 prior valid observations
        "000003.SZ": _spec(range(4, 256)),  # 251 prior valid observations -> fails
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )

    rows = _by_code(universe)
    assert universe.height == 3
    assert rows["000001.SZ"][COL_ELIGIBLE] is True
    assert rows["000002.SZ"][COL_ELIGIBLE] is True
    assert rows["000002.SZ"][COL_EXCLUSION_REASON] is None
    assert rows["000003.SZ"][COL_ELIGIBLE] is False
    assert rows["000003.SZ"][COL_EXCLUSION_REASON] == EXCLUSION_INSUFFICIENT_HISTORY
    assert rows["000003.SZ"][COL_LIQUIDITY_RANK] is None
    assert rows["000003.SZ"][COL_AVG_AMT_20] == pytest.approx(100.0)


def test_recent20_boundary_is_inclusive(config: ExperimentConfig) -> None:
    dates = _dates()
    stocks = {
        # 18 of the trailing 20 trading dates are valid: passes
        "000001.SZ": _spec(range(256), invalid=(239, 240)),
        # only 17 of the trailing 20: fails, while 252 prior observations hold
        "000002.SZ": _spec(range(256), invalid=(239, 240, 241)),
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )

    rows = _by_code(universe)
    assert rows["000001.SZ"][COL_ELIGIBLE] is True
    assert rows["000001.SZ"][COL_EXCLUSION_REASON] is None
    assert rows["000002.SZ"][COL_ELIGIBLE] is False
    assert rows["000002.SZ"][COL_EXCLUSION_REASON] == EXCLUSION_RECENT20_INCOMPLETE


def test_recent5_boundary_is_inclusive(config: ExperimentConfig) -> None:
    dates = _dates()
    stocks = {
        # 4 of the last 5 trading dates are valid: passes
        "000001.SZ": _spec(range(256), invalid=(252,)),
        # 3 of the last 5: fails, and 18/20 still holds so the reason is recent5
        "000002.SZ": _spec(range(256), invalid=(252, 253)),
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )

    rows = _by_code(universe)
    assert rows["000001.SZ"][COL_ELIGIBLE] is True
    assert rows["000002.SZ"][COL_ELIGIBLE] is False
    assert rows["000002.SZ"][COL_EXCLUSION_REASON] == EXCLUSION_RECENT5_INCOMPLETE


def test_top_n_orders_by_amount_then_ts_code(config: ExperimentConfig) -> None:
    dates = _dates()
    small = replace(config, universe=replace(config.universe, size=2))
    stocks = {
        "000001.SZ": _spec(range(256), amt=200.0),
        "000002.SZ": _spec(range(256), amt=300.0),
        "000003.SZ": _spec(range(256), amt=200.0),
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=small
    )

    rows = _by_code(universe)
    assert rows["000002.SZ"][COL_LIQUIDITY_RANK] == 1
    assert rows["000001.SZ"][COL_LIQUIDITY_RANK] == 2  # tie broken by ts_code
    assert rows["000003.SZ"][COL_LIQUIDITY_RANK] == 3
    assert rows["000002.SZ"][COL_ELIGIBLE] is True
    assert rows["000001.SZ"][COL_ELIGIBLE] is True
    assert rows["000003.SZ"][COL_ELIGIBLE] is False
    assert rows["000003.SZ"][COL_EXCLUSION_REASON] == EXCLUSION_LIQUIDITY_CUTOFF
    assert rows["000002.SZ"][COL_AVG_AMT_20] == pytest.approx(300.0)


def test_output_schema_is_the_canonical_universe_contract(
    config: ExperimentConfig,
) -> None:
    dates = _dates()
    stocks = {"000001.SZ": _spec(range(256)), "000002.SZ": _spec(range(4, 256))}

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )

    assert universe.columns == list(WEEKLY_UNIVERSE_COLUMNS)
    assert universe.schema[COL_SIGNAL_DATE] == pl.Date
    assert universe.schema[COL_TS_CODE] == pl.String
    assert universe.schema[COL_AVG_AMT_20] == pl.Float64
    assert universe.schema[COL_LIQUIDITY_RANK] == pl.Int64
    assert universe.schema[COL_ELIGIBLE] == pl.Boolean
    assert universe.schema[COL_EXCLUSION_REASON] == pl.String
    assert universe[COL_SIGNAL_DATE].unique().to_list() == [dates[255]]


def test_future_rows_do_not_change_an_earlier_universe(
    config: ExperimentConfig,
) -> None:
    dates = _dates()
    stocks = {
        "000001.SZ": _spec(range(256), amt=300.0),
        "000002.SZ": _spec(range(256), amt=200.0),
    }
    as_of = dates[255]

    first = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=as_of, config=config
    )

    future = [dates[-1] + dt.timedelta(days=offset) for offset in range(1, 6)]
    extended_dates = dates + future
    extended_stocks = {
        "000001.SZ": {**stocks["000001.SZ"], 256: 1.0, 257: 1.0},
        "000002.SZ": {**stocks["000002.SZ"], 256: 1.0, 257: 1.0},
        # a brand-new listing after the as-of date must not appear at all
        "999999.SZ": {256: 1.0, 257: 1.0},
    }
    second = build_universe(
        _panel(extended_dates, extended_stocks),
        _calendar(extended_dates),
        as_of_date=as_of,
        config=config,
    )

    assert first.equals(second)


def test_features_complete_excludes_only_that_name(config: ExperimentConfig) -> None:
    dates = _dates()
    stocks = {
        "000001.SZ": _spec(range(256)),
        "000002.SZ": _spec(range(256)),
    }

    universe = build_universe(
        _panel(dates, stocks, features_complete="000002.SZ"),
        _calendar(dates),
        as_of_date=dates[255],
        config=config,
    )

    rows = _by_code(universe)
    assert rows["000001.SZ"][COL_ELIGIBLE] is True
    assert rows["000002.SZ"][COL_ELIGIBLE] is False
    assert rows["000002.SZ"][COL_EXCLUSION_REASON] == EXCLUSION_FEATURES_INCOMPLETE


def test_last_observation_before_as_of_is_not_trading_on_signal(
    config: ExperimentConfig,
) -> None:
    dates = _dates()
    stocks = {
        # stops trading one day before the as-of date (4 of the last 5 covered)
        "000001.SZ": _spec(range(255)),
        "000002.SZ": _spec(range(256)),
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )

    rows = _by_code(universe)
    assert rows["000001.SZ"][COL_EXCLUSION_REASON] == "not_trading_on_signal"
    assert rows["000002.SZ"][COL_ELIGIBLE] is True


def test_diagnostics_count_eligible_names_per_date(config: ExperimentConfig) -> None:
    dates = _dates()
    stocks = {
        "000001.SZ": _spec(range(256)),
        "000002.SZ": _spec(range(4, 256)),
    }

    universe = build_universe(
        _panel(dates, stocks), _calendar(dates), as_of_date=dates[255], config=config
    )
    diagnostics = summarize_universe(universe, config)

    assert diagnostics.height == 1
    row = diagnostics.row(0, named=True)
    assert row["n_evaluated"] == 2
    assert row["n_eligible"] == 1
    assert row[f"n_{EXCLUSION_INSUFFICIENT_HISTORY}"] == 1
    assert row["below_top_n"] is True
