"""Trading-calendar tests: ISO weeks, one signal per week, null tail date."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from cvar_portfolio.contracts import (
    COL_IS_SIGNAL_DATE,
    COL_NEXT_TRADE_DATE,
    COL_TRADE_DATE,
    COL_WEEK_ID,
    DataContractError,
)
from cvar_portfolio.data.calendar import build_trading_calendar

#: 2024-02-05..2024-02-08 is a holiday-shortened week (CNY closed Fri 02-09),
#: followed by 2024-02-19..2024-02-23 (full week).
DATES = (
    "20240205",
    "20240206",
    "20240207",
    "20240208",
    "20240219",
    "20240220",
    "20240221",
    "20240222",
    "20240223",
)


def _calendar(dates: tuple[str, ...] = DATES) -> pl.DataFrame:
    return build_trading_calendar(pl.Series(list(dates)))


def test_holiday_shortened_week_has_single_signal_on_last_observed_day() -> None:
    frame = _calendar()

    shortened = frame.filter(pl.col(COL_WEEK_ID) == "2024-W06")
    assert shortened[COL_IS_SIGNAL_DATE].to_list() == [False, False, False, True]
    assert shortened.filter(pl.col(COL_IS_SIGNAL_DATE))[COL_TRADE_DATE].to_list() == [
        dt.date(2024, 2, 8)
    ]
    assert shortened[COL_NEXT_TRADE_DATE].to_list() == [
        dt.date(2024, 2, 6),
        dt.date(2024, 2, 7),
        dt.date(2024, 2, 8),
        dt.date(2024, 2, 19),
    ]


def test_final_date_has_null_next_trade_date() -> None:
    frame = _calendar()

    tail = frame.tail(1)
    assert tail[COL_TRADE_DATE].to_list() == [dt.date(2024, 2, 23)]
    assert tail[COL_NEXT_TRADE_DATE].to_list() == [None]
    assert tail[COL_IS_SIGNAL_DATE].to_list() == [True]


def test_one_signal_per_week_sorted_and_unique() -> None:
    frame = _calendar()

    assert frame.columns == [
        COL_TRADE_DATE,
        COL_WEEK_ID,
        COL_IS_SIGNAL_DATE,
        COL_NEXT_TRADE_DATE,
    ]
    assert frame[COL_TRADE_DATE].is_sorted()
    assert frame[COL_TRADE_DATE].n_unique() == frame.height
    signals = frame.filter(pl.col(COL_IS_SIGNAL_DATE))
    assert signals.height == frame[COL_WEEK_ID].n_unique()
    assert signals[COL_WEEK_ID].n_unique() == signals.height


def test_duplicate_input_dates_collapse_and_iso_year_boundary_is_kept() -> None:
    frame = build_trading_calendar(
        pl.Series(["20201231", "20210101", "20201231", "20201231"])
    )

    assert frame.height == 2
    # 2021-01-01 belongs to ISO week 2020-W53, so Friday is the week's signal.
    assert frame[COL_WEEK_ID].to_list() == ["2020-W53", "2020-W53"]
    assert frame[COL_IS_SIGNAL_DATE].to_list() == [False, True]
    assert frame[COL_NEXT_TRADE_DATE].to_list() == [dt.date(2021, 1, 1), None]


def test_unparsable_dates_raise() -> None:
    with pytest.raises(DataContractError):
        build_trading_calendar(pl.Series(["20240102", "not-a-date"]))


def test_empty_input_raises() -> None:
    with pytest.raises(DataContractError):
        build_trading_calendar(pl.Series([], dtype=pl.String))
