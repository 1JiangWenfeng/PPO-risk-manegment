"""Execution-aligned weekly labels: scheduled dates, per-stock drops, 20 bins."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_ENTRY_DATE,
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    WEEKLY_LABEL_COLUMNS,
)
from cvar_portfolio.data.calendar import build_trading_calendar
from cvar_portfolio.data.labels import (
    LABEL_DROP_GROUP,
    LABEL_DROP_ENTRY_VWAP,
    LABEL_DROP_NO_EXECUTION_DATE,
    build_label_table,
    build_weekly_labels,
)
from cvar_portfolio.paths import REPO_ROOT

#: 2024-W06 is holiday-shortened: Friday 2024-02-09 (CNY) is closed, so the
#: last observed date of the week is Thursday 2024-02-08.
DATES: list[dt.date] = [
    dt.date(2024, 2, 5),
    dt.date(2024, 2, 6),
    dt.date(2024, 2, 7),
    dt.date(2024, 2, 8),  # signal W06 -> entry 2024-02-19, exit 2024-02-26
    dt.date(2024, 2, 19),
    dt.date(2024, 2, 20),
    dt.date(2024, 2, 21),
    dt.date(2024, 2, 22),
    dt.date(2024, 2, 23),  # signal W08 -> entry 2024-02-26, exit 2024-03-04
    dt.date(2024, 2, 26),
    dt.date(2024, 2, 27),
    dt.date(2024, 2, 28),
    dt.date(2024, 2, 29),
    dt.date(2024, 3, 1),  # signal W09 -> entry 2024-03-04, exit 2024-03-11
    dt.date(2024, 3, 4),
    dt.date(2024, 3, 5),
    dt.date(2024, 3, 6),
    dt.date(2024, 3, 7),
    dt.date(2024, 3, 8),  # signal W10 -> entry 2024-03-11, exit 2024-03-18
    dt.date(2024, 3, 11),
    dt.date(2024, 3, 12),
    dt.date(2024, 3, 13),
    dt.date(2024, 3, 14),
    dt.date(2024, 3, 15),  # signal W11 -> entry 2024-03-18, exit: none
    dt.date(2024, 3, 18),  # signal W12 -> entry: none
]

SIGNAL_0208 = dt.date(2024, 2, 8)
SIGNAL_0223 = dt.date(2024, 2, 23)
SIGNAL_0301 = dt.date(2024, 3, 1)
SIGNAL_0315 = dt.date(2024, 3, 15)
SIGNAL_0318 = dt.date(2024, 3, 18)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs" / "main.yaml")


def _calendar() -> pl.DataFrame:
    return build_trading_calendar(pl.Series(list(DATES)))


def _universe(signal_dates: list[dt.date], codes: list[str]) -> pl.DataFrame:
    rows = [
        {
            "signal_date": signal_date,
            "ts_code": code,
            "avg_amt_20": 1.0,
            "liquidity_rank": position + 1,
            "eligible": True,
            "exclusion_reason": None,
        }
        for signal_date in signal_dates
        for position, code in enumerate(codes)
    ]
    return pl.DataFrame(rows)


def _panel(prices: dict[str, dict[dt.date, float]]) -> pl.LazyFrame:
    rows = [
        {
            "ts_code": code,
            "trade_date": trade_date,
            "vwap": vwap,
            "volume": 1_000.0,
            "amt": 1.0e6,
        }
        for code, series in prices.items()
        for trade_date, vwap in series.items()
    ]
    return pl.DataFrame(rows).lazy()


def _rising_prices(codes: list[str], base: float = 10.0) -> dict[str, dict[dt.date, float]]:
    return {
        code: {trade_date: base + 10.0 * position + index for index, trade_date in enumerate(DATES)}
        for position, code in enumerate(codes)
    }


def _rows_by_key(labels: pl.DataFrame) -> dict[tuple[dt.date, str], dict[str, object]]:
    return {
        (row[COL_SIGNAL_DATE], row[COL_TS_CODE]): row
        for row in labels.iter_rows(named=True)
    }


def test_entry_and_exit_follow_scheduled_market_dates_across_a_holiday(
    config: ExperimentConfig,
) -> None:
    universe = _universe([SIGNAL_0208, SIGNAL_0223, SIGNAL_0301], ["000001.SZ", "000002.SZ"])
    result = build_label_table(
        universe, _panel(_rising_prices(["000001.SZ", "000002.SZ"])), _calendar(), config
    )
    rows = _rows_by_key(result.labels)

    # W06 is holiday-shortened, but entry is still the next market date.
    first = rows[(SIGNAL_0208, "000001.SZ")]
    assert first[COL_ENTRY_DATE] == dt.date(2024, 2, 19)
    assert first[COL_EXIT_DATE] == dt.date(2024, 2, 26)
    assert first[COL_FORWARD_VWAP_RETURN] == pytest.approx(19.0 / 14.0 - 1.0)

    second = rows[(SIGNAL_0223, "000001.SZ")]
    assert second[COL_ENTRY_DATE] == dt.date(2024, 2, 26)
    assert second[COL_EXIT_DATE] == dt.date(2024, 3, 4)
    assert second[COL_FORWARD_VWAP_RETURN] == pytest.approx(24.0 / 19.0 - 1.0)

    third = rows[(SIGNAL_0301, "000001.SZ")]
    assert third[COL_ENTRY_DATE] == dt.date(2024, 3, 4)
    assert third[COL_EXIT_DATE] == dt.date(2024, 3, 11)
    assert third[COL_FORWARD_VWAP_RETURN] == pytest.approx(29.0 / 24.0 - 1.0)

    assert result.labels.height == 6
    assert result.labels.columns == list(WEEKLY_LABEL_COLUMNS)


def test_nonpositive_entry_vwap_drops_one_stock_but_keeps_the_group(
    config: ExperimentConfig,
) -> None:
    prices = _rising_prices(["000001.SZ", "000002.SZ", "000003.SZ"])
    prices["000002.SZ"][dt.date(2024, 2, 19)] = 0.0
    universe = _universe([SIGNAL_0208], ["000001.SZ", "000002.SZ", "000003.SZ"])

    result = build_label_table(universe, _panel(prices), _calendar(), config)

    assert result.labels.height == 2
    assert result.labels[COL_TS_CODE].to_list() == ["000001.SZ", "000003.SZ"]
    drops = {
        (row[COL_SIGNAL_DATE], row["reason"]): row["count"]
        for row in result.drops.iter_rows(named=True)
    }
    assert drops[(SIGNAL_0208, LABEL_DROP_ENTRY_VWAP)] == 1
    assert (SIGNAL_0208, LABEL_DROP_GROUP) not in drops


def test_relevance_bins_span_zero_to_nineteen_with_deterministic_ties(
    config: ExperimentConfig,
) -> None:
    codes = [f"{index:06d}.SZ" for index in range(1, 21)]
    universe = _universe([SIGNAL_0208], codes)
    prices: dict[str, dict[dt.date, float]] = {}
    for position, code in enumerate(codes, start=1):
        # codes 19 and 20 tie for the best return; ts_code ascending breaks it
        exit_vwap = 1.19 if position >= 19 else 1.0 + position * 0.01
        prices[code] = {
            trade_date: (
                1.0
                if trade_date == dt.date(2024, 2, 19)
                else exit_vwap
                if trade_date == dt.date(2024, 2, 26)
                else 5.0
            )
            for trade_date in DATES
        }

    result = build_label_table(universe, _panel(prices), _calendar(), config)
    relevance = dict(zip(result.labels[COL_TS_CODE], result.labels[COL_RELEVANCE_20], strict=True))

    assert result.labels.height == 20
    assert relevance["000001.SZ"] == 0  # worst return
    assert relevance["000018.SZ"] == 17
    assert relevance["000019.SZ"] == 18
    assert relevance["000020.SZ"] == 19  # best return, larger ts_code wins the tie
    assert sorted(relevance.values()) == list(range(20))
    assert result.labels.schema[COL_RELEVANCE_20] == pl.Int64


def _staged_prices(
    codes: list[str], entry_date: dt.date, exit_date: dt.date, base: float = 10.0
) -> dict[str, dict[dt.date, float]]:
    """Distinct, monotonically increasing returns per code within one group."""
    prices: dict[str, dict[dt.date, float]] = {}
    for position, code in enumerate(codes):
        entry_vwap = base + position
        exit_vwap = entry_vwap * (1.0 + 0.01 * (position + 1))
        prices[code] = {
            trade_date: (
                entry_vwap
                if trade_date == entry_date
                else exit_vwap
                if trade_date == exit_date
                else base
            )
            for trade_date in DATES
        }
    return prices


def test_binning_stays_equal_frequency_for_small_and_large_groups(
    config: ExperimentConfig,
) -> None:
    small_codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    large_codes = [f"6000{index:02d}.SH" for index in range(40)]
    universe = pl.concat(
        [
            _universe([SIGNAL_0208], small_codes),
            _universe([SIGNAL_0223], large_codes),
        ]
    )
    prices = {
        **_staged_prices(small_codes, dt.date(2024, 2, 19), dt.date(2024, 2, 26)),
        **_staged_prices(large_codes, dt.date(2024, 2, 26), dt.date(2024, 3, 4)),
    }

    result = build_label_table(universe, _panel(prices), _calendar(), config)

    small = result.labels.filter(pl.col(COL_SIGNAL_DATE) == SIGNAL_0208)
    assert sorted(small[COL_RELEVANCE_20].to_list()) == [0, 9, 19]

    large = result.labels.filter(pl.col(COL_SIGNAL_DATE) == SIGNAL_0223)
    assert large.height == 40
    counts = large.group_by(COL_RELEVANCE_20).len()["len"].to_list()
    assert counts == [2] * config.alpha.label_bins
    assert large.sort(COL_FORWARD_VWAP_RETURN)[COL_TS_CODE][-1] == "600039.SH"
    assert large.filter(pl.col(COL_TS_CODE) == "600039.SH")[COL_RELEVANCE_20][0] == 19


def test_labels_do_not_read_signal_day_or_earlier_prices(
    config: ExperimentConfig,
) -> None:
    universe = _universe([SIGNAL_0208], ["000001.SZ", "000002.SZ"])
    original = _rising_prices(["000001.SZ", "000002.SZ"])
    scrambled = {
        code: {
            trade_date: (999.0 if trade_date <= SIGNAL_0208 else vwap)
            for trade_date, vwap in series.items()
        }
        for code, series in original.items()
    }

    first = build_label_table(universe, _panel(original), _calendar(), config)
    second = build_label_table(universe, _panel(scrambled), _calendar(), config)

    assert first.labels.equals(second.labels)


def test_single_member_group_is_omitted_and_audited(config: ExperimentConfig) -> None:
    prices = _rising_prices(["000001.SZ", "000002.SZ"])
    prices["000002.SZ"][dt.date(2024, 2, 26)] = -1.0  # entry row unusable
    universe = _universe([SIGNAL_0223], ["000001.SZ", "000002.SZ"])

    result = build_label_table(universe, _panel(prices), _calendar(), config)

    assert result.labels.height == 0
    drops = {
        (row[COL_SIGNAL_DATE], row["reason"]): row["count"]
        for row in result.drops.iter_rows(named=True)
    }
    assert drops[(SIGNAL_0223, LABEL_DROP_ENTRY_VWAP)] == 1
    assert drops[(SIGNAL_0223, LABEL_DROP_GROUP)] == 1


def test_terminal_signal_groups_have_no_execution_dates(
    config: ExperimentConfig,
) -> None:
    universe = _universe([SIGNAL_0315, SIGNAL_0318], ["000001.SZ", "000002.SZ"])

    result = build_label_table(
        universe, _panel(_rising_prices(["000001.SZ", "000002.SZ"])), _calendar(), config
    )

    assert result.labels.height == 0
    assert set(result.drops["reason"].to_list()) == {LABEL_DROP_NO_EXECUTION_DATE}


def test_build_weekly_labels_runs_the_full_universe_pipeline(
    config: ExperimentConfig,
) -> None:
    dates = [dt.date(2018, 1, 1) + dt.timedelta(days=offset) for offset in range(280)]
    prices = {
        code: {trade_date: 10.0 + 0.01 * index + offset for index, trade_date in enumerate(dates)}
        for offset, code in enumerate(["000001.SZ", "000002.SZ", "000003.SZ"])
    }

    labels = build_weekly_labels(_panel(prices), build_trading_calendar(pl.Series(list(dates))), config)

    assert labels.columns == list(WEEKLY_LABEL_COLUMNS)
    assert labels.height > 0
    assert (labels[COL_ENTRY_DATE] > labels[COL_SIGNAL_DATE]).all()
    assert (labels[COL_EXIT_DATE] > labels[COL_ENTRY_DATE]).all()
    assert labels[COL_RELEVANCE_20].min() >= 0
    assert labels[COL_RELEVANCE_20].max() <= 19
    assert labels[COL_RELEVANCE_20].dtype == pl.Int64
