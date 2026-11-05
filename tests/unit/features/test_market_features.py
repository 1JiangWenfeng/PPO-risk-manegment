"""Exact market-feature formulas (design §8.1; plan Stage 2 Task 2).

The fixture is a 65-date, five-name in-memory panel whose ``pct_chg`` values
are listed literally below. The expected values are recomputed with the
``statistics``/``math`` standard library from those same literal lists -- an
independent implementation of the documented rule, not a copy of the Polars
code -- so every formula is pinned by hand-checkable arithmetic.

The tests cover:

* all nine §8.1 features on the final signal date;
* the inclusive ``pct_chg <= -5`` boundary;
* the 5/20 trading-day amount and turnover log ratios;
* the 60-day equal-weight NAV drawdown;
* ``sqrt(252)`` annualisation of the 20-day volatility;
* a null feature when the window is too short (never a shrunk window);
* invariance to rows appended after the signal date;
* train-window-only standardisation clipped to ``[-5, 5]``.
"""

from __future__ import annotations

import datetime as dt
import math
import statistics

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.features.market import (
    MARKET_FEATURE_NAMES,
    MARKET_FEATURE_VERSION,
    build_weekly_market_features,
    standardize_market_features,
)

ANNUALIZATION = math.sqrt(252.0)
DATES = [dt.date(2020, 1, 1) + dt.timedelta(days=offset) for offset in range(65)]
SIGNAL_INDEX = 64

#: Daily ``pct_chg`` in percent. The last five dates are the interesting tail.
A_PCT = [1.0] * 60 + [2.0, -3.0, 1.5, -6.0, 0.5]
B_PCT = [-2.0] * 60 + [-1.0, 4.0, -5.0, 2.0, -0.5]
C_PCT = [0.5] * 60 + [0.0, 1.0, 3.0, -5.0, 2.5]
E_PCT = [0.25] * 65

#: Dates 62 and 63 carry a zero close for E, so those rows contribute nothing.
E_INVALID_INDEX = (62, 63)

MEMBERS = ("A", "B", "C", "D", "E")


def _amt(index: int) -> float:
    return 500.0 if index < 45 else (750.0 if index < 60 else 1250.0)


def _turn(index: int) -> float:
    return 1.0 if index < 45 else (1.5 if index < 60 else 2.0)


def _panel_rows(extra_dates: int = 0) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    count = len(DATES)
    for index, trade_date in enumerate(DATES):
        for code, pct in (
            ("A", A_PCT[index]),
            ("B", B_PCT[index]),
            ("C", C_PCT[index]),
            ("E", E_PCT[index]),
        ):
            close = 10.0
            if code == "E" and index in E_INVALID_INDEX:
                close = 0.0
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": trade_date,
                    "close": close,
                    "pct_chg": pct,
                    "amt": _amt(index),
                    "turn": _turn(index),
                }
            )
        # D never has a positive close: its rows are diagnostics only.
        rows.append(
            {
                "ts_code": "D",
                "trade_date": trade_date,
                "close": 0.0,
                "pct_chg": None,
                "amt": _amt(index),
                "turn": _turn(index),
            }
        )
    for offset in range(1, extra_dates + 1):
        trade_date = DATES[-1] + dt.timedelta(days=offset)
        for code in MEMBERS:
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": trade_date,
                    "close": 10.0,
                    "pct_chg": 12.0,
                    "amt": 9.0e9,
                    "turn": 99.0,
                }
            )
    return rows


def _panel(extra_dates: int = 0) -> pl.LazyFrame:
    return pl.DataFrame(_panel_rows(extra_dates)).lazy()


def _universes(signal_dates: list[dt.date], members=MEMBERS) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "signal_date": [signal for signal in signal_dates for _ in members],
            "ts_code": [code for _ in signal_dates for code in members],
            "eligible": [True] * (len(signal_dates) * len(members)),
        }
    )


def _valid_pct(index: int) -> list[float]:
    """``pct_chg`` of names whose close is positive on ``index``."""
    values = {
        "A": A_PCT[index],
        "B": B_PCT[index],
        "C": C_PCT[index],
        "E": None if index in E_INVALID_INDEX else E_PCT[index],
        "D": None,
    }
    return [value for value in values.values() if value is not None]


def _date_stats(index: int) -> dict[str, float]:
    pct = _valid_pct(index)
    returns = [value / 100.0 for value in pct]
    return {
        "mean": statistics.fmean(returns),
        "advance": sum(value > 0.0 for value in pct) / len(pct),
        "decline": sum(value <= -5.0 for value in pct) / len(pct),
        "dispersion": statistics.pstdev(returns),
        "amt": sum(_amt(index) for _ in MEMBERS),
        "turn": sum(_turn(index) for _ in MEMBERS),
    }


def _window(t_index: int, length: int) -> list[dict[str, float]] | None:
    if t_index + 1 < length:
        return None
    return [_date_stats(index) for index in range(t_index - length + 1, t_index + 1)]


def _expected_features(t_index: int) -> dict[str, float | None]:
    expected: dict[str, float | None] = {name: None for name in MARKET_FEATURE_NAMES}

    five = _window(t_index, 5)
    twenty = _window(t_index, 20)
    sixty = _window(t_index, 60)

    if five is not None:
        product = 1.0
        for stats in five:
            product *= 1.0 + stats["mean"]
        expected["mkt_ret_5"] = product - 1.0
        expected["mkt_advance_share_5"] = statistics.fmean(
            stats["advance"] for stats in five
        )
        expected["mkt_extreme_decline_5"] = statistics.fmean(
            stats["decline"] for stats in five
        )
        expected["mkt_dispersion_5"] = statistics.fmean(
            stats["dispersion"] for stats in five
        )

    if twenty is not None:
        product = 1.0
        for stats in twenty:
            product *= 1.0 + stats["mean"]
        expected["mkt_ret_20"] = product - 1.0
        means = [stats["mean"] for stats in twenty]
        expected["mkt_vol_20"] = statistics.pstdev(means) * ANNUALIZATION
        mean_amt_20 = statistics.fmean(stats["amt"] for stats in twenty)
        mean_turn_20 = statistics.fmean(stats["turn"] for stats in twenty)
        if five is not None:
            mean_amt_5 = statistics.fmean(stats["amt"] for stats in five)
            mean_turn_5 = statistics.fmean(stats["turn"] for stats in five)
            expected["mkt_amt_log_ratio"] = math.log(mean_amt_5) - math.log(mean_amt_20)
            expected["mkt_turn_log_ratio"] = math.log(mean_turn_5) - math.log(
                mean_turn_20
            )

    if sixty is not None:
        nav = [1.0]
        for stats in sixty:
            nav.append(nav[-1] * (1.0 + stats["mean"]))
        expected["mkt_dd_60"] = nav[-1] / max(nav) - 1.0

    return expected


def _row(frame: pl.DataFrame, signal_date: dt.date) -> dict[str, object]:
    return frame.filter(pl.col("signal_date") == signal_date).row(0, named=True)


def _close(actual: float | None, expected: float | None, name: str) -> None:
    assert expected is not None, f"{name}: the fixture cannot produce a null here"
    assert actual is not None, f"{name}: expected {expected!r}, got null"
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-15), name


@pytest.fixture(scope="module")
def features() -> pl.DataFrame:
    return build_weekly_market_features(
        _panel(), _universes([DATES[3], DATES[19], DATES[SIGNAL_INDEX]])
    )


def test_nine_features_on_hand_calculated_fixture(features: pl.DataFrame) -> None:
    expected = _expected_features(SIGNAL_INDEX)
    row = _row(features, DATES[SIGNAL_INDEX])
    for name in MARKET_FEATURE_NAMES:
        _close(row[name], expected[name], name)

    assert set(expected) == set(MARKET_FEATURE_NAMES)
    assert len(MARKET_FEATURE_NAMES) == 9


def test_extreme_decline_is_inclusive(features: pl.DataFrame) -> None:
    """``pct_chg == -5`` exactly counts; the 5-day mean is 0.2 over the tail."""
    row = _row(features, DATES[SIGNAL_INDEX])
    declines = [
        sum(value <= -5.0 for value in _valid_pct(index)) / len(_valid_pct(index))
        for index in range(SIGNAL_INDEX - 4, SIGNAL_INDEX + 1)
    ]
    assert declines == pytest.approx([0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0])
    assert row["mkt_extreme_decline_5"] == pytest.approx(0.2, rel=1e-12)


def test_amount_and_turnover_log_ratios(features: pl.DataFrame) -> None:
    row = _row(features, DATES[SIGNAL_INDEX])
    # 5 x 1250 = 6250 per date recently; 20-day mean = (5*6250 + 15*3750) / 20.
    assert row["mkt_amt_log_ratio"] == pytest.approx(
        math.log(6250.0) - math.log(4375.0), rel=1e-12
    )
    assert row["mkt_turn_log_ratio"] == pytest.approx(
        math.log(10.0) - math.log(8.125), rel=1e-12
    )


def test_drawdown_and_volatility_annualisation(features: pl.DataFrame) -> None:
    row = _row(features, DATES[SIGNAL_INDEX])
    means = [_date_stats(index)["mean"] for index in range(SIGNAL_INDEX - 19, SIGNAL_INDEX + 1)]
    assert row["mkt_vol_20"] == pytest.approx(
        statistics.pstdev(means) * math.sqrt(252.0), rel=1e-12
    )
    nav = [1.0]
    for index in range(SIGNAL_INDEX - 59, SIGNAL_INDEX + 1):
        nav.append(nav[-1] * (1.0 + _date_stats(index)["mean"]))
    drawdown = nav[-1] / max(nav) - 1.0
    assert row["mkt_dd_60"] == pytest.approx(drawdown, rel=1e-12)
    assert row["mkt_dd_60"] <= 0.0


def test_missing_rows_are_counted_not_used(features: pl.DataFrame) -> None:
    row = _row(features, DATES[SIGNAL_INDEX])
    # D contributes 60 invalid rows, E contributes its two zero-close rows.
    assert row["n_missing_return_rows"] == 62
    assert row["n_names"] == len(MEMBERS)
    assert row["market_feature_version"] == MARKET_FEATURE_VERSION


def test_null_when_window_is_too_short(features: pl.DataFrame) -> None:
    early = _row(features, DATES[3])
    assert all(early[name] is None for name in MARKET_FEATURE_NAMES)
    assert early["n_missing_return_rows"] == 4  # four dates x the invalid name D
    assert early["n_names"] == len(MEMBERS)

    mid = _row(features, DATES[19])
    assert mid["mkt_dd_60"] is None
    expected = _expected_features(19)
    for name in MARKET_FEATURE_NAMES:
        if name == "mkt_dd_60":
            continue
        assert mid[name] is not None, name
        _close(mid[name], expected[name], f"{name}@{DATES[19]}")


def test_future_rows_do_not_change_earlier_features() -> None:
    universes = _universes([DATES[19], DATES[SIGNAL_INDEX]])
    baseline = build_weekly_market_features(_panel(), universes)
    appended = build_weekly_market_features(_panel(extra_dates=16), universes)
    assert_frame_equal(baseline, appended)


def test_future_signal_dates_do_not_change_earlier_rows() -> None:
    baseline = build_weekly_market_features(
        _panel(), _universes([DATES[19], DATES[SIGNAL_INDEX]])
    )
    extended = build_weekly_market_features(
        _panel(extra_dates=1),
        _universes([DATES[19], DATES[SIGNAL_INDEX], DATES[-1] + dt.timedelta(days=1)]),
    )
    prefix = extended.filter(pl.col("signal_date") <= DATES[SIGNAL_INDEX])
    assert_frame_equal(baseline, prefix)


def test_signal_date_without_eligible_names_is_all_null() -> None:
    universes = _universes([DATES[SIGNAL_INDEX]]).with_columns(
        pl.lit(False).alias("eligible")
    )
    frame = build_weekly_market_features(_panel(), universes)
    row = _row(frame, DATES[SIGNAL_INDEX])
    assert row["n_names"] == 0
    assert all(row[name] is None for name in MARKET_FEATURE_NAMES)


def test_output_is_one_row_per_signal_date(features: pl.DataFrame) -> None:
    assert features.height == 3
    assert features["signal_date"].is_sorted()
    assert set(features.columns) == {
        "signal_date",
        *MARKET_FEATURE_NAMES,
        "n_names",
        "n_missing_return_rows",
        "market_feature_version",
    }


def test_standardize_uses_train_window_and_clips() -> None:
    train = pl.DataFrame(
        {
            "signal_date": [dt.date(2021, 1, 1), dt.date(2021, 1, 8), dt.date(2021, 1, 15)],
            "mkt_ret_5": [0.01, 0.02, 0.03],
            "mkt_vol_20": [0.10, 0.20, 0.30],
            "n_names": [10, 10, 10],
        }
    )
    apply = pl.DataFrame(
        {
            "signal_date": [dt.date(2021, 2, 1), dt.date(2021, 2, 8), dt.date(2021, 2, 15)],
            "mkt_ret_5": [0.02, 0.50, None],
            "mkt_vol_20": [0.20, -0.35, 0.20],
            "n_names": [11, 12, 13],
        }
    )
    result = standardize_market_features(train, apply)

    # Train mean 0.02, population std 0.008163... -> 0.02 is 0, 0.50 is clipped.
    assert result["mkt_ret_5"][0] == pytest.approx(0.0, abs=1e-12)
    assert result["mkt_ret_5"][1] == pytest.approx(5.0)
    assert result["mkt_ret_5"][2] is None
    assert result["mkt_vol_20"][1] == pytest.approx(-5.0)
    # Untouched columns pass through, order is preserved.
    assert result.columns == apply.columns
    assert result["n_names"].to_list() == [11, 12, 13]
    assert result["signal_date"].to_list() == apply["signal_date"].to_list()


def test_standardize_zero_variance_train_column_becomes_zero() -> None:
    train = pl.DataFrame(
        {
            "signal_date": [dt.date(2021, 1, 1), dt.date(2021, 1, 8)],
            "mkt_dd_60": [0.0, 0.0],
        }
    )
    apply = pl.DataFrame(
        {"signal_date": [dt.date(2021, 2, 1)], "mkt_dd_60": [-0.25]}
    )
    result = standardize_market_features(train, apply)
    assert result["mkt_dd_60"].to_list() == [0.0]
