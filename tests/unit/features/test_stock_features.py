"""Point-in-time stock feature contracts (design §9.2, §16; plan Stage 2 Task 1).

Every fixture is a small in-memory panel built from explicit close paths, so
the expected values below are either hand-computed or an independent NumPy
re-implementation of the documented window rule. The real parquet is never
touched.

The tests pin:

* exact trailing windows (1/5/10/20/60/120 returns, reversal sign);
* downside volatility that uses only negative returns;
* maximum drawdown against a hand-computed trough;
* beta / residual volatility over the trailing 60 observations only;
* whole-frame invariance when future rows are appended;
* the label column never entering the feature matrix;
* ``features_complete`` and the regime-probability contract.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import COL_SIGNAL_DATE, COL_TS_CODE
from cvar_portfolio.features.stock import (
    FEATURE_VERSION,
    REGIME_PROBABILITY_COLUMNS,
    STOCK_FEATURE_NAMES,
    build_weekly_stock_feature_table,
    build_weekly_stock_features,
)
from cvar_portfolio.paths import REPO_ROOT

ANNUALIZATION = math.sqrt(252.0)
START = dt.date(2019, 1, 1)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs" / "main.yaml")


def _dates(count: int) -> list[dt.date]:
    return [START + dt.timedelta(days=offset) for offset in range(count)]


def _stock_rows(
    code: str,
    dates: list[dt.date],
    closes: list[float],
    *,
    amt: float = 1.0e7,
    volume: float = 1.0e6,
    turn: float = 1.0,
    label: float = 0.0,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    previous = closes[0]
    for trade_date, close in zip(dates, closes):
        rows.append(
            {
                "ts_code": code,
                "trade_date": trade_date,
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "vwap": close,
                "pct_chg": (close / previous - 1.0) * 100.0,
                "volume": volume,
                "amt": amt,
                "turn": turn,
                "y_ret_1d": label,
            }
        )
        previous = close
    return rows


def _panel(rows: list[dict[str, object]]) -> pl.LazyFrame:
    return pl.DataFrame(rows).lazy()


def _by_date(table: pl.DataFrame) -> dict[dt.date, dict[str, object]]:
    return {row[COL_SIGNAL_DATE]: row for row in table.iter_rows(named=True)}


def _constant_path(count: int, start: float = 10.0, rate: float = 0.01) -> list[float]:
    return [start * (1.0 + rate) ** index for index in range(count)]


def _signal_dates(dates: list[dt.date]) -> pl.DataFrame:
    return pl.DataFrame({COL_SIGNAL_DATE: dates})


def test_returns_use_exact_trailing_windows(config: ExperimentConfig) -> None:
    dates = _dates(200)
    closes = _constant_path(200)
    panel = _panel(_stock_rows("000001.SZ", dates, closes))
    signals = _signal_dates([dates[25], dates[119], dates[120]])

    table = build_weekly_stock_feature_table(panel, signals, config)
    rows = _by_date(table)

    assert table.height == 3
    early = rows[dates[25]]
    assert early["ret_1"] == pytest.approx(1.01**1 - 1.0)
    assert early["ret_5"] == pytest.approx(1.01**5 - 1.0)
    assert early["ret_10"] == pytest.approx(1.01**10 - 1.0)
    assert early["ret_20"] == pytest.approx(1.01**20 - 1.0)
    assert early["ret_60"] is None  # only 26 valid observations
    assert early["ret_120"] is None

    # ret_120 consumes 120 daily returns (121 closes): exactly 120 observations
    # is one return short and must be null, 121 observations is enough.
    assert rows[dates[119]]["ret_120"] is None
    assert rows[dates[120]]["ret_120"] == pytest.approx(1.01**120 - 1.0)
    assert rows[dates[119]]["ret_60"] == pytest.approx(1.01**60 - 1.0)


def test_reversal_is_minus_five_day_return(config: ExperimentConfig) -> None:
    dates = _dates(40)
    closes = [10.0 + 0.1 * index for index in range(40)]
    panel = _panel(_stock_rows("000001.SZ", dates, closes))

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[39]]), config)

    row = table.row(0, named=True)
    assert row["ret_5"] == pytest.approx(closes[39] / closes[34] - 1.0)
    assert row["reversal_5"] == pytest.approx(-row["ret_5"])


def test_downside_volatility_uses_only_negative_returns(config: ExperimentConfig) -> None:
    daily_returns = [0.01] * 25 + [0.02, -0.01, 0.03, -0.01, 0.01]
    closes = [10.0]
    for value in daily_returns:
        closes.append(closes[-1] * (1.0 + value))
    dates = _dates(len(closes))
    panel = _panel(_stock_rows("000001.SZ", dates, closes))

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[-1]]), config)

    window = np.asarray(daily_returns[-5:], dtype=float)
    negatives = window[window < 0.0]
    expected_downside = float(np.sqrt(np.mean(negatives**2))) * ANNUALIZATION
    expected_vol = float(np.std(window, ddof=0)) * ANNUALIZATION

    row = table.row(0, named=True)
    assert row["ret_1"] == pytest.approx(0.01)
    assert row["downside_vol_5"] == pytest.approx(expected_downside)
    assert row["vol_5"] == pytest.approx(expected_vol)
    assert row["downside_vol_5"] < row["vol_5"]


def test_max_drawdown_matches_hand_computed_trough(config: ExperimentConfig) -> None:
    closes = [
        10.0, 10.5, 11.0, 12.0, 11.5, 11.0, 10.0, 9.5, 9.8, 10.2,
        10.4, 10.1, 9.9, 10.3, 10.6, 10.8, 10.5, 10.2, 10.9, 11.2,
        11.0, 10.7, 10.85, 11.1, 11.3, 11.15, 11.0, 11.2, 11.4, 11.5,
    ]
    dates = _dates(len(closes))
    panel = _panel(_stock_rows("000001.SZ", dates, closes))

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[-1]]), config)

    window = np.asarray(closes[-20:], dtype=float)
    running_max = np.maximum.accumulate(window)
    expected = float(-(window / running_max - 1.0).min())

    row = table.row(0, named=True)
    assert expected > 0.0
    assert row["mdd_20"] == pytest.approx(expected)
    assert row["mdd_60"] is None  # only 30 observations


def _market_fixture() -> tuple[list[dt.date], list[float], list[float], pl.LazyFrame]:
    generator = np.random.default_rng(11)
    dates = _dates(100)
    returns_a = generator.normal(0.001, 0.02, size=100)
    returns_b = generator.normal(0.0005, 0.015, size=100)
    returns_a[0] = 0.0
    returns_b[0] = 0.0

    def closes_from(returns: np.ndarray) -> list[float]:
        return list(10.0 * np.cumprod(1.0 + returns))

    closes_a = closes_from(returns_a)
    closes_b = closes_from(returns_b)
    rows = _stock_rows("000001.SZ", dates, closes_a) + _stock_rows("000002.SZ", dates, closes_b)
    return dates, closes_a, closes_b, _panel(rows)


def test_beta_and_residual_volatility_use_trailing_60_observations(
    config: ExperimentConfig,
) -> None:
    dates, closes_a, closes_b, panel = _market_fixture()
    signals = _signal_dates([dates[58], dates[59], dates[99]])

    table = build_weekly_stock_feature_table(panel, signals, config)
    rows = {(row[COL_SIGNAL_DATE], row[COL_TS_CODE]): row for row in table.iter_rows(named=True)}

    assert rows[(dates[58], "000001.SZ")]["beta_60"] is None  # 58 returns
    assert rows[(dates[59], "000001.SZ")]["beta_60"] is None  # 59 returns

    stock_returns = np.asarray(closes_a[1:]) / np.asarray(closes_a[:-1]) - 1.0
    other_returns = np.asarray(closes_b[1:]) / np.asarray(closes_b[:-1]) - 1.0
    market = (stock_returns + other_returns) / 2.0
    window_stock = stock_returns[-60:]
    window_market = market[-60:]
    variance_market = float(np.var(window_market, ddof=0))
    beta = float(np.cov(window_stock, window_market, ddof=0)[0, 1] / variance_market)
    residual = math.sqrt(
        float(np.var(window_stock, ddof=0)) - beta**2 * variance_market
    ) * ANNUALIZATION
    beta_other = float(
        np.cov(other_returns[-60:], window_market, ddof=0)[0, 1] / variance_market
    )

    row = rows[(dates[99], "000001.SZ")]
    assert row["beta_60"] == pytest.approx(beta, rel=1e-9, abs=1e-12)
    assert row["resid_vol_60"] == pytest.approx(residual, rel=1e-9, abs=1e-12)
    assert rows[(dates[99], "000002.SZ")]["beta_60"] == pytest.approx(
        beta_other, rel=1e-9, abs=1e-12
    )


def test_future_appended_rows_do_not_change_any_output(config: ExperimentConfig) -> None:
    dates = _dates(140)
    generator = np.random.default_rng(3)
    closes = list(10.0 * np.cumprod(1.0 + generator.normal(0.0005, 0.02, size=140)))
    base_rows = _stock_rows("000001.SZ", dates, closes)
    signals = _signal_dates([dates[70], dates[139]])

    base_table = build_weekly_stock_feature_table(_panel(base_rows), signals, config)
    base_standardized = build_weekly_stock_features(_panel(base_rows), signals, config)

    future_dates = [dates[-1] + dt.timedelta(days=offset) for offset in range(1, 21)]
    future_closes = [closes[-1] * (1.5**offset) for offset in range(1, 21)]
    appended_rows = base_rows + _stock_rows("000001.SZ", future_dates, future_closes)
    appended_rows += _stock_rows("600000.SH", future_dates, future_closes)

    appended_table = build_weekly_stock_feature_table(_panel(appended_rows), signals, config)
    appended_standardized = build_weekly_stock_features(_panel(appended_rows), signals, config)

    assert_frame_equal(base_table, appended_table)
    assert_frame_equal(base_standardized, appended_standardized)
    assert base_table.height == 2


def test_a_later_listed_stock_does_not_change_earlier_signal_dates(
    config: ExperimentConfig,
) -> None:
    dates = _dates(140)
    generator = np.random.default_rng(5)
    closes = list(10.0 * np.cumprod(1.0 + generator.normal(0.0, 0.02, size=140)))
    base_rows = _stock_rows("000001.SZ", dates, closes)
    signals = _signal_dates([dates[70], dates[139]])

    base_table = build_weekly_stock_feature_table(_panel(base_rows), signals, config)

    later_rows = _stock_rows("600000.SH", dates[100:], closes[100:])
    combined = build_weekly_stock_feature_table(
        _panel(base_rows + later_rows), signals, config
    )

    assert set(combined[COL_TS_CODE].to_list()) == {"000001.SZ", "600000.SH"}
    assert_frame_equal(
        base_table.filter(pl.col(COL_SIGNAL_DATE) == dates[70]),
        combined.filter(
            (pl.col(COL_SIGNAL_DATE) == dates[70]) & (pl.col(COL_TS_CODE) == "000001.SZ")
        ),
    )


def test_features_complete_requires_every_required_feature(config: ExperimentConfig) -> None:
    dates = _dates(200)
    closes = _constant_path(200)
    rows = _stock_rows("000001.SZ", dates, closes)
    rows += _stock_rows("000002.SZ", dates[150:], closes[150:])
    panel = _panel(rows)

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[199]]), config)
    by_code = {row[COL_TS_CODE]: row for row in table.iter_rows(named=True)}

    assert by_code["000001.SZ"]["features_complete"] is True
    assert by_code["000002.SZ"]["features_complete"] is False
    assert by_code["000002.SZ"]["ret_120"] is None
    # No regime table injected: probabilities stay null but do not block
    # completeness of the fully observed name.
    for column in REGIME_PROBABILITY_COLUMNS:
        assert by_code["000001.SZ"][column] is None
        assert by_code["000002.SZ"][column] is None


def test_regime_probabilities_are_joined_and_never_standardized(
    config: ExperimentConfig,
) -> None:
    dates = _dates(200)
    closes = _constant_path(200)
    rows = _stock_rows("000001.SZ", dates, closes)
    rows += _stock_rows("000002.SZ", dates, [close * 1.1 for close in closes])
    panel = _panel(rows)
    signal = dates[199]
    probs = pl.DataFrame(
        {
            COL_SIGNAL_DATE: [signal, signal],
            COL_TS_CODE: ["000001.SZ", "000002.SZ"],
            "p_low": [0.1, 0.2],
            "p_normal": [0.3, 0.5],
            "p_stress": [0.6, 0.3],
        }
    )

    table = build_weekly_stock_feature_table(
        panel, _signal_dates([signal]), config, regime_probs=probs
    )
    by_code = {row[COL_TS_CODE]: row for row in table.iter_rows(named=True)}
    assert by_code["000001.SZ"]["p_stress"] == pytest.approx(0.6)
    assert by_code["000002.SZ"]["p_normal"] == pytest.approx(0.5)

    standardized = build_weekly_stock_features(
        panel, _signal_dates([signal]), config, regime_probs=probs
    )
    by_code = {row[COL_TS_CODE]: row for row in standardized.iter_rows(named=True)}
    assert by_code["000001.SZ"]["p_stress"] == pytest.approx(0.6)
    assert by_code["000001.SZ"]["p_low"] == pytest.approx(0.1)


def test_continuous_features_are_standardized_within_signal_date(
    config: ExperimentConfig,
) -> None:
    dates = _dates(140)
    generator = np.random.default_rng(9)
    rows: list[dict[str, object]] = []
    for position, code in enumerate(("000001.SZ", "000002.SZ", "600000.SH")):
        returns = generator.normal(0.001 * (position + 1), 0.02, size=140)
        rows += _stock_rows(code, dates, list(10.0 * np.cumprod(1.0 + returns)))
    panel = _panel(rows)
    signals = _signal_dates([dates[80], dates[139]])

    raw = build_weekly_stock_feature_table(panel, signals, config)
    standardized = build_weekly_stock_features(panel, signals, config)

    assert standardized.height == raw.height == 6
    assert standardized.columns == raw.columns
    for name in STOCK_FEATURE_NAMES:
        assert standardized[name].dtype == pl.Float64
    for date in (dates[80], dates[139]):
        standardized_slice = standardized.filter(pl.col(COL_SIGNAL_DATE) == date)
        raw_slice = raw.filter(pl.col(COL_SIGNAL_DATE) == date)
        for name in STOCK_FEATURE_NAMES:
            values = standardized_slice[name].to_list()
            if any(value is None for value in values):
                continue
            raw_values = np.asarray(raw_slice[name].to_list(), dtype=float)
            scale = 1.0 + abs(float(raw_values.mean()))
            if float(raw_values.std(ddof=0)) <= 1e-12 * scale:
                # A cross section that is constant by construction (e.g. the
                # synthetic high/low range) must be zeroed, not amplified.
                assert values == [0.0] * len(values)
                continue
            assert float(np.mean(values)) == pytest.approx(0.0, abs=1e-10)
            assert float(np.std(values, ddof=0)) == pytest.approx(1.0, abs=1e-10)
    # Standardisation must actually change the stored values.
    assert standardized["ret_5"].to_list() != raw["ret_5"].to_list()


def test_label_column_is_never_a_feature_and_never_read(config: ExperimentConfig) -> None:
    assert "y_ret_1d" not in STOCK_FEATURE_NAMES
    assert len(STOCK_FEATURE_NAMES) == len(set(STOCK_FEATURE_NAMES))

    dates = _dates(200)
    closes = _constant_path(200)
    signal = dates[199]
    zero_label = _panel(_stock_rows("000001.SZ", dates, closes, label=0.0))
    noisy_label = _panel(_stock_rows("000001.SZ", dates, closes, label=123.456))
    no_label = pl.DataFrame(
        [
            {key: value for key, value in row.items() if key != "y_ret_1d"}
            for row in _stock_rows("000001.SZ", dates, closes)
        ]
    ).lazy()

    first = build_weekly_stock_features(zero_label, _signal_dates([signal]), config)
    second = build_weekly_stock_features(noisy_label, _signal_dates([signal]), config)
    third = build_weekly_stock_features(no_label, _signal_dates([signal]), config)

    assert "y_ret_1d" not in first.columns
    assert_frame_equal(first, second)
    assert_frame_equal(first, third)


def test_only_eligible_universe_pairs_are_emitted(config: ExperimentConfig) -> None:
    dates = _dates(200)
    closes = _constant_path(200)
    panel = _panel(
        _stock_rows("000001.SZ", dates, closes)
        + _stock_rows("000002.SZ", dates, [close * 0.9 for close in closes])
    )
    universe = pl.DataFrame(
        {
            COL_SIGNAL_DATE: [dates[180], dates[180], dates[199], dates[199]],
            COL_TS_CODE: ["000001.SZ", "000002.SZ", "000001.SZ", "000002.SZ"],
            "eligible": [True, False, True, True],
        }
    )

    table = build_weekly_stock_feature_table(panel, universe, config)

    assert table.height == 3
    assert (
        table.filter(pl.col(COL_SIGNAL_DATE) == dates[180])[COL_TS_CODE].to_list()
        == ["000001.SZ"]
    )
    assert table.filter(pl.col(COL_SIGNAL_DATE) == dates[199]).height == 2


def test_output_contract(config: ExperimentConfig) -> None:
    dates = _dates(200)
    closes = _constant_path(200)
    panel = _panel(_stock_rows("000001.SZ", dates, closes))

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[199]]), config)

    assert table.columns == [
        COL_SIGNAL_DATE,
        COL_TS_CODE,
        "feature_version",
        *STOCK_FEATURE_NAMES,
        *REGIME_PROBABILITY_COLUMNS,
        "features_complete",
    ]
    assert table["feature_version"].to_list() == [FEATURE_VERSION]
    assert table["features_complete"].dtype == pl.Boolean
    assert set(REGIME_PROBABILITY_COLUMNS).issubset(table.columns)
    assert table[COL_SIGNAL_DATE].dtype == pl.Date


def test_non_positive_prices_are_treated_as_missing_observations(
    config: ExperimentConfig,
) -> None:
    dates = _dates(30)
    closes = _constant_path(30)
    rows = _stock_rows("000001.SZ", dates, closes)
    rows[29]["close"] = 0.0  # non-positive close on the signal date
    panel = _panel(rows)

    table = build_weekly_stock_feature_table(panel, _signal_dates([dates[29]]), config)

    row = table.row(0, named=True)
    # The window ends at the last valid observation (the previous trading day),
    # so the feature is still computable and finite.
    assert row["ret_1"] == pytest.approx(1.01**1 - 1.0)
    assert row["mdd_20"] is not None
