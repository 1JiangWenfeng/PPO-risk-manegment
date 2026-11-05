"""Fixed-factor baseline: frozen signs, equal weights and missing-value handling.

The fixtures are two- to four-stock panels with hand-written values, so every
expectation below is arithmetic that can be checked by eye. The real parquet
artifacts are never touched.

Design §9.3 fixes the factor set, the signs and the equal weighting:

* 20/60/120-day momentum is positive, 5-day return is negative (reversal);
* 20/60-day volatility and maximum drawdown are negative;
* Amihud illiquidity is negative;
* every factor becomes a within-date cross-sectional percentile first, then the
  signed percentiles are averaged with equal weight;
* a missing factor value is excluded from that factor's percentile and does not
  contribute to the stock's score (it must not silently become zero).
"""

from __future__ import annotations

import dataclasses
import datetime as dt

import polars as pl
import pytest

from cvar_portfolio.alpha.dataset import AlphaDataset
from cvar_portfolio.alpha.factors import (
    DESIGN_FACTOR_SIGNS,
    FACTOR_FEATURE_COLUMNS,
    FACTOR_MODEL_ID,
    FixedFactorModel,
)
from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
)
from cvar_portfolio.features.stock import REGIME_PROBABILITY_COLUMNS, STOCK_FEATURE_NAMES
from cvar_portfolio.paths import REPO_ROOT

CONFIG = load_config(REPO_ROOT / "configs" / "main.yaml")

DATE = dt.date(2021, 1, 8)
ENTRY = dt.date(2021, 1, 11)
EXIT = dt.date(2021, 1, 15)


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #
def _schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        "entry_date": pl.Date,
        "exit_date": pl.Date,
        COL_FORWARD_VWAP_RETURN: pl.Float64,
        COL_RELEVANCE_20: pl.Int64,
    }
    schema.update({name: pl.Float64 for name in STOCK_FEATURE_NAMES})
    schema.update({name: pl.Float64 for name in REGIME_PROBABILITY_COLUMNS})
    return schema


def _layout(frame: pl.DataFrame) -> tuple[tuple[dt.date, ...], tuple[int, ...]]:
    rle = frame[COL_SIGNAL_DATE].rle()
    dates = tuple(rle.struct.field("value").to_list())
    sizes = tuple(int(value) for value in rle.struct.field("len").to_list())
    return dates, sizes


def make_dataset(rows: list[dict], feature_names: tuple[str, ...] | None = None) -> AlphaDataset:
    """Build a valid :class:`AlphaDataset` from sparse row overrides."""
    defaults: dict = {
        "entry_date": ENTRY,
        "exit_date": EXIT,
        COL_FORWARD_VWAP_RETURN: 0.01,
        COL_RELEVANCE_20: 0,
    }
    defaults.update({name: 0.2 for name in REGIME_PROBABILITY_COLUMNS})
    full_rows = []
    for row in rows:
        record = {name: None for name in _schema()}
        record.update(defaults)
        record.update(row)
        full_rows.append(record)
    frame = pl.DataFrame(full_rows, schema=_schema(), orient="row").sort(
        [COL_SIGNAL_DATE, COL_TS_CODE]
    )
    dates, sizes = _layout(frame)
    return AlphaDataset(
        frame=frame,
        feature_names=feature_names or STOCK_FEATURE_NAMES,
        group_sizes=sizes,
        group_dates=dates,
        dataset_version="test",
    )


def _stock(code: str, **values: float) -> dict:
    return {COL_SIGNAL_DATE: DATE, COL_TS_CODE: code, **values}


def _score(model: FixedFactorModel, dataset: AlphaDataset) -> dict[str, float | None]:
    scored = model.fit(dataset).score(dataset)
    return {
        row[COL_TS_CODE]: row["raw_score"] for row in scored.iter_rows(named=True)
    }


# --------------------------------------------------------------------------- #
# Sign tests
# --------------------------------------------------------------------------- #
SIGN_CASES = [
    # (factor, feature column, high value, low value, expected sign on high)
    ("momentum_20", "ret_20", 0.20, 0.05, 1),
    ("momentum_60", "ret_60", 0.30, 0.10, 1),
    ("momentum_120", "ret_120", 0.55, 0.15, 1),
    ("return_5", "ret_5", 0.10, 0.02, -1),
    ("volatility_20", "vol_20", 0.60, 0.20, -1),
    ("volatility_60", "vol_60", 0.70, 0.25, -1),
    ("max_drawdown_20", "mdd_20", 0.30, 0.05, -1),
    ("max_drawdown_60", "mdd_60", 0.35, 0.06, -1),
    ("amihud_illiquidity_20", "amihud_20", 5.0, 0.5, -1),
]


def test_design_factor_set_is_complete() -> None:
    configured = {factor.name for factor in CONFIG.alpha.fixed_factors}
    assert configured == set(DESIGN_FACTOR_SIGNS) == set(FACTOR_FEATURE_COLUMNS)


@pytest.mark.parametrize(
    "factor,column,high,low,expected_sign",
    SIGN_CASES,
    ids=[case[0] for case in SIGN_CASES],
)
def test_factor_sign_moves_the_score(
    factor: str,
    column: str,
    high: float,
    low: float,
    expected_sign: int,
) -> None:
    dataset = make_dataset(
        [
            _stock("000001.SZ", **{column: high}),
            _stock("000002.SZ", **{column: low}),
        ]
    )
    model = FixedFactorModel(CONFIG)
    scores = _score(model, dataset)
    assert DESIGN_FACTOR_SIGNS[factor] == expected_sign
    # Only the tested factor is present, so the two stocks receive the extreme
    # percentiles 1.0 and 0.0 after the sign is applied.
    if expected_sign > 0:
        assert scores["000001.SZ"] == pytest.approx(1.0)
        assert scores["000002.SZ"] == pytest.approx(0.0)
        assert scores["000001.SZ"] > scores["000002.SZ"]
    else:
        assert scores["000001.SZ"] == pytest.approx(0.0)
        assert scores["000002.SZ"] == pytest.approx(1.0)
        assert scores["000001.SZ"] < scores["000002.SZ"]


def test_momentum_raises_while_risk_factors_lower_the_score() -> None:
    """One panel, all nine factors present, momentum winner scores highest."""
    winners = ("000001.SZ", "000002.SZ", "000003.SZ")
    rows = []
    for code in winners:
        values = {}
        for factor, column in FACTOR_FEATURE_COLUMNS.items():
            values[column] = 0.20 if DESIGN_FACTOR_SIGNS[factor] > 0 else 0.10
        rows.append(_stock(code, **values))
    losers = []
    for code in ("000004.SZ", "000005.SZ", "000006.SZ"):
        values = {}
        for factor, column in FACTOR_FEATURE_COLUMNS.items():
            # Worse on every factor: lower momentum, higher risk.
            values[column] = 0.10 if DESIGN_FACTOR_SIGNS[factor] > 0 else 0.20
        losers.append(_stock(code, **values))

    scores = _score(FixedFactorModel(CONFIG), make_dataset([*rows, *losers]))
    assert scores["000001.SZ"] > scores["000004.SZ"]
    assert scores["000003.SZ"] == scores["000001.SZ"]


# --------------------------------------------------------------------------- #
# Equal weights
# --------------------------------------------------------------------------- #
def _equal_weight_rows(win_factors: set[str]) -> list[dict]:
    codes = ("000001.SZ", "000002.SZ")
    rows = []
    for index, code in enumerate(codes):
        values = {}
        for factor, column in FACTOR_FEATURE_COLUMNS.items():
            wins = (index == 0) == (factor in win_factors)
            if DESIGN_FACTOR_SIGNS[factor] > 0:
                values[column] = 0.20 if wins else 0.10
            else:
                values[column] = 0.10 if wins else 0.20
        rows.append(_stock(code, **values))
    return rows


@pytest.mark.parametrize(
    "win_factors",
    [
        {"momentum_20", "momentum_60", "momentum_120", "return_5"},
        {"volatility_20", "max_drawdown_20", "amihud_illiquidity_20", "return_5"},
    ],
)
def test_factor_weights_are_equal(win_factors: set[str]) -> None:
    total = len(DESIGN_FACTOR_SIGNS)
    assert len(win_factors) == 4
    scores = _score(
        FixedFactorModel(CONFIG),
        make_dataset(_equal_weight_rows(win_factors)),
    )
    assert scores["000001.SZ"] == pytest.approx(4 / total)
    assert scores["000002.SZ"] == pytest.approx((total - 4) / total)


def test_factor_weights_diagnostic_is_uniform() -> None:
    weights = FixedFactorModel(CONFIG).factor_weights()
    assert weights.height == len(DESIGN_FACTOR_SIGNS)
    assert weights["weight"].to_list() == pytest.approx([1 / len(DESIGN_FACTOR_SIGNS)] * 9)
    assert weights["sign"].to_list() == [DESIGN_FACTOR_SIGNS[f] for f in weights["factor"]]
    assert weights["feature"].to_list() == [
        FACTOR_FEATURE_COLUMNS[f] for f in weights["factor"]
    ]


# --------------------------------------------------------------------------- #
# Missing values
# --------------------------------------------------------------------------- #
def test_missing_factor_values_are_excluded_not_zero_filled() -> None:
    dataset = make_dataset(
        [
            _stock("000001.SZ", ret_20=0.20),
            _stock("000002.SZ", ret_20=0.10, vol_20=0.10),
            _stock("000003.SZ", vol_20=0.30),
            _stock("000004.SZ"),
        ]
    )
    model = FixedFactorModel(CONFIG).fit(dataset)
    scored = model.score(dataset)
    assert scored.height == 4

    by_code = {
        row[COL_TS_CODE]: (row["raw_score"], row["score_percentile"])
        for row in scored.iter_rows(named=True)
    }
    # Only ret_20 is present: the momentum percentile is 1.0, not 1/9 (zero fill).
    assert by_code["000001.SZ"][0] == pytest.approx(1.0)
    # ret_20 percentile 0.0, vol_20 percentile 0.0 turned into a positive
    # risk-adjusted contribution of 1.0 by the negative sign -> mean 0.5.
    assert by_code["000002.SZ"][0] == pytest.approx(0.5)
    # Only a high volatility is present: score 0.0, never NaN or zero-filled.
    assert by_code["000003.SZ"][0] == pytest.approx(0.0)
    # A stock without any valid factor receives a null score and is retained.
    assert by_code["000004.SZ"] == (None, None)
    assert scored["score_percentile"].drop_nulls().len() == 3


def test_configured_signs_may_not_be_tuned() -> None:
    flipped = dataclasses.replace(
        CONFIG.alpha,
        fixed_factors=tuple(
            dataclasses.replace(factor, sign=-factor.sign)
            if factor.name == "momentum_20"
            else factor
            for factor in CONFIG.alpha.fixed_factors
        ),
    )
    with pytest.raises(ValueError, match="sign"):
        FixedFactorModel(flipped)


def test_model_id_is_the_versioned_factor_model() -> None:
    config: ExperimentConfig = CONFIG
    model = FixedFactorModel(config)
    assert model.model_id == FACTOR_MODEL_ID == "fixed_factor_v1"
    assert FixedFactorModel(config.alpha).model_id == model.model_id
