"""LightGBM alpha models: query groups, labels and deterministic scoring.

The tests pin the Stage 3 review focus (plan Task 2):

* the LambdaRank query group array equals the date-sorted row counts exactly,
  the validation group sizes follow the same rule, and a dataset whose declared
  group sizes disagree with the frame is rejected before LightGBM is called;
* LambdaRank trains on integer relevance labels in ``0..19`` while regression
  trains on the continuous executable VWAP return;
* scores become within-date percentiles in ``[0, 1]``, the best raw score maps
  to ``1.0``, ties are broken by ``ts_code``, every input key survives exactly
  once, and the output is sorted by ``(signal_date, ts_code)``;
* a fixed seed reproduces bit-identical scores and ``model_id`` is derived from
  the configuration, so an artifact can be traced back to its settings;
* scoring never reads ``forward_vwap_return``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import lightgbm

from cvar_portfolio.alpha import lambdarank as lambdarank_module
from cvar_portfolio.alpha import regression as regression_module
from cvar_portfolio.alpha.base import (
    COL_MODEL_ID,
    COL_RAW_SCORE,
    MODEL_SCORE_COLUMNS,
)
from cvar_portfolio.alpha.dataset import AlphaDataset
from cvar_portfolio.alpha.factors import FixedFactorModel
from cvar_portfolio.alpha.lambdarank import LambdaRankModel
from cvar_portfolio.alpha.regression import RegressionModel
from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_SCORE_PERCENTILE,
    COL_TS_CODE,
)
from cvar_portfolio.features.stock import REGIME_PROBABILITY_COLUMNS, STOCK_FEATURE_NAMES
from cvar_portfolio.paths import REPO_ROOT

CONFIG = load_config(REPO_ROOT / "configs" / "main.yaml")

FEATURES = ("ret_20", "ret_5", "vol_20", "amihud_20", *REGIME_PROBABILITY_COLUMNS)

#: Small enough to fit in milliseconds but still non-degenerate.
PARAMS = {
    "num_leaves": 3,
    "learning_rate": 0.1,
    "min_child_samples": 2,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "lambda_l2": 0.0,
}

BASE_DATE = dt.date(2021, 1, 8)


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


DEFAULTS: dict = {
    "entry_date": BASE_DATE + dt.timedelta(days=3),
    "exit_date": BASE_DATE + dt.timedelta(days=7),
    COL_FORWARD_VWAP_RETURN: 0.01,
    COL_RELEVANCE_20: 0,
    **{name: 0.2 for name in REGIME_PROBABILITY_COLUMNS},
}


def dataset_from_frame(
    frame: pl.DataFrame, feature_names: tuple[str, ...] = FEATURES
) -> AlphaDataset:
    frame = frame.sort([COL_SIGNAL_DATE, COL_TS_CODE])
    rle = frame[COL_SIGNAL_DATE].rle()
    dates = tuple(rle.struct.field("value").to_list())
    sizes = tuple(int(value) for value in rle.struct.field("len").to_list())
    return AlphaDataset(
        frame=frame,
        feature_names=feature_names,
        group_sizes=sizes,
        group_dates=dates,
        dataset_version="test",
    )


def make_dataset(rows: list[dict], feature_names: tuple[str, ...] = FEATURES) -> AlphaDataset:
    full_rows = []
    for row in rows:
        record = {name: None for name in _schema()}
        record.update(DEFAULTS)
        record.update(row)
        full_rows.append(record)
    frame = pl.DataFrame(full_rows, schema=_schema(), orient="row")
    return dataset_from_frame(frame, feature_names)


def _relevance(values: np.ndarray) -> np.ndarray:
    n = len(values)
    if n == 1:
        return np.zeros(1, dtype=np.int64)
    order = np.argsort(np.argsort(values))
    return np.rint(order / (n - 1) * (CONFIG.alpha.label_bins - 1)).astype(np.int64)


def synthetic_dataset(
    *, n_dates: int = 4, n_codes: int = 6, seed: int = 0
) -> AlphaDataset:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for day in range(n_dates):
        date = BASE_DATE + dt.timedelta(days=7 * day)
        forward = rng.normal(scale=0.03, size=n_codes)
        relevance = _relevance(forward)
        for index in range(n_codes):
            rows.append(
                {
                    COL_SIGNAL_DATE: date,
                    COL_TS_CODE: f"{600000 + index:06d}.SH",
                    "entry_date": date + dt.timedelta(days=3),
                    "exit_date": date + dt.timedelta(days=7),
                    COL_FORWARD_VWAP_RETURN: float(forward[index]),
                    COL_RELEVANCE_20: int(relevance[index]),
                    "ret_20": float(rng.normal()),
                    "ret_5": float(rng.normal()),
                    "vol_20": float(abs(rng.normal()) + 0.05),
                    "amihud_20": float(abs(rng.normal()) + 0.05),
                    "p_low": float(rng.uniform(0.0, 0.4)),
                    "p_normal": float(rng.uniform(0.2, 0.5)),
                    "p_stress": float(rng.uniform(0.1, 0.4)),
                }
            )
    return make_dataset(rows)


def _group_counts(dataset: AlphaDataset) -> list[int]:
    return (
        dataset.frame.group_by(COL_SIGNAL_DATE)
        .len()
        .sort(COL_SIGNAL_DATE)["len"]
        .to_list()
    )


# --------------------------------------------------------------------------- #
# LightGBM spies
# --------------------------------------------------------------------------- #
def install_ranker_spy(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    class RankerSpy:
        def __init__(self, **kwargs):
            self._inner = lightgbm.LGBMRanker(**kwargs)
            calls.append({"init": kwargs})

        def fit(self, X, y, **kwargs):
            calls.append({"X": np.array(X), "y": np.array(y), **kwargs})
            return self._inner.fit(X, y, **kwargs)

        def predict(self, X, **kwargs):
            return self._inner.predict(X, **kwargs)

        @property
        def booster_(self):
            return self._inner.booster_

        @property
        def best_iteration_(self):
            return self._inner.best_iteration_

        @property
        def feature_importances_(self):
            return self._inner.feature_importances_

    monkeypatch.setattr(lambdarank_module, "LGBMRanker", RankerSpy)
    return calls


def install_regressor_spy(monkeypatch) -> list[dict]:
    calls: list[dict] = []

    class RegressorSpy:
        def __init__(self, **kwargs):
            self._inner = lightgbm.LGBMRegressor(**kwargs)
            calls.append({"init": kwargs})

        def fit(self, X, y, **kwargs):
            calls.append({"X": np.array(X), "y": np.array(y), **kwargs})
            return self._inner.fit(X, y, **kwargs)

        def predict(self, X, **kwargs):
            return self._inner.predict(X, **kwargs)

        @property
        def booster_(self):
            return self._inner.booster_

        @property
        def best_iteration_(self):
            return self._inner.best_iteration_

        @property
        def feature_importances_(self):
            return self._inner.feature_importances_

    monkeypatch.setattr(regression_module, "LGBMRegressor", RegressorSpy)
    return calls


# --------------------------------------------------------------------------- #
# Query groups and targets
# --------------------------------------------------------------------------- #
def test_lambdarank_uses_date_sorted_groups(monkeypatch) -> None:
    train = synthetic_dataset(seed=1)
    validation = synthetic_dataset(seed=2)
    calls = install_ranker_spy(monkeypatch)

    LambdaRankModel(CONFIG, params=PARAMS).fit(train, validation=validation)

    fit_call = calls[-1]
    expected = _group_counts(train)
    expected_validation = _group_counts(validation)
    assert list(fit_call["group"]) == expected
    assert sum(fit_call["group"]) == train.frame.height
    assert [list(group) for group in fit_call["eval_group"]] == [
        expected,
        expected_validation,
    ]
    assert tuple(fit_call["eval_at"]) == (50,)


def test_lambdarank_labels_are_integer_relevance(monkeypatch) -> None:
    dataset = synthetic_dataset(seed=3)
    calls = install_ranker_spy(monkeypatch)

    LambdaRankModel(CONFIG, params=PARAMS).fit(dataset)

    y = calls[-1]["y"]
    assert np.issubdtype(y.dtype, np.integer)
    assert int(y.min()) >= CONFIG.alpha.label_range[0]
    assert int(y.max()) <= CONFIG.alpha.label_range[1]
    assert list(y) == dataset.frame[COL_RELEVANCE_20].to_list()


def test_lambdarank_rejects_misaligned_group_sizes(monkeypatch) -> None:
    dataset = synthetic_dataset(seed=4)
    calls = install_ranker_spy(monkeypatch)
    lying = SimpleNamespace(
        frame=dataset.frame,
        feature_names=dataset.feature_names,
        group_sizes=(dataset.frame.height,),
        group_dates=dataset.group_dates,
    )

    with pytest.raises(ValueError, match="group"):
        LambdaRankModel(CONFIG, params=PARAMS).fit(lying)

    assert calls == []


def test_lambdarank_rejects_wrong_group_dates(monkeypatch) -> None:
    dataset = synthetic_dataset(seed=5)
    calls = install_ranker_spy(monkeypatch)
    shifted = tuple(date - dt.timedelta(days=1) for date in dataset.group_dates)
    lying = SimpleNamespace(
        frame=dataset.frame,
        feature_names=dataset.feature_names,
        group_sizes=dataset.group_sizes,
        group_dates=shifted,
    )

    with pytest.raises(ValueError, match="group"):
        LambdaRankModel(CONFIG, params=PARAMS).fit(lying)

    assert calls == []


def test_regression_predicts_continuous_returns(monkeypatch) -> None:
    dataset = synthetic_dataset(seed=6)
    calls = install_regressor_spy(monkeypatch)

    RegressionModel(CONFIG, params=PARAMS).fit(dataset)

    fit_call = calls[-1]
    y = fit_call["y"]
    assert "group" not in fit_call
    assert np.issubdtype(y.dtype, np.floating)
    assert np.allclose(y, dataset.frame[COL_FORWARD_VWAP_RETURN].to_numpy())
    assert not np.allclose(y, dataset.frame[COL_RELEVANCE_20].to_numpy())


def test_regression_early_stopping_uses_validation(monkeypatch) -> None:
    train = synthetic_dataset(seed=7)
    validation = synthetic_dataset(seed=8)
    calls = install_regressor_spy(monkeypatch)

    RegressionModel(CONFIG, params=PARAMS).fit(train, validation=validation)

    assert calls[-1]["eval_X"][1].shape[0] == validation.frame.height


# --------------------------------------------------------------------------- #
# Percentile transform
# --------------------------------------------------------------------------- #
def _factor_dataset(values: list[tuple[str, float]]) -> AlphaDataset:
    rows = []
    for code, ret_20 in values:
        rows.append({COL_SIGNAL_DATE: BASE_DATE, COL_TS_CODE: code, "ret_20": ret_20})
    return make_dataset(rows)


def test_percentile_is_bounded_and_best_score_is_one() -> None:
    dataset = _factor_dataset(
        [("000001.SZ", 0.30), ("000002.SZ", 0.20), ("000003.SZ", 0.10)]
    )
    scored = FixedFactorModel(CONFIG).fit(dataset).score(dataset)
    by_code = {
        row[COL_TS_CODE]: (row[COL_RAW_SCORE], row[COL_SCORE_PERCENTILE])
        for row in scored.iter_rows(named=True)
    }
    assert by_code["000001.SZ"] == (pytest.approx(1.0), pytest.approx(1.0))
    assert by_code["000002.SZ"] == (pytest.approx(0.5), pytest.approx(0.5))
    assert by_code["000003.SZ"] == (pytest.approx(0.0), pytest.approx(0.0))
    percentiles = scored[COL_SCORE_PERCENTILE]
    assert percentiles.min() is not None and percentiles.min() >= 0.0
    assert percentiles.max() is not None and percentiles.max() <= 1.0


def test_percentile_ties_break_by_ts_code() -> None:
    dataset = _factor_dataset(
        [("000002.SZ", 0.10), ("000001.SZ", 0.10), ("000003.SZ", 0.10)]
    )
    scored = FixedFactorModel(CONFIG).fit(dataset).score(dataset)
    by_code = {
        row[COL_TS_CODE]: row[COL_SCORE_PERCENTILE]
        for row in scored.iter_rows(named=True)
    }
    # Identical raw scores: ascending ts_code is the worst-to-best tie order.
    assert by_code["000001.SZ"] == pytest.approx(0.0)
    assert by_code["000002.SZ"] == pytest.approx(0.5)
    assert by_code["000003.SZ"] == pytest.approx(1.0)

    repeated = FixedFactorModel(CONFIG).fit(dataset).score(dataset)
    assert_frame_equal(scored, repeated)


# --------------------------------------------------------------------------- #
# Determinism, ids and output contract
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("factory", [LambdaRankModel, RegressionModel])
def test_same_seed_is_bit_identical(factory) -> None:
    dataset = synthetic_dataset(seed=9)
    first = factory(CONFIG, params=PARAMS).fit(dataset).score(dataset)
    second = factory(CONFIG, params=PARAMS).fit(dataset).score(dataset)
    assert_frame_equal(first, second)


def test_model_id_is_stable_and_configuration_derived() -> None:
    ranker = LambdaRankModel(CONFIG, params=PARAMS)
    assert ranker.model_id == LambdaRankModel(CONFIG, params=PARAMS).model_id
    assert ranker.model_id.startswith("lambdarank_")
    assert len(ranker.model_id) == len("lambdarank_") + 8

    other = LambdaRankModel(CONFIG, params={**PARAMS, "num_leaves": 4})
    assert other.model_id != ranker.model_id

    regressor = RegressionModel(CONFIG, params=PARAMS)
    assert regressor.model_id.startswith("regression_")
    assert regressor.model_id != ranker.model_id

    dataset = synthetic_dataset(seed=10)
    assert ranker.fit(dataset).model_id == ranker.model_id
    assert regressor.fit(dataset).model_id == regressor.model_id


def test_different_seed_is_still_deterministic() -> None:
    dataset = synthetic_dataset(seed=11)
    reseeded = dataclasses.replace(
        CONFIG,
        alpha=dataclasses.replace(
            CONFIG.alpha,
            lambdarank=dataclasses.replace(
                CONFIG.alpha.lambdarank, random_state=17
            ),
            regression=dataclasses.replace(
                CONFIG.alpha.regression, random_state=17
            ),
        ),
    )
    assert reseeded.alpha.lambdarank.random_state == 17
    first = LambdaRankModel(reseeded, params=PARAMS).fit(dataset).score(dataset)
    second = LambdaRankModel(reseeded, params=PARAMS).fit(dataset).score(dataset)
    assert_frame_equal(first, second)
    assert LambdaRankModel(reseeded, params=PARAMS).model_id != (
        LambdaRankModel(CONFIG, params=PARAMS).model_id
    )


@pytest.mark.parametrize("factory", [LambdaRankModel, RegressionModel])
def test_score_keeps_every_key_exactly_once_and_sorted(factory) -> None:
    dataset = synthetic_dataset(seed=12)
    scored = factory(CONFIG, params=PARAMS).fit(dataset).score(dataset)

    assert scored.columns == list(MODEL_SCORE_COLUMNS)
    assert scored.height == dataset.frame.height
    keys = scored.select(COL_SIGNAL_DATE, COL_TS_CODE)
    assert_frame_equal(keys, dataset.frame.select(COL_SIGNAL_DATE, COL_TS_CODE))
    assert not keys.is_duplicated().any()
    assert scored[COL_MODEL_ID].n_unique() == 1
    assert scored[COL_RAW_SCORE].null_count() == 0
    percentiles = scored[COL_SCORE_PERCENTILE]
    assert ((percentiles >= 0.0) & (percentiles <= 1.0)).all()
    # The best raw score inside each date receives the maximum percentile.
    for (date,), group in scored.group_by([COL_SIGNAL_DATE], maintain_order=True):
        best = group.sort(COL_RAW_SCORE, descending=True).row(0, named=True)
        assert best[COL_SCORE_PERCENTILE] == pytest.approx(1.0)


@pytest.mark.parametrize("factory", [FixedFactorModel, RegressionModel])
def test_scoring_ignores_the_forward_return(factory) -> None:
    dataset = synthetic_dataset(seed=13)
    model = factory(CONFIG) if factory is FixedFactorModel else factory(CONFIG, params=PARAMS)
    model.fit(dataset)
    baseline = model.score(dataset)

    tampered = dataset_from_frame(
        dataset.frame.with_columns(
            (pl.col(COL_FORWARD_VWAP_RETURN) * -1234.0 + 99.0).alias(
                COL_FORWARD_VWAP_RETURN
            )
        )
    )
    assert_frame_equal(baseline, model.score(tampered))


@pytest.mark.parametrize("factory", [LambdaRankModel, RegressionModel])
def test_scoring_before_fit_raises(factory) -> None:
    dataset = synthetic_dataset(seed=14)
    with pytest.raises(RuntimeError, match="fit"):
        factory(CONFIG, params=PARAMS).score(dataset)


def test_feature_importance_and_best_iteration_are_exposed() -> None:
    dataset = synthetic_dataset(seed=15)
    model = LambdaRankModel(CONFIG, params=PARAMS).fit(dataset)
    importance = model.feature_importance()
    assert importance.columns == ["feature", "gain", "split"]
    assert importance["feature"].to_list() == list(FEATURES)
    assert importance["gain"].sum() > 0.0
    assert isinstance(model.best_iteration, int)


def test_regression_exposes_feature_importance() -> None:
    dataset = synthetic_dataset(seed=16)
    model = RegressionModel(CONFIG, params=PARAMS).fit(dataset)
    importance = model.feature_importance()
    assert importance["feature"].to_list() == list(FEATURES)
    assert isinstance(model.best_iteration, int)


def test_models_satisfy_the_alpha_protocol() -> None:
    from cvar_portfolio.alpha.base import AlphaModel

    dataset = synthetic_dataset(seed=17)
    for model in (
        FixedFactorModel(CONFIG),
        LambdaRankModel(CONFIG, params=PARAMS),
        RegressionModel(CONFIG, params=PARAMS),
    ):
        assert isinstance(model, AlphaModel)
        assert isinstance(model.fit(dataset), AlphaModel)
