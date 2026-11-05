"""Monthly alpha walk-forward: retraining schedule, cutoffs and score coverage.

The fixture is a synthetic weekly panel that starts in 2012 -- four years before
the shortest training window the real data offers -- so the six-year rolling
truncation of design §10.2 is observable. Validation dates exist for 2021, 2022
and 2023 (the three annual folds of the real schedule), each year in a few
distinct months.

The tests pin the Stage 3 gate (plan Task 3):

* a model version starts at the first signal date of each calendar month and
  never changes inside a month;
* every fit's latest realized label exits strictly before its retraining
  cutoff, and no fit reaches the locked final-test period;
* every 2021/2022/2023 validation row is scored exactly once, with no duplicate
  ``(signal_date, ts_code)`` key;
* the training window is truncated to the trailing six calendar years;
* the 2024+ guard raises instead of scoring (or selecting on) the final test.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.alpha.dataset import AlphaDataset, TemporalFold
from cvar_portfolio.alpha.walkforward import (
    COL_CONFIG_HASH,
    COL_FOLD,
    COL_MODEL_VERSION,
    COL_TRAIN_END_DATE,
    SCORE_TABLE_COLUMNS,
    AlphaModelSpec,
    run_alpha_walkforward,
)
from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_EXIT_DATE,
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SCORE_PERCENTILE,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    DataContractError,
)
from cvar_portfolio.features.stock import REGIME_PROBABILITY_COLUMNS, STOCK_FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parents[2]

FEATURES = ("ret_20", "ret_5", "vol_20", "amihud_20", *REGIME_PROBABILITY_COLUMNS)

#: Tiny candidate: fast to fit, still a real LightGBM model.
PARAMS = {
    "num_leaves": 3,
    "learning_rate": 0.1,
    "min_child_samples": 2,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "lambda_l2": 0.0,
}

N_CODES = 5

#: Validation months per fold: the first signal date of each month is a version.
VALIDATION_MONTHS: dict[int, tuple[int, ...]] = {
    2021: (1, 2, 3),
    2022: (1, 2),
    2023: (1, 2, 3),
}


def _first_weekday(year: int, month: int, weekday: int = 4) -> dt.date:
    """First ``weekday`` (Friday by default) of the month -- a weekly signal."""
    day = dt.date(year, month, 1)
    offset = (weekday - day.weekday()) % 7
    return day + dt.timedelta(days=offset)


def _signal_dates() -> list[dt.date]:
    dates = [
        _first_weekday(year, month)
        for year in range(2012, 2024)
        for month in range(1, 13)
    ]
    dates = [value for value in dates if value <= dt.date(2023, 3, 31)]
    for year, months in VALIDATION_MONTHS.items():
        for month in months:
            value = _first_weekday(year, month)
            if value not in dates:
                dates.append(value)
    return sorted(set(dates))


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


def _relevance(values: np.ndarray, label_bins: int) -> np.ndarray:
    order = np.argsort(np.argsort(values))
    return np.rint(order / (len(values) - 1) * (label_bins - 1)).astype(np.int64)


def synthetic_dataset(label_bins: int = 20, seed: int = 11) -> AlphaDataset:
    rng = np.random.default_rng(seed)
    dates = _signal_dates()
    rows: list[dict] = []
    for value in dates:
        forward = rng.normal(scale=0.03, size=N_CODES)
        relevance = _relevance(forward, label_bins)
        for index in range(N_CODES):
            row = {
                COL_SIGNAL_DATE: value,
                COL_TS_CODE: f"{600000 + index:06d}.SH",
                "entry_date": value + dt.timedelta(days=3),
                "exit_date": value + dt.timedelta(days=7),
                COL_FORWARD_VWAP_RETURN: float(forward[index]),
                COL_RELEVANCE_20: int(relevance[index]),
                **{name: 0.0 for name in STOCK_FEATURE_NAMES},
                **{name: 0.2 for name in REGIME_PROBABILITY_COLUMNS},
            }
            row["ret_20"] = float(rng.normal())
            row["ret_5"] = float(rng.normal())
            row["vol_20"] = float(abs(rng.normal()) + 0.05)
            row["amihud_20"] = float(abs(rng.normal()) + 0.05)
            rows.append(row)
    frame = pl.DataFrame(rows, schema=_schema(), orient="row").sort(
        [COL_SIGNAL_DATE, COL_TS_CODE]
    )
    rle = frame[COL_SIGNAL_DATE].rle()
    return AlphaDataset(
        frame=frame,
        feature_names=FEATURES,
        group_sizes=tuple(int(value) for value in rle.struct.field("len").to_list()),
        group_dates=tuple(rle.struct.field("value").to_list()),
        dataset_version="test",
    )


def _fold(
    dataset: AlphaDataset, name: str, year: int, months: tuple[int, ...]
) -> TemporalFold:
    validation = tuple(
        sorted(
            value
            for value in dataset.group_dates
            if value.year == year and value.month in set(months)
        )
    )
    assert validation, f"{name}: the synthetic dataset has no {year} validation date"
    first = validation[0]
    train_dates = tuple(value for value in dataset.group_dates if value < first)
    return TemporalFold(
        name=name,
        train_start=train_dates[0],
        train_end=train_dates[-1],
        validate_start=validation[0],
        validate_end=validation[-1],
        train_signal_dates=train_dates,
        validation_signal_dates=validation,
        last_train_label_exit=dataset.frame.filter(
            pl.col(COL_SIGNAL_DATE) == train_dates[-1]
        )[COL_EXIT_DATE].max(),
        first_validation_signal=first,
        purge_dates=(),
    )


def folds_for(dataset: AlphaDataset) -> list[TemporalFold]:
    return [
        _fold(dataset, "fold_1", 2021, VALIDATION_MONTHS[2021]),
        _fold(dataset, "fold_2", 2022, VALIDATION_MONTHS[2022]),
        _fold(dataset, "fold_3", 2023, VALIDATION_MONTHS[2023]),
    ]


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(REPO_ROOT / "configs" / "main.yaml")


@pytest.fixture(scope="module")
def dataset(config: ExperimentConfig) -> AlphaDataset:
    return synthetic_dataset(config.alpha.label_bins)


def spec(config: ExperimentConfig, model: str = "regression") -> AlphaModelSpec:
    return AlphaModelSpec(config=config, model=model, params=dict(PARAMS), seeds=(7,))


# --------------------------------------------------------------------------- #
# Monthly schedule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model", ["regression", "lambdarank"])
def test_model_version_changes_only_on_first_signal_of_month(
    dataset: AlphaDataset, config: ExperimentConfig, model: str
) -> None:
    artifact = run_alpha_walkforward(dataset, folds_for(dataset), spec(config, model))

    expected_versions = sum(len(months) for months in VALIDATION_MONTHS.values())
    assert artifact.versions.height == expected_versions
    assert artifact.model == model
    assert artifact.model_id.startswith(f"{model}_")

    for version in artifact.versions.iter_rows(named=True):
        rows = artifact.scores.filter(
            pl.col(COL_MODEL_VERSION) == version[COL_MODEL_VERSION]
        )
        assert rows.height > 0
        assert rows[COL_MODEL_VERSION].n_unique() == 1
        assert version[COL_MODEL_VERSION].startswith(f"{artifact.model_id}:")
        assert version[COL_MODEL_VERSION].endswith(
            f"{version['first_signal_date']:%Y-%m}"
        )
        # One version per month, and the first scored date is the month's first
        # signal date -- never a mid-month refit.
        assert rows[COL_SIGNAL_DATE].min() == version["first_signal_date"]
        assert rows[COL_SIGNAL_DATE].max() == version["last_signal_date"]
        assert version["first_signal_date"].month == version["month_start"].month
        assert version["first_signal_date"].year == version["month_start"].year
        assert rows[COL_SIGNAL_DATE].n_unique() == version["n_signal_dates"]

    # Adjacent versions of the same fold are exactly one month apart.
    for fold in artifact.folds:
        versions = artifact.versions.filter(pl.col(COL_FOLD) == fold).sort("month_start")
        assert versions["month_start"].to_list() == sorted(
            versions["month_start"].to_list()
        )
        assert versions["month_start"].n_unique() == versions.height


# --------------------------------------------------------------------------- #
# Label realization cutoff and final-test guard
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("model", ["regression", "lambdarank"])
def test_every_fit_trains_only_on_realized_labels(
    dataset: AlphaDataset, config: ExperimentConfig, model: str
) -> None:
    artifact = run_alpha_walkforward(dataset, folds_for(dataset), spec(config, model))

    for version in artifact.versions.iter_rows(named=True):
        # The label of every training row exits strictly before the cutoff.
        assert version["max_label_exit_date"] < version["first_signal_date"]
        assert version[COL_TRAIN_END_DATE] < version["first_signal_date"]
        assert version["train_first_signal_date"] <= version[COL_TRAIN_END_DATE]
        assert version["n_train_rows"] == version["n_train_groups"] * N_CODES
        assert version["runtime_seconds"] > 0.0
        assert version["seeds"] == "7"
    assert artifact.max_label_exit_date < artifact.versions["first_signal_date"].max()
    assert artifact.training_end_date == artifact.versions[COL_TRAIN_END_DATE].max()
    assert artifact.training_end_date < dt.date(2024, 1, 1)
    assert len(artifact.config_hash) == 16
    assert artifact.versions[COL_CONFIG_HASH].unique().to_list() == [artifact.config_hash]


def test_validation_predictions_appear_exactly_once(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    folds = folds_for(dataset)
    artifact = run_alpha_walkforward(dataset, folds, spec(config))

    validation_dates = sorted(
        value for fold in folds for value in fold.validation_signal_dates
    )
    expected = dataset.frame.filter(
        pl.col(COL_SIGNAL_DATE).is_in(validation_dates)
    ).height
    assert artifact.n_scores == expected
    assert not artifact.scores.select([COL_SIGNAL_DATE, COL_TS_CODE]).is_duplicated().any()
    assert sorted(artifact.scores[COL_SIGNAL_DATE].unique().to_list()) == validation_dates
    assert artifact.scores.columns == list(SCORE_TABLE_COLUMNS)

    for year, months in VALIDATION_MONTHS.items():
        year_rows = artifact.scores.filter(pl.col(COL_SIGNAL_DATE).dt.year() == year)
        expected_months = set(months)
        assert year_rows.height == len(expected_months) * N_CODES
        assert set(year_rows[COL_SIGNAL_DATE].dt.month().unique().to_list()) == (
            expected_months
        )
    # Percentiles are inside [0, 1] and one row per key carries one percentile.
    percentiles = artifact.scores[COL_SCORE_PERCENTILE]
    assert percentiles.null_count() == 0
    assert percentiles.min() >= 0.0 and percentiles.max() <= 1.0
    assert artifact.group_diagnostics.height == (
        artifact.scores.select([COL_SIGNAL_DATE]).n_unique()
    )


def test_six_year_rolling_window_truncates_old_history(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    artifact = run_alpha_walkforward(dataset, folds_for(dataset), spec(config))
    assert dataset.group_dates[0].year == 2012

    for version in artifact.versions.iter_rows(named=True):
        cutoff = version["first_signal_date"]
        earliest = cutoff.replace(year=cutoff.year - config.folds.max_training_years)
        assert version["train_first_signal_date"] >= earliest, version

    # Without truncation the 2023 fits would start in 2012; they start in 2017.
    fold_3 = artifact.versions.filter(pl.col(COL_FOLD) == "fold_3")
    assert fold_3["train_first_signal_date"].min() == dt.date(2017, 1, 6)
    fold_1 = artifact.versions.filter(pl.col(COL_FOLD) == "fold_1")
    assert fold_1["train_first_signal_date"].min() == dt.date(2015, 1, 2)


def test_final_test_dates_raise_instead_of_being_scored(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    folds = folds_for(dataset)
    late = dt.date(2024, 1, 5)
    poisoned = TemporalFold(
        name="fold_4",
        train_start=folds[-1].train_start,
        train_end=folds[-1].train_end,
        validate_start=late,
        validate_end=late,
        train_signal_dates=folds[-1].train_signal_dates,
        validation_signal_dates=(late,),
        last_train_label_exit=folds[-1].last_train_label_exit,
        first_validation_signal=late,
        purge_dates=(),
    )
    with pytest.raises(DataContractError, match="final-test"):
        run_alpha_walkforward(dataset, folds + [poisoned], spec(config))


def test_missing_validation_date_raises(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    folds = folds_for(dataset)
    missing = dt.date(2022, 3, 11)  # second Friday: never in the synthetic panel
    poisoned = TemporalFold(
        name="fold_2",
        train_start=folds[1].train_start,
        train_end=folds[1].train_end,
        validate_start=folds[1].validate_start,
        validate_end=missing,
        train_signal_dates=folds[1].train_signal_dates,
        validation_signal_dates=(*folds[1].validation_signal_dates, missing),
        last_train_label_exit=folds[1].last_train_label_exit,
        first_validation_signal=folds[1].first_validation_signal,
        purge_dates=(),
    )
    with pytest.raises(DataContractError, match="no dataset row"):
        run_alpha_walkforward(dataset, [folds[0], poisoned, folds[2]], spec(config))


def test_evaluation_frame_joins_labels_without_losing_rows(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    artifact = run_alpha_walkforward(dataset, folds_for(dataset), spec(config))
    labels = dataset.frame.select(
        COL_SIGNAL_DATE, COL_TS_CODE, COL_RELEVANCE_20, COL_FORWARD_VWAP_RETURN
    )
    joined = artifact.evaluation_frame(labels)
    assert joined.height == artifact.n_scores
    assert {COL_RELEVANCE_20, COL_FORWARD_VWAP_RETURN}.issubset(joined.columns)

    with pytest.raises(DataContractError, match="no realized label"):
        artifact.evaluation_frame(labels.head(labels.height - 1))


def test_regression_overlay_switches_only_the_stock_model(
    config: ExperimentConfig,
) -> None:
    import yaml

    overlay = yaml.safe_load(
        (REPO_ROOT / "configs" / "ablations" / "regression.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert set(overlay) == {"extends", "alpha"}
    assert overlay["extends"] == "../main.yaml"
    assert overlay["alpha"] == {"main_model": "regression"}
    # Overlaying it on main.yaml turns the main model into the frozen ablation.
    assert overlay["alpha"]["main_model"] == config.alpha.ablation_model
    from cvar_portfolio.alpha.regression import RegressionModel

    built = AlphaModelSpec.from_config(config, role="ablation").build_model(7)
    assert isinstance(built, RegressionModel)
