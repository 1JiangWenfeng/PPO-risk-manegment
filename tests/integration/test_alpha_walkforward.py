"""Monthly alpha walk-forward: retraining schedule, cutoffs and score coverage.

The fixture is a synthetic weekly panel that starts in 2012 -- four years before
the shortest training window the real data offers -- so the six-year rolling
truncation of design §10.2 is observable. Validation dates exist for 2021, 2022
and 2023 (the three annual folds of the real schedule), each year in a few
distinct months. Every first Friday of the locked final-test window
(2024-01-01..2026-09-30) is present too, so the final-test scoring path of
:func:`run_alpha_final_test` is exercised on a complete window; 2024-03 also
carries its third Friday, so one final-test month scores two signal dates and a
cutoff taken from the month's last date is distinguishable from its first.

The tests pin the Stage 3 gate (plan Task 3):

* a model version starts at the first signal date of each calendar month and
  never changes inside a month;
* every fit's latest realized label exits strictly before its retraining
  cutoff, and no fit reaches the locked final-test period;
* every 2021/2022/2023 validation row is scored exactly once, with no duplicate
  ``(signal_date, ts_code)`` key;
* the training window is truncated to the trailing six calendar years;
* the 2024+ guard raises instead of scoring (or selecting on) the final test;
* :func:`run_alpha_final_test` refuses to run without ``allow_final_test``,
  refuses any window other than the locked one, retrains monthly inside it
  without looking at an unrealized label, and reproduces its own output -- its
  fixture params sub-sample rows and features, so the seed is load-bearing.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.alpha.dataset import AlphaDataset, TemporalFold
from cvar_portfolio.alpha import walkforward
from cvar_portfolio.alpha.base import COL_RAW_SCORE
from cvar_portfolio.alpha.walkforward import (
    COL_CONFIG_HASH,
    COL_FOLD,
    COL_MODEL_VERSION,
    COL_TRAIN_END_DATE,
    FINAL_TEST_FOLD,
    SCORE_TABLE_COLUMNS,
    VERSION_COLUMNS,
    AlphaModelSpec,
    run_alpha_final_test,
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

#: Tiny candidate: fast to fit, still a real LightGBM model. Every stochastic
#: sub-sampling switch is off, so a fit is fully determined by its data.
PARAMS = {
    "num_leaves": 3,
    "learning_rate": 0.1,
    "min_child_samples": 2,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
    "lambda_l2": 0.0,
}

#: Final-test candidate: tiny as well, but it *consumes* randomness (row and
#: feature sub-sampling), so ``params["random_state"]`` -- the seed the
#: coordinator stamps in -- is load-bearing. Without one of these switches a
#: fit ignores its seed and the reproducibility test could not fail. The shapes
#: follow the frozen grid of ``configs/main.yaml``
#: (``feature_fraction``/``bagging_fraction`` < 1, ``bagging_freq`` >= 1).
FINAL_TEST_PARAMS = {
    "num_leaves": 3,
    "learning_rate": 0.1,
    "min_child_samples": 2,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 1,
    "lambda_l2": 0.0,
}

N_CODES = 5

#: Validation months per fold: the first signal date of each month is a version.
VALIDATION_MONTHS: dict[int, tuple[int, ...]] = {
    2021: (1, 2, 3),
    2022: (1, 2),
    2023: (1, 2, 3),
}

#: One final-test month carries a *second* signal date (its third Friday). The
#: real panel scores several signal dates per month, so a month whose first and
#: last scoring dates coincide would let a ``dates[-1]`` cutoff pass the
#: label-realization test: the version would train on the first date's label,
#: which is realized after that first prediction. Scoring this month twice makes
#: the two cutoffs distinguishable, so the test can see the leak.
FINAL_TEST_DOUBLE_MONTH = (2024, 3)


def _first_weekday(year: int, month: int, weekday: int = 4) -> dt.date:
    """First ``weekday`` (Friday by default) of the month -- a weekly signal."""
    day = dt.date(year, month, 1)
    offset = (weekday - day.weekday()) % 7
    return day + dt.timedelta(days=offset)


def _signal_dates(*, include_final_test: bool = False) -> list[dt.date]:
    # The locked final-test window is 2024-01-01..2026-09-30; its first Fridays
    # are the only dates the final-test entry point may score. They are added
    # only to the panel built for the final-test tests, so the validation
    # fixture (and every assertion built on its last rows) is unchanged.
    dates = [
        _first_weekday(year, month)
        for year in range(2012, 2027)
        for month in range(1, 13)
    ]
    dates = [
        value
        for value in dates
        if value <= dt.date(2023, 3, 31)
        or (
            include_final_test
            and dt.date(2024, 1, 1) <= value <= dt.date(2026, 9, 30)
        )
    ]
    if include_final_test:
        year, month = FINAL_TEST_DOUBLE_MONTH
        second = _first_weekday(year, month) + dt.timedelta(days=14)
        assert dt.date(2024, 1, 1) <= second <= dt.date(2026, 9, 30)
        dates.append(second)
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


def synthetic_dataset(
    label_bins: int = 20, seed: int = 11, *, include_final_test: bool = False
) -> AlphaDataset:
    rng = np.random.default_rng(seed)
    dates = _signal_dates(include_final_test=include_final_test)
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


def spec(
    config: ExperimentConfig,
    model: str = "regression",
    *,
    params: dict[str, float | int] | None = None,
    seeds: tuple[int, ...] = (7,),
) -> AlphaModelSpec:
    return AlphaModelSpec(
        config=config,
        model=model,
        params=dict(PARAMS if params is None else params),
        seeds=seeds,
    )


@pytest.fixture(scope="module")
def final_test_dataset(config: ExperimentConfig) -> AlphaDataset:
    """Panel that also covers the locked final-test window."""
    return synthetic_dataset(
        config.alpha.label_bins, include_final_test=True
    )


@pytest.fixture(scope="module")
def final_test_spec(config: ExperimentConfig) -> AlphaModelSpec:
    """The final-test candidate: a seed-sensitive LightGBM parameter set."""
    return spec(config, params=FINAL_TEST_PARAMS)


@pytest.fixture(scope="module")
def final_artifact(
    final_test_dataset: AlphaDataset, final_test_spec: AlphaModelSpec
) -> "walkforward.ScoreArtifact":
    return run_alpha_final_test(
        final_test_dataset,
        final_test_spec,
        start=final_test_spec.config.folds.final_test_start,
        end=final_test_spec.config.folds.final_test_end,
        allow_final_test=True,
    )


def _final_test_window(config: ExperimentConfig) -> dict[str, dt.date]:
    return {
        "start": config.folds.final_test_start,
        "end": config.folds.final_test_end,
    }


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
# Determinism of the serialised tables
# --------------------------------------------------------------------------- #
def test_two_walkforward_runs_produce_identical_version_frames(
    dataset: AlphaDataset, config: ExperimentConfig
) -> None:
    """``score_versions.parquet`` is a hashed artifact shared between runs.

    It is a declared alpha output, so its bytes are hashed into every run
    manifest, and the stage directory is shared by every run whose stage key
    matches. A wall-clock column would make two identical fresh runs differ and
    a ``--no-resume`` rerun would rewrite the bytes under a sibling run's
    recorded hash. The version table must therefore be content-only.
    """
    folds = folds_for(dataset)
    first = run_alpha_walkforward(dataset, folds, spec(config, "regression"))
    second = run_alpha_walkforward(dataset, folds, spec(config, "regression"))

    assert "runtime_seconds" not in first.versions.columns
    # polars compares null against null as equal, so identical frames mean the
    # serialised content is identical, not merely a close float match.
    assert_frame_equal(first.versions, second.versions, check_exact=True)
    assert_frame_equal(first.scores, second.scores, check_exact=True)
    assert_frame_equal(
        first.group_diagnostics, second.group_diagnostics, check_exact=True
    )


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
        assert version["seeds"] == "7"
    # Timing is an in-memory diagnostic: the version table is content-only, so
    # the runtime is carried by the artifact, not by a serialised column.
    assert artifact.runtime_seconds > 0.0
    assert "runtime_seconds" not in artifact.versions.columns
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


# --------------------------------------------------------------------------- #
# Final-test scoring
# --------------------------------------------------------------------------- #
def test_final_test_without_the_flag_raises_before_fitting(
    final_test_dataset: AlphaDataset,
    final_test_spec: AlphaModelSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ExplodingModel:
        """A model class that proves no version was fitted."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("a model was fitted without allow_final_test=True")

    monkeypatch.setitem(walkforward._MODEL_CLASSES, "regression", _ExplodingModel)

    with pytest.raises(DataContractError, match="allow_final_test=True"):
        run_alpha_final_test(
            final_test_dataset,
            final_test_spec,
            **_final_test_window(final_test_spec.config),
        )


@pytest.mark.parametrize(
    ("start_offset", "end_offset"),
    [(-1, 0), (1, 0), (0, -1), (0, 1)],
)
def test_final_test_rejects_a_shifted_window(
    final_test_dataset: AlphaDataset,
    final_test_spec: AlphaModelSpec,
    start_offset: int,
    end_offset: int,
) -> None:
    window = _final_test_window(final_test_spec.config)
    shifted = {
        "start": window["start"] + dt.timedelta(days=start_offset),
        "end": window["end"] + dt.timedelta(days=end_offset),
    }
    assert shifted != window
    with pytest.raises(DataContractError, match="locked"):
        run_alpha_final_test(
            final_test_dataset, final_test_spec, **shifted, allow_final_test=True
        )


def test_final_test_scores_every_locked_date_exactly_once(
    final_artifact: "walkforward.ScoreArtifact",
    final_test_dataset: AlphaDataset,
    final_test_spec: AlphaModelSpec,
) -> None:
    config = final_test_spec.config
    window = _final_test_window(config)
    expected_dates = sorted(
        value
        for value in final_test_dataset.group_dates
        if window["start"] <= value <= window["end"]
    )
    assert expected_dates

    assert final_artifact.validation_signal_dates == tuple(expected_dates)
    assert final_artifact.folds == (FINAL_TEST_FOLD,)
    assert final_artifact.model_id == final_test_spec.model_id
    assert set(final_artifact.versions.columns) == set(VERSION_COLUMNS)
    assert final_artifact.scores.columns == list(SCORE_TABLE_COLUMNS)

    expected_rows = final_test_dataset.frame.filter(
        pl.col(COL_SIGNAL_DATE).is_in(expected_dates)
    ).height
    assert final_artifact.n_scores == expected_rows
    assert not final_artifact.scores.select(
        [COL_SIGNAL_DATE, COL_TS_CODE]
    ).is_duplicated().any()
    for value in expected_dates:
        rows = final_artifact.scores.filter(pl.col(COL_SIGNAL_DATE) == value)
        assert rows.height == N_CODES
        assert rows[COL_TS_CODE].n_unique() == N_CODES

    # One monthly version per calendar month of the locked window, even for the
    # month that scores two signal dates.
    months = {(value.year, value.month) for value in expected_dates}
    assert final_artifact.versions.height == len(months)
    assert len(expected_dates) > len(months)
    assert (
        final_artifact.versions[COL_MODEL_VERSION].n_unique() == len(months)
    )
    assert final_artifact.versions[COL_CONFIG_HASH].unique().to_list() == [
        final_artifact.config_hash
    ]


def test_final_test_trains_only_on_labels_realized_before_each_month(
    final_artifact: "walkforward.ScoreArtifact",
    final_test_dataset: AlphaDataset,
    config: ExperimentConfig,
) -> None:
    start = config.folds.final_test_start
    end = config.folds.final_test_end
    max_years = config.folds.max_training_years

    for version in final_artifact.versions.iter_rows(named=True):
        cutoff = version["first_signal_date"]
        # The version's cutoff is the month's first scoring date inside the window.
        assert start <= cutoff <= end
        assert version["max_label_exit_date"] < cutoff
        assert version[COL_TRAIN_END_DATE] < cutoff

        # Re-derive the training slice exactly as the shared helper does: every
        # dataset signal date in the trailing window strictly before the cutoff.
        earliest = cutoff.replace(year=cutoff.year - max_years)
        expected = [
            value
            for value in final_test_dataset.group_dates
            if earliest <= value < cutoff
        ]
        assert expected
        assert version["train_first_signal_date"] == expected[0]
        assert version[COL_TRAIN_END_DATE] == expected[-1]
        assert version["n_train_groups"] == len(expected)
        assert version["n_train_rows"] == N_CODES * len(expected)
        # No training label of that slice could be known at the cutoff.
        exits = final_test_dataset.frame.filter(
            pl.col(COL_SIGNAL_DATE).is_in(expected)
        )[COL_EXIT_DATE]
        assert exits.max() < cutoff

    # The locked window really is scored by models retrained inside it.
    assert final_artifact.versions[COL_TRAIN_END_DATE].max() >= start
    assert final_artifact.training_end_date < end

    # -- the month with two signal dates ------------------------------------ #
    year, month = FINAL_TEST_DOUBLE_MONTH
    month_dates = sorted(
        value
        for value in final_test_dataset.group_dates
        if (value.year, value.month) == (year, month) and start <= value <= end
    )
    assert len(month_dates) == 2, "the fixture must score two signal dates in one month"
    first_date, second_date = month_dates

    # The first date's own label exits after that date but before the second
    # one, so a cutoff taken from the month's *last* scoring date would train on
    # a label that was not yet known at the first prediction.
    first_label_exit = final_test_dataset.frame.filter(
        pl.col(COL_SIGNAL_DATE) == first_date
    )[COL_EXIT_DATE].max()
    assert first_date < first_label_exit < second_date

    # One version for the whole month, cut off at the first of the two dates.
    month_versions = final_artifact.versions.filter(
        pl.col("month_start") == dt.date(year, month, 1)
    )
    assert month_versions.height == 1
    version = month_versions.row(0, named=True)
    assert version[COL_MODEL_VERSION].endswith(f"{year:04d}-{month:02d}")
    assert version["first_signal_date"] == first_date
    assert version["last_signal_date"] == second_date
    assert version["n_signal_dates"] == 2
    assert version["n_scored_rows"] == 2 * N_CODES
    assert version[COL_TRAIN_END_DATE] < first_date
    assert version["max_label_exit_date"] < first_date

    # The second date is scored by that same version -- no mid-month refit.
    scored = final_artifact.scores.filter(
        pl.col(COL_MODEL_VERSION) == version[COL_MODEL_VERSION]
    )
    assert sorted(scored[COL_SIGNAL_DATE].unique().to_list()) == month_dates
    assert scored.height == 2 * N_CODES


def test_final_test_is_reproducible(
    final_artifact: "walkforward.ScoreArtifact",
    final_test_dataset: AlphaDataset,
    final_test_spec: AlphaModelSpec,
) -> None:
    """Same spec, same bytes; a different seed tuple, different scores.

    ``FINAL_TEST_PARAMS`` consumes randomness (row and feature sub-sampling), so
    both halves are load-bearing: if the coordinator stopped stamping
    ``random_state`` into the params, every seed would collapse onto the
    configured default and the second assertion would fail.
    """
    window = _final_test_window(final_test_spec.config)
    again = run_alpha_final_test(
        final_test_dataset,
        final_test_spec,
        **window,
        allow_final_test=True,
    )
    assert again.model_id == final_artifact.model_id
    assert again.scores.equals(final_artifact.scores)
    assert again.group_diagnostics.equals(final_artifact.group_diagnostics)
    # The version table is content-only, so the two frames compare directly.
    assert again.versions.equals(final_artifact.versions)

    other_seed = spec(
        final_test_spec.config, params=FINAL_TEST_PARAMS, seeds=(17,)
    )
    reseeded = run_alpha_final_test(
        final_test_dataset,
        other_seed,
        **window,
        allow_final_test=True,
    )
    # A different ``seeds`` tuple is a different model: the raw scores must move,
    # not just the ``model_id`` the hash derives from the spec.
    assert not reseeded.scores.select(COL_RAW_SCORE).equals(
        final_artifact.scores.select(COL_RAW_SCORE)
    )


def test_regression_overlay_switches_only_the_stock_model(
    config: ExperimentConfig,
) -> None:
    import yaml

    overlay = yaml.safe_load(
        (REPO_ROOT / "configs" / "ablations" / "regression.yaml").read_text(
            encoding="utf-8"
        )
    )
    # The overlay is pure pipeline metadata: it carries no config override, so
    # the frozen configuration (and its fingerprint) stays main's.
    assert set(overlay) == {"extends", "suite", "label", "strategy"}
    assert overlay["extends"] == "../main.yaml"
    assert overlay["suite"] == "comparison"
    assert overlay["label"] == "regression_alpha"
    assert overlay["strategy"] == {"alpha_source": "regression"}
    from cvar_portfolio.alpha.regression import RegressionModel

    built = AlphaModelSpec.from_config(config, role="ablation").build_model(7)
    assert isinstance(built, RegressionModel)

