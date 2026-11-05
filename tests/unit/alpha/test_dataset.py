"""Point-in-time alpha dataset, retraining cutoffs and annual folds.

Every fixture is a small in-memory quadruple (features, labels, regime
probabilities, weekly universe) built from explicit rows, so the expectations
below are hand-written rather than derived from the implementation. The real
parquet artifacts are never touched.

The tests pin the Stage 3 gate (plan Task 1, review focus 1, 2 and 4):

* duplicate ``(signal_date, ts_code)`` keys raise instead of fanning out;
* the feature/label join keeps exactly the intersection of the two sides;
* ``group_sizes`` sums to the row count and matches the date-sorted layout;
* a label whose ``exit_date`` is not strictly before the retraining cutoff is
  excluded from ``training_slice``, and ``max_years`` truncates by calendar
  years;
* a query group that falls below two valid labels is dropped and audited, while
  a group that keeps two valid members survives a single bad stock-week;
* non-integral or out-of-range relevance labels are rejected;
* appending rows after ``as_of_date`` leaves the slice byte-identical;
* the three folds come from the configuration and their purge is measured in
  market trading dates, never in calendar days.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cvar_portfolio.alpha.dataset import (
    AUDIT_GROUP_TOO_SMALL,
    AUDIT_INVALID_FEATURE,
    AUDIT_MISSING_FEATURE,
    AUDIT_MISSING_LABEL,
    AUDIT_UNIVERSE_INELIGIBLE,
    AlphaDataset,
    TemporalFold,
    build_alpha_dataset,
    make_annual_folds,
)
from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.contracts import (
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    DataContractError,
)
from cvar_portfolio.data.calendar import build_trading_calendar
from cvar_portfolio.features.stock import FEATURE_VERSION, STOCK_FEATURE_NAMES
from cvar_portfolio.paths import REPO_ROOT

CONFIG = load_config(REPO_ROOT / "configs" / "main.yaml")

ENTRY_OFFSET = dt.timedelta(days=3)
EXIT_OFFSET = dt.timedelta(days=10)


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return CONFIG


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #
def _feature_schema() -> dict[str, pl.DataType]:
    return {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        "feature_version": pl.String,
        **{name: pl.Float64 for name in STOCK_FEATURE_NAMES},
    }


def _label_schema() -> dict[str, pl.DataType]:
    return {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        "entry_date": pl.Date,
        "exit_date": pl.Date,
        "forward_vwap_return": pl.Float64,
        "relevance_20": pl.Int64,
    }


def _universe_schema() -> dict[str, pl.DataType]:
    return {
        COL_SIGNAL_DATE: pl.Date,
        COL_TS_CODE: pl.String,
        "eligible": pl.Boolean,
    }


def _regime_schema() -> dict[str, pl.DataType]:
    return {
        COL_SIGNAL_DATE: pl.Date,
        "p_low": pl.Float64,
        "p_normal": pl.Float64,
        "p_stress": pl.Float64,
    }


def _feature_row(
    signal_date: dt.date, code: str, *, value: float = 0.5
) -> dict[str, object]:
    row: dict[str, object] = {
        COL_SIGNAL_DATE: signal_date,
        COL_TS_CODE: code,
        "feature_version": FEATURE_VERSION,
    }
    for rank, name in enumerate(STOCK_FEATURE_NAMES):
        row[name] = value + 0.001 * rank
    return row


def _features_frame(
    pairs: list[tuple[dt.date, str]], *, value: float = 0.5
) -> pl.DataFrame:
    rows = [_feature_row(signal_date, code, value=value) for signal_date, code in pairs]
    return pl.DataFrame(rows, schema=_feature_schema())


def _label_row(
    signal_date: dt.date,
    code: str,
    *,
    ret: float = 0.01,
    relevance: int = 5,
    entry: dt.date | None = None,
    exit_date: dt.date | None = None,
) -> dict[str, object]:
    return {
        COL_SIGNAL_DATE: signal_date,
        COL_TS_CODE: code,
        "entry_date": entry if entry is not None else signal_date + ENTRY_OFFSET,
        "exit_date": exit_date if exit_date is not None else signal_date + EXIT_OFFSET,
        "forward_vwap_return": ret,
        "relevance_20": relevance,
    }


def _labels_frame(
    pairs: list[tuple[dt.date, str]],
    *,
    relevance: dict[str, int] | None = None,
    exit_dates: dict[dt.date, dt.date] | None = None,
) -> pl.DataFrame:
    rows = []
    for index, (signal_date, code) in enumerate(pairs):
        rows.append(
            _label_row(
                signal_date,
                code,
                ret=0.001 * (index + 1),
                relevance=(relevance or {}).get(code, 5),
                exit_date=(exit_dates or {}).get(signal_date),
            )
        )
    return pl.DataFrame(rows, schema=_label_schema())


def _universe_frame(
    pairs: list[tuple[dt.date, str]], *, ineligible: set[str] | None = None
) -> pl.DataFrame:
    rows = [
        {
            COL_SIGNAL_DATE: signal_date,
            COL_TS_CODE: code,
            "eligible": code not in (ineligible or set()),
        }
        for signal_date, code in pairs
    ]
    return pl.DataFrame(rows, schema=_universe_schema())


def _regime_frame(dates: list[dt.date]) -> pl.DataFrame:
    rows = [
        {
            COL_SIGNAL_DATE: value,
            "p_low": 0.6,
            "p_normal": 0.3,
            "p_stress": 0.1,
        }
        for value in dates
    ]
    return pl.DataFrame(rows, schema=_regime_schema())


def _build(
    features: pl.DataFrame,
    labels: pl.DataFrame,
    regime: pl.DataFrame,
    universe: pl.DataFrame,
    config: ExperimentConfig,
) -> AlphaDataset:
    return build_alpha_dataset(features, labels, regime, universe, config)


def _audit_count(dataset: AlphaDataset, reason: str) -> int:
    if dataset.audit.height == 0:
        return 0
    total = (
        dataset.audit.filter(pl.col("reason") == reason)
        .select(pl.col("count").sum())
        .item()
    )
    return 0 if total is None else int(total)


def _two_stock_dates(
    dates: list[dt.date], codes: tuple[str, ...] = ("000001.SZ", "000002.SZ")
) -> list[tuple[dt.date, str]]:
    return [(value, code) for value in dates for code in codes]


# --------------------------------------------------------------------------- #
# Join contracts
# --------------------------------------------------------------------------- #
def test_duplicate_label_keys_raise(config: ExperimentConfig) -> None:
    date_1 = dt.date(2019, 1, 4)
    pairs = _two_stock_dates([date_1])
    labels = pl.concat([_labels_frame(pairs), _labels_frame(pairs[:1])])
    with pytest.raises(DataContractError, match="duplicate"):
        _build(
            _features_frame(pairs),
            labels,
            _regime_frame([date_1]),
            _universe_frame(pairs),
            config,
        )


def test_duplicate_feature_keys_raise(config: ExperimentConfig) -> None:
    date_1 = dt.date(2019, 1, 4)
    pairs = _two_stock_dates([date_1])
    features = pl.concat([_features_frame(pairs), _features_frame(pairs[:1])])
    with pytest.raises(DataContractError, match="duplicate"):
        _build(
            features,
            _labels_frame(pairs),
            _regime_frame([date_1]),
            _universe_frame(pairs),
            config,
        )


def test_join_keeps_exactly_the_one_to_one_intersection(
    config: ExperimentConfig,
) -> None:
    date_1 = dt.date(2019, 1, 4)
    feature_pairs = [(date_1, "000001.SZ"), (date_1, "000002.SZ"), (date_1, "000003.SZ")]
    label_pairs = [(date_1, "000001.SZ"), (date_1, "000002.SZ"), (date_1, "000004.SZ")]
    universe_pairs = [
        (date_1, "000001.SZ"),
        (date_1, "000002.SZ"),
        (date_1, "000003.SZ"),
        (date_1, "000004.SZ"),
    ]
    dataset = _build(
        _features_frame(feature_pairs),
        _labels_frame(label_pairs),
        _regime_frame([date_1]),
        _universe_frame(universe_pairs),
        config,
    )

    assert dataset.n_rows == 2
    assert dataset.frame[COL_TS_CODE].to_list() == ["000001.SZ", "000002.SZ"]
    assert _audit_count(dataset, AUDIT_MISSING_LABEL) == 1
    assert _audit_count(dataset, AUDIT_MISSING_FEATURE) == 1


def test_ineligible_universe_rows_are_dropped_and_audited(
    config: ExperimentConfig,
) -> None:
    date_1 = dt.date(2019, 1, 4)
    pairs = [(date_1, code) for code in ("000001.SZ", "000002.SZ", "000003.SZ")]
    dataset = _build(
        _features_frame(pairs),
        _labels_frame(pairs),
        _regime_frame([date_1]),
        _universe_frame(pairs, ineligible={"000003.SZ"}),
        config,
    )
    assert dataset.n_rows == 2
    assert dataset.frame[COL_TS_CODE].to_list() == ["000001.SZ", "000002.SZ"]
    assert _audit_count(dataset, AUDIT_UNIVERSE_INELIGIBLE) == 1


# --------------------------------------------------------------------------- #
# Query-group layout
# --------------------------------------------------------------------------- #
def test_group_sizes_follow_the_date_sorted_layout(config: ExperimentConfig) -> None:
    date_1 = dt.date(2019, 1, 4)
    date_2 = dt.date(2019, 1, 11)
    pairs = [
        (date_2, "000003.SZ"),
        (date_1, "000002.SZ"),
        (date_2, "000001.SZ"),
        (date_1, "000001.SZ"),
        (date_2, "000002.SZ"),
    ]
    dataset = _build(
        _features_frame(pairs),
        _labels_frame(pairs),
        _regime_frame([date_1, date_2]),
        _universe_frame(pairs),
        config,
    )

    assert dataset.group_dates == (date_1, date_2)
    assert dataset.group_sizes == (2, 3)
    assert sum(dataset.group_sizes) == dataset.n_rows == 5
    # The frame itself is sorted by (signal_date, ts_code).
    assert dataset.frame[COL_SIGNAL_DATE].to_list() == [
        date_1,
        date_1,
        date_2,
        date_2,
        date_2,
    ]
    assert dataset.frame[COL_TS_CODE].to_list() == [
        "000001.SZ",
        "000002.SZ",
        "000001.SZ",
        "000002.SZ",
        "000003.SZ",
    ]
    assert dataset.feature_names == (*STOCK_FEATURE_NAMES, "p_low", "p_normal", "p_stress")
    assert dataset.dataset_version.startswith("alpha_dataset_v1")


def test_group_below_two_valid_labels_is_dropped_and_audited(
    config: ExperimentConfig,
) -> None:
    good_date = dt.date(2019, 1, 4)
    dead_date = dt.date(2019, 1, 11)
    thin_date = dt.date(2019, 1, 18)
    survivor_date = dt.date(2019, 1, 25)
    pairs = (
        _two_stock_dates([good_date])
        + _two_stock_dates([dead_date])
        + [(thin_date, code) for code in ("000001.SZ", "000002.SZ", "000003.SZ")]
        + [(survivor_date, code) for code in ("000001.SZ", "000002.SZ", "000003.SZ")]
    )
    # dead_date: every stock-week is invalid -> 0 surviving labels.
    # thin_date: two of three are invalid -> 1 surviving label.
    # survivor_date: one of three is invalid -> the query group survives.
    invalid = (pl.col(COL_SIGNAL_DATE) == dead_date) | (
        (pl.col(COL_SIGNAL_DATE) == thin_date) & (pl.col(COL_TS_CODE) != "000001.SZ")
    ) | (
        (pl.col(COL_SIGNAL_DATE) == survivor_date) & (pl.col(COL_TS_CODE) == "000003.SZ")
    )
    features = _features_frame(pairs).with_columns(
        pl.when(invalid)
        .then(pl.lit(float("nan")))
        .otherwise(pl.col("ret_1"))
        .alias("ret_1")
    )
    dataset = _build(
        features,
        _labels_frame(pairs),
        _regime_frame([good_date, dead_date, thin_date, survivor_date]),
        _universe_frame(pairs),
        config,
    )

    assert dataset.group_dates == (good_date, survivor_date)
    assert dataset.group_sizes == (2, 2)
    assert _audit_count(dataset, AUDIT_INVALID_FEATURE) == 5
    group_drops = dataset.audit.filter(pl.col("reason") == AUDIT_GROUP_TOO_SMALL)
    assert group_drops[COL_SIGNAL_DATE].to_list() == [dead_date, thin_date]
    # Rows removed under this reason only: dead date had 0 left, thin date 1.
    assert group_drops["count"].to_list() == [0, 1]


def test_missing_regime_row_is_a_hard_error(config: ExperimentConfig) -> None:
    date_1 = dt.date(2019, 1, 4)
    date_2 = dt.date(2019, 1, 11)
    pairs = _two_stock_dates([date_1, date_2])
    with pytest.raises(DataContractError, match="regime"):
        _build(
            _features_frame(pairs),
            _labels_frame(pairs),
            _regime_frame([date_1]),
            _universe_frame(pairs),
            config,
        )


@pytest.mark.parametrize(
    "relevance",
    [
        pytest.param(3.5, id="fractional"),
        pytest.param(20, id="above_range"),
        pytest.param(-1, id="below_range"),
        pytest.param(None, id="null"),
    ],
)
def test_relevance_must_be_an_integer_inside_the_label_range(
    config: ExperimentConfig, relevance: float | int | None
) -> None:
    date_1 = dt.date(2019, 1, 4)
    pairs = _two_stock_dates([date_1])
    labels = _labels_frame(pairs).with_columns(
        pl.lit(relevance, dtype=pl.Float64).alias("relevance_20")
    )
    with pytest.raises(DataContractError, match="relevance_20"):
        _build(
            _features_frame(pairs),
            labels,
            _regime_frame([date_1]),
            _universe_frame(pairs),
            config,
        )


# --------------------------------------------------------------------------- #
# Retraining cutoff
# --------------------------------------------------------------------------- #
def test_training_slice_excludes_labels_that_have_not_exited(
    config: ExperimentConfig,
) -> None:
    as_of = dt.date(2021, 1, 15)
    exited = dt.date(2021, 1, 4)
    same_day = dt.date(2021, 1, 11)
    later = dt.date(2021, 1, 18)
    exit_dates = {exited: dt.date(2021, 1, 8), same_day: as_of, later: dt.date(2021, 1, 22)}
    pairs = _two_stock_dates([exited, same_day, later])
    dataset = _build(
        _features_frame(pairs),
        _labels_frame(pairs, exit_dates=exit_dates),
        _regime_frame([exited, same_day, later]),
        _universe_frame(pairs),
        config,
    )

    before = dataset.frame.clone()
    sliced = dataset.training_slice(as_of, None)

    assert sliced.group_dates == (exited,)
    assert sliced.n_rows == 2
    # A label exiting exactly on the cutoff is not known yet.
    assert same_day not in sliced.group_dates
    assert later not in sliced.group_dates
    # The parent dataset is untouched.
    assert_frame_equal(dataset.frame, before)
    assert dataset.n_rows == 6


def test_training_slice_max_years_truncates_by_calendar_years(
    config: ExperimentConfig,
) -> None:
    dates = [
        dt.date(2017, 6, 1),
        dt.date(2018, 2, 27),
        dt.date(2018, 2, 28),
        dt.date(2019, 6, 3),
        dt.date(2020, 6, 1),
        dt.date(2021, 6, 1),
        dt.date(2022, 6, 1),
        dt.date(2023, 6, 1),
    ]
    pairs = _two_stock_dates(dates)
    dataset = _build(
        _features_frame(pairs),
        _labels_frame(pairs),
        _regime_frame(dates),
        _universe_frame(pairs),
        config,
    )

    as_of = dt.date(2024, 2, 29)
    unbounded = dataset.training_slice(as_of, None)
    assert unbounded.group_dates == tuple(dates)

    bounded = dataset.training_slice(as_of, 6)
    # as_of - 6 calendar years clamps 29 Feb to 28 Feb 2018: exactly six years.
    assert bounded.group_dates == tuple(dates[2:])
    assert {value.year for value in bounded.group_dates} == set(range(2018, 2024))


def test_appending_future_rows_leaves_the_slice_unchanged(
    config: ExperimentConfig,
) -> None:
    as_of = dt.date(2021, 1, 8)
    dates = [dt.date(2020, 12, 4), dt.date(2020, 12, 11), dt.date(2021, 1, 8)]
    pairs = _two_stock_dates(dates)
    inputs = (
        _features_frame(pairs),
        _labels_frame(pairs),
        _regime_frame(dates),
        _universe_frame(pairs),
    )
    base = _build(*inputs, config).training_slice(as_of, 6)

    future_dates = [dt.date(2021, 2, 5), dt.date(2021, 2, 12)]
    future_pairs = _two_stock_dates(future_dates)
    appended = (
        pl.concat([inputs[0], _features_frame(future_pairs, value=9.0)]),
        pl.concat([inputs[1], _labels_frame(future_pairs)]),
        pl.concat([inputs[2], _regime_frame(future_dates)]),
        pl.concat([inputs[3], _universe_frame(future_pairs)]),
    )
    rebuilt = _build(*appended, config).training_slice(as_of, 6)

    assert_frame_equal(base.frame, rebuilt.frame)
    assert base.group_sizes == rebuilt.group_sizes


# --------------------------------------------------------------------------- #
# Annual folds
# --------------------------------------------------------------------------- #
def _calendar(start: str = "2017-01-02", end: str = "2023-12-29") -> pl.DataFrame:
    """Business-day calendar (Mon-Fri) with one signal per ISO week."""
    start_date = dt.date.fromisoformat(start)
    end_date = dt.date.fromisoformat(end)
    dates: list[dt.date] = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:
            dates.append(current)
        current += dt.timedelta(days=1)
    return build_trading_calendar(pl.Series("trade_date", dates))


def test_make_annual_folds_returns_the_three_configured_folds(
    config: ExperimentConfig,
) -> None:
    folds = make_annual_folds(_calendar(), config)

    assert [fold.name for fold in folds] == ["fold_1", "fold_2", "fold_3"]
    assert all(isinstance(fold, TemporalFold) for fold in folds)
    assert [
        (fold.train_start, fold.train_end, fold.validate_start, fold.validate_end)
        for fold in folds
    ] == [
        (definition.train_start, definition.train_end, definition.validate_start,
         definition.validate_end)
        for definition in config.folds.definitions
    ]
    assert [fold.first_validation_signal.year for fold in folds] == [2021, 2022, 2023]
    for fold in folds:
        assert fold.train_signal_dates
        assert max(fold.train_signal_dates) <= fold.train_end
        assert min(fold.train_signal_dates) >= fold.train_start
        assert len(fold.purge_dates) >= config.folds.purge_trading_days
        assert fold.last_train_label_exit < fold.purge_dates[0]
        assert fold.purge_dates[-1] < fold.first_validation_signal
        # The purge must push the last training label's exit before validation.
        assert fold.last_train_label_exit < fold.first_validation_signal


def test_purge_is_counted_in_market_trading_dates(config: ExperimentConfig) -> None:
    calendar = _calendar()
    trade_dates = calendar["trade_date"].to_list()
    index = {value: offset for offset, value in enumerate(trade_dates)}

    for fold in make_annual_folds(calendar, config):
        exit_position = index[fold.last_train_label_exit]
        first_position = index[fold.first_validation_signal]
        assert fold.purge_dates == tuple(trade_dates[exit_position + 1 : first_position])
        assert len(fold.purge_dates) == first_position - exit_position - 1
        # Calendar days exceed trading dates (weekends), so a 365-day purge
        # would silently accept a much shorter real gap.
        calendar_days = (fold.first_validation_signal - fold.last_train_label_exit).days
        assert calendar_days > len(fold.purge_dates)


def test_validation_window_inside_the_final_test_period_raises(
    config: ExperimentConfig,
) -> None:
    definitions = list(config.folds.definitions)
    definitions[2] = replace(
        definitions[2],
        validate_start=dt.date(2024, 1, 1),
        validate_end=dt.date(2024, 12, 31),
    )
    with pytest.raises(DataContractError, match="final-test"):
        make_annual_folds(
            _calendar(),
            replace(config, folds=replace(config.folds, definitions=tuple(definitions))),
        )


def test_wrong_number_of_fold_definitions_raises(config: ExperimentConfig) -> None:
    with pytest.raises(DataContractError, match="exactly 3"):
        make_annual_folds(
            _calendar(),
            replace(
                config,
                folds=replace(
                    config.folds, definitions=(config.folds.definitions[0],)
                ),
            ),
        )
