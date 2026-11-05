"""Per-date winsorisation and cross-sectional z-score contract (design §9.2, §16).

Every fixture is a tiny in-memory frame; the real parquet is never touched.
Expected values are either hand-computed constants or an independent NumPy
re-implementation of the documented rule:

1. non-finite values (±inf, NaN) become null before any quantile;
2. per ``signal_date`` the column is clipped to its ``lower``/``upper``
   quantiles (linear interpolation);
3. the clipped value is z-scored with that date's mean and *population*
   standard deviation (``ddof=0``);
4. a date whose (clipped) column has zero variance becomes 0.0;
5. nulls stay null and rows are never dropped or re-ordered.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.contracts import DataContractError
from cvar_portfolio.features.transforms import (
    winsorize_zscore_by_date,
    winsorize_zscore_diagnostics,
)

DATE_A = dt.date(2024, 1, 5)
DATE_B = dt.date(2024, 1, 12)


def _frame(values, dates=None) -> pl.DataFrame:
    dates = dates if dates is not None else [DATE_A] * len(values)
    return pl.DataFrame(
        {
            "signal_date": dates,
            "ts_code": [f"{index:06d}.SZ" for index in range(len(values))],
            "x": values,
        }
    )


def _expect_z(values, lower, upper) -> list[float | None]:
    """Independent NumPy implementation of the documented transform."""
    array = np.asarray([np.nan if value is None else value for value in values], dtype=float)
    finite = np.isfinite(array)
    result = np.full(array.shape, np.nan)
    if finite.any():
        observed = array[finite]
        low = np.quantile(observed, lower)
        high = np.quantile(observed, upper)
        clipped = np.clip(array, low, high)
        observed_clipped = clipped[finite]
        mean = observed_clipped.mean()
        std = observed_clipped.std(ddof=0)
        if std > 0:
            result[finite] = (observed_clipped - mean) / std
        else:
            result[finite] = 0.0
    return [None if np.isnan(value) else float(value) for value in result]


def test_winsorization_clips_at_per_date_quantiles_with_hand_values() -> None:
    # 0..10 with 20%/80% quantiles clips to [2,2,2,3,4,5,6,7,8,8,8].
    frame = _frame([float(value) for value in range(11)])

    result = winsorize_zscore_by_date(frame, ["x"], lower=0.2, upper=0.8)

    clipped = np.array([2, 2, 2, 3, 4, 5, 6, 7, 8, 8, 8], dtype=float)
    mean = 5.0  # 55 / 11, hand-computed
    std = float(np.sqrt(((clipped - mean) ** 2).sum() / clipped.size))  # 2.41209...

    values = result["x"].to_list()
    assert values[0] == pytest.approx((2.0 - mean) / std)
    assert values[0] == pytest.approx(values[1])
    assert values[1] == pytest.approx(values[2])
    assert values[7] == pytest.approx((7.0 - mean) / std)
    assert values[9] == pytest.approx(values[10])
    assert values[2] < values[3] < values[4] < values[5] < values[6] < values[7]
    assert values == pytest.approx(_expect_z(frame["x"].to_list(), 0.2, 0.8))


def test_winsorization_is_computed_within_each_signal_date() -> None:
    frame = _frame([1.0, 2.0, 3.0, 100.0], dates=[DATE_A] * 4)  # one extreme outlier
    other = _frame([-1.0, 0.0, 1.0, 2.0], dates=[DATE_B] * 4)
    combined = pl.concat([frame, other])

    result = winsorize_zscore_by_date(combined, ["x"], lower=0.25, upper=0.75)

    assert result["x"].head(4).to_list() == pytest.approx(_expect_z(frame["x"].to_list(), 0.25, 0.75))
    assert result["x"].tail(4).to_list() == pytest.approx(_expect_z(other["x"].to_list(), 0.25, 0.75))
    # The outlier must not leak its scale into the other date.
    assert max(abs(value) for value in result["x"].tail(4).to_list()) < 2.0


def test_cross_sectional_zscore_has_zero_mean_and_unit_std_per_date() -> None:
    generator = np.random.default_rng(20240105)
    values = generator.normal(loc=3.0, scale=5.0, size=60)
    dates = [DATE_A] * 30 + [DATE_B] * 30
    frame = _frame(values.tolist(), dates=dates)

    result = winsorize_zscore_by_date(frame, ["x"], lower=0.01, upper=0.99)

    per_date = result.group_by("signal_date").agg(
        pl.col("x").mean().alias("mean"), pl.col("x").std(ddof=0).alias("std")
    )
    for row in per_date.iter_rows(named=True):
        assert row["mean"] == pytest.approx(0.0, abs=1e-12)
        assert row["std"] == pytest.approx(1.0, abs=1e-12)


def test_zero_variance_column_within_a_date_becomes_zero() -> None:
    frame = _frame([2.0] * 4 + [1.0, 2.0, 3.0, 4.0], dates=[DATE_A] * 4 + [DATE_B] * 4)

    result = winsorize_zscore_by_date(frame, ["x"])

    assert result["x"].head(4).to_list() == [0.0, 0.0, 0.0, 0.0]
    assert result["x"].tail(4).to_list() == pytest.approx(_expect_z([1.0, 2.0, 3.0, 4.0], 0.01, 0.99))

    diagnostics = winsorize_zscore_diagnostics(frame, ["x"])
    fixed = diagnostics.filter(pl.col("signal_date") == DATE_A)
    assert fixed.height == 1
    assert fixed["zero_variance"].to_list() == [True]
    assert fixed["n_observed"].to_list() == [4]
    moving = diagnostics.filter(pl.col("signal_date") == DATE_B)
    assert moving["zero_variance"].to_list() == [False]


def test_nulls_stay_null_and_non_finite_values_become_null() -> None:
    frame = _frame([0.0, 1.0, float("inf"), float("-inf"), None, float("nan"), 10.0])

    result = winsorize_zscore_by_date(frame, ["x"], lower=0.0, upper=1.0)

    assert result.height == frame.height
    assert result["x"].is_null().to_list() == [False, False, True, True, True, True, False]
    finite = [value for value in result["x"].to_list() if value is not None]
    expected = [value for value in _expect_z(frame["x"].to_list(), 0.0, 1.0) if value is not None]
    assert finite == pytest.approx(expected)

    diagnostics = winsorize_zscore_diagnostics(frame, ["x"], lower=0.0, upper=1.0)
    assert diagnostics["n_observed"].to_list() == [3]
    assert diagnostics["n_rows"].to_list() == [7]


def test_row_order_and_unlisted_columns_are_preserved() -> None:
    values = [5.0, 1.0, 9.0, 3.0]
    frame = pl.DataFrame(
        {
            "signal_date": [DATE_A] * 4,
            "ts_code": ["d", "c", "b", "a"],
            "row_id": [3, 2, 1, 0],
            "x": values,
            "untouched": [1, 2, 3, 4],
        }
    )

    result = winsorize_zscore_by_date(frame, ["x"], lower=0.0, upper=1.0)

    assert result.columns == frame.columns
    assert result["ts_code"].to_list() == ["d", "c", "b", "a"]
    assert result["row_id"].to_list() == [3, 2, 1, 0]
    assert result["untouched"].to_list() == [1, 2, 3, 4]
    assert result["x"].to_list() == pytest.approx(_expect_z(values, 0.0, 1.0))


def test_small_groups_are_transformed_or_zeroed() -> None:
    frame = _frame([1.0, 3.0, 5.0, 5.0], dates=[DATE_A, DATE_A, DATE_B, DATE_B])

    result = winsorize_zscore_by_date(frame, ["x"], lower=0.0, upper=1.0)

    assert result["x"].head(2).to_list() == pytest.approx([-1.0, 1.0])
    assert result["x"].tail(2).to_list() == [0.0, 0.0]

    diagnostics = winsorize_zscore_diagnostics(frame, ["x"])
    assert diagnostics["degenerate"].to_list() == [False, False]


def test_missing_date_or_column_is_a_contract_error() -> None:
    with pytest.raises(DataContractError):
        winsorize_zscore_by_date(pl.DataFrame({"ts_code": ["a"], "x": [1.0]}), ["x"])
    with pytest.raises(DataContractError):
        winsorize_zscore_by_date(_frame([1.0]), ["missing_column"])
    with pytest.raises(DataContractError):
        winsorize_zscore_diagnostics(_frame([1.0]), ["missing_column"])


def test_invalid_quantiles_are_rejected() -> None:
    frame = _frame([1.0, 2.0])
    with pytest.raises(DataContractError):
        winsorize_zscore_by_date(frame, ["x"], lower=0.9, upper=0.1)
    with pytest.raises(DataContractError):
        winsorize_zscore_by_date(frame, ["x"], lower=-0.1, upper=1.0)
