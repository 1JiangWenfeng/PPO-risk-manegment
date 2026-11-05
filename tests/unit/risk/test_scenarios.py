"""Historical scenario matrix contract (design §11.1-§11.2).

Every fixture is a tiny in-memory daily panel; the parquet is never read. The
file pins four properties:

1. the window ends on ``as_of_date`` and holds exactly ``window`` trading days,
   so a signal on ``t`` cannot see day ``t+1`` or any later row;
2. scenario returns are ``pct_chg / 100`` -- the fixtures carry the label column
   ``y_ret_1d`` with a deliberately wrong value that must never be used;
3. validity is measured on raw presence *before* the missing fill, so a sparse
   candidate is reported invalid instead of being made to look complete;
4. ``losses`` is ``-(returns @ weights)`` in the caller's asset order and
   rejects a weight vector of the wrong length.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.contracts import (
    COL_PCT_CHG,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_Y_RET_1D,
    DataContractError,
)
from cvar_portfolio.risk import ScenarioMatrix, build_scenarios

ASSET_A = "000001.SZ"
ASSET_B = "600000.SH"
ASSET_C = "300750.SZ"


def _dates(count: int) -> tuple[dt.date, ...]:
    start = dt.date(2024, 1, 1)
    return tuple(start + dt.timedelta(days=offset) for offset in range(count))


def _panel(
    columns: dict[str, Sequence[float | None]], dates: Sequence[dt.date]
) -> pl.DataFrame:
    """Build a daily panel; ``None`` means the asset has no row on that date."""
    rows: dict[str, list[object]] = {
        COL_TS_CODE: [],
        COL_TRADE_DATE: [],
        COL_PCT_CHG: [],
        COL_Y_RET_1D: [],
    }
    for asset, values in columns.items():
        assert len(values) == len(dates)
        for trade_date, value in zip(dates, values, strict=True):
            if value is None:
                continue
            rows[COL_TS_CODE].append(asset)
            rows[COL_TRADE_DATE].append(trade_date)
            rows[COL_PCT_CHG].append(float(value))
            rows[COL_Y_RET_1D].append(0.5)
    return pl.DataFrame(
        rows,
        schema={
            COL_TS_CODE: pl.String,
            COL_TRADE_DATE: pl.Date,
            COL_PCT_CHG: pl.Float64,
            COL_Y_RET_1D: pl.Float64,
        },
    )


def test_scenario_window_holds_252_days_and_ends_on_as_of_date() -> None:
    dates = _dates(260)
    panel = _panel(
        {
            ASSET_A: [((index % 7) - 3) / 2.0 for index in range(260)],
            ASSET_B: [((index % 5) - 2) / 4.0 for index in range(260)],
            ASSET_C: [((index % 3) - 1) / 10.0 for index in range(260)],
        },
        dates,
    )

    matrix = build_scenarios(panel, [ASSET_A, ASSET_B, ASSET_C], dates[-1], 252)

    assert matrix.returns.shape == (252, 3)
    assert len(matrix.dates) == 252
    assert matrix.dates[-1] == dates[-1]
    assert matrix.dates[0] == dates[8]
    assert matrix.date_range == (dates[8], dates[-1])
    assert matrix.as_of_date == dates[-1]
    assert matrix.window == 252
    assert matrix.n_assets == 3
    assert matrix.min_valid == pytest.approx(0.90)
    assert matrix.missing_fraction.tolist() == [0.0, 0.0, 0.0]
    assert matrix.valid_assets.tolist() == [True, True, True]
    # pct_chg / 100 for the first scenario row (index 8 of the panel).
    assert matrix.returns[0].tolist() == pytest.approx([-0.01, 0.0025, 0.001])
    assert matrix.returns[251].tolist() == pytest.approx(
        [((259 % 7) - 3) / 200.0, ((259 % 5) - 2) / 400.0, ((259 % 3) - 1) / 1000.0]
    )


def test_rows_after_as_of_date_never_enter_the_scenarios() -> None:
    dates = _dates(8)
    as_of = dates[4]
    panel = _panel({ASSET_A: [0.1, 0.2, 0.3, 0.4, 0.5, 90.0, 90.0, 90.0]}, dates)

    matrix = build_scenarios(panel, [ASSET_A], as_of, 4)

    assert matrix.dates == dates[1:5]
    assert matrix.returns[:, 0].tolist() == pytest.approx([0.002, 0.003, 0.004, 0.005])


def test_missing_returns_are_filled_only_after_validity_is_computed() -> None:
    dates = _dates(10)
    panel = _panel(
        {
            ASSET_A: [float(index) for index in range(10)],
            ASSET_B: [float(index) if index < 8 else None for index in range(10)],
            ASSET_C: [None if index == 3 else float(index) for index in range(10)],
        },
        dates,
    )

    matrix = build_scenarios(panel, [ASSET_A, ASSET_B, ASSET_C], dates[-1], 10, 0.90)

    assert matrix.missing_fraction.tolist() == pytest.approx([0.0, 0.2, 0.1])
    assert matrix.valid_assets.tolist() == [True, False, True]
    assert matrix.returns[3, 0] == pytest.approx(0.03)
    assert matrix.returns[8, 1] == 0.0
    assert matrix.returns[9, 1] == 0.0
    assert matrix.returns[3, 2] == 0.0
    assert np.isfinite(matrix.returns).all()

    configured = build_scenarios(
        panel, [ASSET_A, ASSET_B, ASSET_C], dates[-1], 10, 0.90, missing_fill=-0.05
    )
    assert configured.missing_fill == pytest.approx(-0.05)
    # The fill never changes which assets count as valid.
    assert configured.missing_fraction.tolist() == pytest.approx([0.0, 0.2, 0.1])
    assert configured.valid_assets.tolist() == [True, False, True]
    assert configured.returns[8, 1] == pytest.approx(-0.05)
    assert configured.returns[3, 2] == pytest.approx(-0.05)
    assert configured.returns[3, 0] == pytest.approx(0.03)


def test_null_and_non_finite_pct_chg_count_as_missing() -> None:
    dates = _dates(4)
    panel = pl.DataFrame(
        {
            COL_TS_CODE: [ASSET_A] * 4,
            COL_TRADE_DATE: list(dates),
            COL_PCT_CHG: [1.0, None, float("nan"), 4.0],
            COL_Y_RET_1D: [0.5] * 4,
        }
    )

    matrix = build_scenarios(panel, [ASSET_A], dates[-1], 4, 1.0)

    assert matrix.missing_fraction.tolist() == pytest.approx([0.5])
    assert matrix.valid_assets.tolist() == [False]
    assert matrix.returns[:, 0].tolist() == pytest.approx([0.01, 0.0, 0.0, 0.04])


def test_column_order_follows_the_assets_argument() -> None:
    dates = _dates(2)
    panel = _panel({ASSET_A: [1.0, 2.0], ASSET_B: [3.0, 4.0]}, dates)

    matrix = build_scenarios(panel, [ASSET_B, ASSET_A], dates[-1], 2)

    assert matrix.assets == (ASSET_B, ASSET_A)
    assert matrix.returns == pytest.approx(np.array([[0.03, 0.01], [0.04, 0.02]]))


def test_losses_are_negative_portfolio_returns_in_asset_order() -> None:
    dates = _dates(2)
    panel = _panel({ASSET_A: [1.0, 3.0], ASSET_B: [-2.0, 4.0]}, dates)
    matrix = build_scenarios(panel, [ASSET_A, ASSET_B], dates[-1], 2)

    losses = matrix.losses(np.array([0.75, 0.25]))

    assert losses.shape == (2,)
    assert losses.tolist() == pytest.approx([-0.0025, -0.0325])
    with pytest.raises(ValueError):
        matrix.losses(np.array([1.0]))
    with pytest.raises(ValueError):
        matrix.losses(np.array([[0.5], [0.5]]))


def test_asset_absent_from_the_panel_is_reported_invalid() -> None:
    dates = _dates(2)
    panel = _panel({ASSET_A: [1.0, 2.0]}, dates)

    matrix = build_scenarios(panel, [ASSET_A, ASSET_B], dates[-1], 2)

    assert matrix.assets == (ASSET_A, ASSET_B)
    assert matrix.missing_fraction.tolist() == pytest.approx([0.0, 1.0])
    assert matrix.valid_assets.tolist() == [True, False]
    assert matrix.returns[:, 1].tolist() == [0.0, 0.0]


def test_insufficient_history_is_rejected() -> None:
    dates = _dates(5)
    panel = _panel({ASSET_A: [0.1] * 5}, dates)

    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A], dates[-1], 6)
    # Days after as_of_date cannot extend the window either.
    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A], dates[3], 5)


def test_panel_and_argument_contract_violations_are_rejected() -> None:
    dates = _dates(2)
    panel = _panel({ASSET_A: [1.0, 2.0]}, dates)

    with pytest.raises(ValueError):
        build_scenarios(panel, [], dates[-1], 2)
    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A, ASSET_A], dates[-1], 2)
    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A], dates[-1], 0)
    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A], dates[-1], 2, 0.0)
    with pytest.raises(ValueError):
        build_scenarios(panel, [ASSET_A], dates[-1], 2, 1.5)
    with pytest.raises(DataContractError):
        build_scenarios(panel.drop(COL_PCT_CHG), [ASSET_A], dates[-1], 2)
    with pytest.raises(DataContractError):
        build_scenarios(panel.drop(COL_TRADE_DATE), [ASSET_A], dates[-1], 2)


def test_duplicate_primary_keys_are_a_contract_error() -> None:
    dates = _dates(2)
    panel = pl.DataFrame(
        {
            COL_TS_CODE: [ASSET_A, ASSET_A, ASSET_A],
            COL_TRADE_DATE: [dates[0], dates[0], dates[1]],
            COL_PCT_CHG: [1.0, 2.0, 3.0],
        }
    )

    with pytest.raises(DataContractError):
        build_scenarios(panel, [ASSET_A], dates[-1], 2)


def test_scenario_matrix_rejects_inconsistent_shapes() -> None:
    dates = _dates(2)
    with pytest.raises(ValueError):
        ScenarioMatrix(
            returns=np.zeros((2, 1)),
            dates=dates,
            assets=(ASSET_A, ASSET_B),
            missing_fraction=np.zeros(2),
            valid_assets=np.array([True, True]),
            window=2,
            min_valid=0.9,
            as_of_date=dates[-1],
            missing_fill=0.0,
        )
