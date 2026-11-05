"""State budget calibration contract (design §11.3).

The budget scale must be estimated from the training window only, so every
expected value here is recomputed independently in NumPy from the same array
the function receives -- the fixture additionally proves that values the caller
had not yet observed move the result, i.e. the scale is a function of the
passed window and of nothing else.

The file also pins:

* the default multiplier triple comes from the frozen config grid and keeps
  ``stress < normal < low``;
* absolute budgets are ``scale * multiplier`` and are strictly decreasing from
  ``low`` to ``stress``;
* the probability-weighted budget is exactly ``scale * (p @ multipliers)``;
* probabilities must be non-negative, sum to one within 1e-8, and align with
  the multiplier vector.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.risk import (
    BudgetGrid,
    BudgetScale,
    calibrate_budget_scale,
    state_weighted_budget,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

STATES = ("low", "normal", "stress")


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


def _training_returns(size: int = 300) -> np.ndarray:
    """Reference-strategy daily returns with a slowly widening loss tail.

    Every 13th day loses a little more over time, so the rolling CVaR is a
    strictly increasing function of the window start. That makes the median of
    a 9-window training slice differ from the median of the 49-window full
    series, which is what the "training window only" test needs.
    """
    index = np.arange(size, dtype=float)
    returns = 0.001 + 0.00002 * index
    returns[::13] = -0.02 - 0.00005 * index[::13]
    return returns


def _hand_cvar(window_returns: np.ndarray, alpha: float) -> float:
    """Independent re-implementation of the documented tail convention."""
    quantile = float(np.quantile(window_returns, 1.0 - alpha))
    tail = window_returns[window_returns <= quantile]
    return max(0.0, -float(tail.mean()))


def _hand_median_cvar(returns: np.ndarray, alpha: float, window: int) -> float:
    series = [_hand_cvar(returns[start : start + window], alpha)
              for start in range(returns.size - window + 1)]
    return float(np.median(series))


def test_budget_grid_mirrors_the_frozen_config(config: ExperimentConfig) -> None:
    grid = BudgetGrid.from_config(config)

    assert grid.names == STATES
    assert grid.multiplier_grids == config.states.budget_multiplier_grids
    assert grid.alpha == pytest.approx(config.cvar.alpha)
    assert grid.scenarios == config.cvar.scenarios
    assert grid.reference_strategy == config.cvar.budget_scale_rule
    # Default selection is the first valid triple of the config, re-ordered
    # from (stress, normal, low) to the state order (low, normal, stress).
    stress, normal, low = config.states.valid_budget_triples()[0]
    assert grid.multipliers == pytest.approx((low, normal, stress))
    assert grid.multipliers == pytest.approx((1.00, 0.80, 0.60))
    for name, multiplier in zip(STATES, grid.multipliers, strict=True):
        assert multiplier in config.states.budget_multiplier_grid(name)


def test_budget_grid_rejects_unapproved_or_misordered_multipliers(
    config: ExperimentConfig,
) -> None:
    with pytest.raises(ValueError):
        BudgetGrid.from_config(config, multipliers=(0.90, 0.80, 0.60))
    with pytest.raises(ValueError):
        BudgetGrid.from_config(config, multipliers=(0.60, 0.80, 1.00))
    with pytest.raises(ValueError):
        BudgetGrid.from_config(config, multipliers=(1.00, 0.80))


def test_calibration_is_the_median_rolling_cvar_of_training_returns(
    config: ExperimentConfig,
) -> None:
    returns = _training_returns(300)
    grid = BudgetGrid.from_config(config)

    scale = calibrate_budget_scale(returns, grid)

    expected = _hand_median_cvar(returns, config.cvar.alpha, config.cvar.scenarios)
    assert expected > 0.0
    assert scale.scale == pytest.approx(expected)
    assert scale.n_observations == 300
    assert scale.n_windows == 49
    assert scale.multipliers == pytest.approx(grid.multipliers)
    assert scale.states == STATES
    assert scale.alpha == pytest.approx(config.cvar.alpha)
    assert scale.scenarios == config.cvar.scenarios
    assert scale.reference_strategy == config.cvar.budget_scale_rule
    assert scale.as_of is None
    assert scale.date_range is None


def test_calibration_depends_only_on_the_supplied_training_window(
    config: ExperimentConfig,
) -> None:
    returns = _training_returns(300)
    grid = BudgetGrid.from_config(config)

    training = calibrate_budget_scale(returns[:260], grid)
    extended = calibrate_budget_scale(returns, grid)

    expected = _hand_median_cvar(
        returns[:260], config.cvar.alpha, config.cvar.scenarios
    )
    assert training.scale == pytest.approx(expected)
    assert training.n_windows == 260 - 252 + 1
    assert extended.n_windows == 49
    # Rows the caller had not yet observed move the scale, so the estimate is a
    # function of the passed training window and of nothing else.
    assert extended.scale > training.scale


def test_calibration_requires_at_least_one_full_scenario_window(
    config: ExperimentConfig,
) -> None:
    returns = _training_returns(260)
    grid = BudgetGrid.from_config(config)

    with pytest.raises(ValueError):
        calibrate_budget_scale(returns[:251], grid)

    single = calibrate_budget_scale(returns[:252], grid)
    assert single.n_windows == 1
    assert single.scale == pytest.approx(_hand_cvar(returns[:252], config.cvar.alpha))


def test_calibration_rejects_a_non_positive_scale(config: ExperimentConfig) -> None:
    with pytest.raises(ValueError):
        calibrate_budget_scale(np.full(260, 0.004), BudgetGrid.from_config(config))


def test_calibration_records_the_training_date_range(config: ExperimentConfig) -> None:
    returns = _training_returns(260)
    start = dt.date(2019, 1, 1)
    dates = tuple(start + dt.timedelta(days=offset) for offset in range(260))

    scale = calibrate_budget_scale(returns, BudgetGrid.from_config(config), dates=dates)

    assert scale.as_of == dates[-1]
    assert scale.date_range == (dates[0], dates[-1])
    with pytest.raises(ValueError):
        calibrate_budget_scale(
            returns, BudgetGrid.from_config(config), dates=dates[:-1]
        )


def test_budget_scale_returns_strictly_ordered_absolute_budgets() -> None:
    scale = BudgetScale(
        scale=0.02,
        multipliers=(1.00, 0.80, 0.60),
        states=STATES,
        alpha=0.95,
        scenarios=252,
        reference_strategy="fixed_factor_top50_equal_weight",
        n_observations=300,
        n_windows=49,
    )

    low, normal, stress = scale.budgets()

    assert (low, normal, stress) == pytest.approx((0.02, 0.016, 0.012))
    assert stress < normal < low


def test_budget_scale_rejects_degenerate_inputs() -> None:
    with pytest.raises(ValueError):
        BudgetScale(
            scale=0.0,
            multipliers=(1.00, 0.80, 0.60),
            states=STATES,
            alpha=0.95,
            scenarios=252,
            reference_strategy="ref",
        )
    with pytest.raises(ValueError):
        BudgetScale(
            scale=0.02,
            multipliers=(0.60, 0.80, 1.00),
            states=STATES,
            alpha=0.95,
            scenarios=252,
            reference_strategy="ref",
        )
    with pytest.raises(ValueError):
        BudgetScale(
            scale=0.02,
            multipliers=(1.00, 0.80),
            states=STATES,
            alpha=0.95,
            scenarios=252,
            reference_strategy="ref",
        )


def test_state_weighted_budget_is_the_probability_weighted_sum() -> None:
    value = state_weighted_budget((0.2, 0.5, 0.3), 0.02, (1.00, 0.80, 0.60))

    assert value == pytest.approx(0.02 * (0.2 * 1.00 + 0.5 * 0.80 + 0.3 * 0.60))
    assert value == pytest.approx(0.0156)
    one_hot = state_weighted_budget(np.array([1.0, 0.0, 0.0]), 0.02, (1.0, 0.8, 0.6))
    assert one_hot == pytest.approx(0.02)


def test_state_weighted_budget_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError):
        state_weighted_budget((0.2, 0.5, 0.2), 0.02, (1.0, 0.8, 0.6))
    with pytest.raises(ValueError):
        state_weighted_budget((0.5, 0.6, -0.1), 0.02, (1.0, 0.8, 0.6))
    with pytest.raises(ValueError):
        state_weighted_budget((0.5, 0.5), 0.02, (1.0, 0.8, 0.6))
