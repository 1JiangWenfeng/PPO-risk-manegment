"""Shared hand-computable fixtures for the Stage 4 portfolio tests.

Every request is built from the frozen ``configs/main.yaml``: state cash
floors, stock caps, the CVaR confidence level and the optimizer tolerances are
read from :class:`ExperimentConfig`, never hardcoded here. Budgets are set with
an explicit ``scale`` so the absolute budget of a fixture is hand-computable
(``B = scale * probabilities @ multipliers``).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.portfolio import OptimizationRequest
from cvar_portfolio.risk import BudgetScale, ScenarioMatrix

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

#: Multipliers used by the fixtures; strictly decreasing (low > normal > stress).
MULTIPLIERS = (1.0, 0.8, 0.6)

#: One-hot HMM probability vectors aligned with ``config.states.names``.
LOW = (1.0, 0.0, 0.0)
NORMAL = (0.0, 1.0, 0.0)
STRESS = (0.0, 0.0, 1.0)

#: First scenario date of every fixture window.
START = dt.date(2024, 1, 1)


def main_config() -> ExperimentConfig:
    """Load the frozen main configuration."""
    return load_config(MAIN_CONFIG)


def scenario_matrix(returns: np.ndarray) -> ScenarioMatrix:
    """Wrap a ``(S, N)`` return array in a :class:`ScenarioMatrix`."""
    returns = np.ascontiguousarray(returns, dtype=float)
    window, n_assets = returns.shape
    assets = tuple(f"s{index:03d}" for index in range(n_assets))
    dates = tuple(START + dt.timedelta(days=offset) for offset in range(window))
    return ScenarioMatrix(
        returns=returns,
        dates=dates,
        assets=assets,
        missing_fraction=np.zeros(n_assets),
        valid_assets=np.ones(n_assets, dtype=bool),
        window=window,
        min_valid=0.9,
        as_of_date=dates[-1],
        missing_fill=0.0,
    )


def cash_floor(config: ExperimentConfig, probabilities: tuple[float, ...]) -> float:
    """Probability-weighted cash floor of the configured states."""
    weights = np.asarray(probabilities, dtype=float)
    return float(weights @ np.asarray(config.states.cash_floors, dtype=float))


def stock_cap(config: ExperimentConfig, probabilities: tuple[float, ...]) -> float:
    """Probability-weighted single-stock cap of the configured states."""
    weights = np.asarray(probabilities, dtype=float)
    return float(weights @ np.asarray(config.states.stock_caps, dtype=float))


def make_request(
    config: ExperimentConfig,
    returns: np.ndarray,
    *,
    scores: np.ndarray,
    pre_weights: np.ndarray,
    probabilities: tuple[float, ...] = LOW,
    scale: float = 0.5,
    can_increase: np.ndarray | None = None,
    forced_exit: np.ndarray | None = None,
    gamma: float = 0.5,
    cost_rate: float = 0.001,
    turnover_cap: float = 0.5,
    rho: float = 0.0,
) -> OptimizationRequest:
    """Build an :class:`OptimizationRequest` for one hand-built fixture."""
    returns = np.asarray(returns, dtype=float)
    n_assets = returns.shape[1]
    scenario = scenario_matrix(returns)
    if can_increase is None:
        can_increase = np.ones(n_assets, dtype=bool)
    if forced_exit is None:
        forced_exit = np.zeros(n_assets, dtype=bool)
    probabilities = tuple(float(value) for value in probabilities)
    return OptimizationRequest(
        signal_date=START,
        assets=scenario.assets,
        scores=np.asarray(scores, dtype=float),
        pre_weights=np.asarray(pre_weights, dtype=float),
        can_increase=np.asarray(can_increase, dtype=bool),
        forced_exit=np.asarray(forced_exit, dtype=bool),
        scenarios=scenario,
        probabilities=np.asarray(probabilities, dtype=float),
        budget_scale=BudgetScale(
            scale=scale,
            multipliers=MULTIPLIERS,
            states=config.states.names,
            alpha=config.cvar.alpha,
            scenarios=scenario.window,
            reference_strategy="fixture_reference",
        ),
        multipliers=MULTIPLIERS,
        gamma=gamma,
        cost_rate=cost_rate,
        turnover_cap=turnover_cap,
        config=config,
        rho=rho,
    )


def budget_of(
    config: ExperimentConfig,
    scale: float,
    probabilities: tuple[float, ...] = LOW,
) -> float:
    """Recompute the absolute budget exactly as the optimizer must."""
    weights = np.asarray(probabilities, dtype=float)
    return scale * float(weights @ np.asarray(MULTIPLIERS))


def flat_returns(
    n_assets: int,
    n_scenarios: int,
    *,
    loss: float = 0.0,
    gain: float = 0.001,
) -> np.ndarray:
    """Constant market: scenario 0 loses ``loss``, later rows gain ``gain``."""
    returns = np.full((n_scenarios, n_assets), gain, dtype=float)
    returns[0, :] = -loss
    return returns


def all_cash_pre(n_assets: int) -> np.ndarray:
    """Pre-trade weights of a book that holds only cash."""
    return np.concatenate([np.zeros(n_assets), [1.0]])


def minimal_residuals(config: ExperimentConfig) -> float:
    """Inequality tolerance the brief fixes for non-config residuals."""
    return 1e-6
