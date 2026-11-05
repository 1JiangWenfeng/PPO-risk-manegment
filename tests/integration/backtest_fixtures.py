"""Synthetic three-asset, four-week market used by the backtest tests.

The fixture is deliberately hand-computable. ``AAA`` rises by 1% every trading
day, ``BBB`` alternates a 1.5% loss with a 0.5% gain, and ``CCC`` oscillates
around flat, so the two selected candidates have a genuine loss tail and the
CVaR budget binds.

Trading days run from 2024-01-02 to 2024-01-29 (20 weekdays). Friday signals on
2024-01-05, 12, 19 and 26 execute on the following Monday, and the backtest
window is 2024-01-08 .. 2024-01-26, so the fixture spans non-trade days, signal
days and execution days. Every price is entered at the day's VWAP, which equals
its close.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from cvar_portfolio.backtest.engine import (
    BacktestInputs,
    StrategySpec,
    reference_daily_returns,
)
from cvar_portfolio.config import ExperimentConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

TRADING_START = dt.date(2024, 1, 2)
WINDOW_START = dt.date(2024, 1, 8)
WINDOW_END = dt.date(2024, 1, 26)
FINAL_EXEC = dt.date(2024, 1, 29)

SIGNAL_DATES = (
    dt.date(2024, 1, 5),
    dt.date(2024, 1, 12),
    dt.date(2024, 1, 19),
    dt.date(2024, 1, 26),
)
WINDOW_SIGNALS = SIGNAL_DATES[1:]

ASSETS = ("AAA", "BBB", "CCC")
MODEL = "ridge_top"
START_PRICES = {"AAA": 10.0, "BBB": 12.0, "CCC": 8.0}
DAILY_RATES = {
    "AAA": (0.010,),
    "BBB": (-0.015, 0.005),
    "CCC": (0.0, 0.002, -0.002),
}
PERCENTILES = {"AAA": 0.9, "BBB": 0.6, "CCC": 0.3}

#: First day ``BBB`` stops printing a close in the stale-price fixture.
STALE_FROM = dt.date(2024, 1, 16)

#: The first day the stale holding is written off (sixth missing close).
ZERO_WRITE_DATE = dt.date(2024, 1, 23)


def trading_days() -> list[dt.date]:
    """Return the 20 weekday trading days of the fixture, ascending."""
    days: list[dt.date] = []
    day = TRADING_START
    while day <= FINAL_EXEC:
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return days


def _price_path(code: str) -> tuple[list[float], list[float]]:
    """Return closes and daily simple returns of one fixture asset."""
    rates = DAILY_RATES[code]
    closes = [START_PRICES[code]]
    returns = [0.0]
    for index in range(1, len(trading_days())):
        rate = daily_rate(code, index)
        returns.append(rate)
        closes.append(closes[-1] * (1.0 + rate))
    return closes, returns


def daily_rate(code: str, index: int) -> float:
    """Simple return of ``code`` on trading-day ``index`` of the fixture."""
    rates = DAILY_RATES[code]
    return 0.0 if index == 0 else rates[(index - 1) % len(rates)]


def panel(*, stale_bbb: bool = False, drift_on: dt.date | None = None) -> pl.DataFrame:
    """Daily panel of the three assets.

    Args:
        stale_bbb: When true, ``BBB`` has no close from :data:`STALE_FROM` on.
        drift_on: When given, every price of that day is multiplied by 1.5, which
            models a shock that happens *after* the preceding signal.
    """
    rows: list[dict[str, object]] = []
    for index, day in enumerate(trading_days()):
        scale = 1.5 if drift_on is not None and day == drift_on else 1.0
        for code in ASSETS:
            closes, returns = _price_path(code)
            close = closes[index] * scale
            print_close = (
                None
                if stale_bbb and code == "BBB" and day >= STALE_FROM
                else close
            )
            rows.append(
                {
                    "ts_code": code,
                    "trade_date": day,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": print_close,
                    "vwap": close,
                    "pct_chg": returns[index] * 100.0,
                    "volume": 1_000_000.0,
                    "amt": close * 1_000_000.0,
                    "turn": 1.0,
                    "y_ret_1d": returns[index],
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "ts_code": pl.String,
            "trade_date": pl.Date,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "vwap": pl.Float64,
            "pct_chg": pl.Float64,
            "volume": pl.Float64,
            "amt": pl.Float64,
            "turn": pl.Float64,
            "y_ret_1d": pl.Float64,
        },
    )


def calendar() -> pl.DataFrame:
    """Trading calendar with Friday signals and next-trading-day execution."""
    days = trading_days()
    nexts = days[1:] + [None]
    return pl.DataFrame(
        {
            "trade_date": days,
            "week_id": [day.isocalendar().week for day in days],
            "is_signal_date": [day.weekday() == 4 for day in days],
            "next_trade_date": nexts,
        },
        schema={
            "trade_date": pl.Date,
            "week_id": pl.Int64,
            "is_signal_date": pl.Boolean,
            "next_trade_date": pl.Date,
        },
    )


def universes() -> pl.DataFrame:
    """Every fixture asset is point-in-time eligible on every signal date."""
    rows = [
        {
            "signal_date": signal,
            "ts_code": code,
            "avg_amt_20": 20_000_000.0,
            "liquidity_rank": rank,
            "eligible": True,
            "exclusion_reason": "",
        }
        for signal in SIGNAL_DATES
        for rank, code in enumerate(ASSETS, start=1)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            "ts_code": pl.String,
            "avg_amt_20": pl.Float64,
            "liquidity_rank": pl.Int64,
            "eligible": pl.Boolean,
            "exclusion_reason": pl.String,
        },
    )


def scores() -> pl.DataFrame:
    """Descending score percentiles ``AAA > BBB > CCC`` on every signal date."""
    rows = [
        {
            "signal_date": signal,
            "ts_code": code,
            "model_id": MODEL,
            "score": PERCENTILES[code],
            "rank": rank,
            "score_percentile": PERCENTILES[code],
        }
        for signal in SIGNAL_DATES
        for rank, code in enumerate(ASSETS, start=1)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            "ts_code": pl.String,
            "model_id": pl.String,
            "score": pl.Float64,
            "rank": pl.Int64,
            "score_percentile": pl.Float64,
        },
    )


def regime() -> pl.DataFrame:
    """Certain ``normal`` HMM state on every signal date.

    The rule baseline columns are the opposite one-hot (``low``), so
    ``regime_source="rule"`` and the default HMM arm produce measurably
    different budgets.
    """
    rows = [
        {
            "signal_date": signal,
            "model_source": "hmm",
            "model_id": "hmm_v1",
            "p_low": 0.0,
            "p_normal": 1.0,
            "p_stress": 0.0,
            "rule_p_low": 1.0,
            "rule_p_normal": 0.0,
            "rule_p_stress": 0.0,
        }
        for signal in SIGNAL_DATES
    ]
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            "model_source": pl.String,
            "model_id": pl.String,
            "p_low": pl.Float64,
            "p_normal": pl.Float64,
            "p_stress": pl.Float64,
            "rule_p_low": pl.Float64,
            "rule_p_normal": pl.Float64,
            "rule_p_stress": pl.Float64,
        },
    )


def backtest_config(base: ExperimentConfig | None = None) -> ExperimentConfig:
    """Main configuration with a short CVaR window and room for two holdings."""
    config = load_config(MAIN_CONFIG) if base is None else base
    return replace(
        config,
        cvar=replace(config.cvar, alpha=0.75, scenarios=6),
        states=replace(
            config.states,
            cash_floors=(0.0, 0.05, 0.10),
            stock_caps=(0.60, 0.50, 0.45),
        ),
    )


def strategy(**overrides: object) -> StrategySpec:
    """The benchmark strategy of the fixture: top-2 scores, hard CVaR."""
    values: dict[str, object] = {
        "name": "fixture_scores_hard",
        "alpha_model": MODEL,
        "score_mode": "scores",
        "method": "hard",
        "rho": 0.0,
        "dynamic_budget": True,
        "static_state": None,
        "multipliers": None,
        "gamma": 0.5,
        "candidates": 2,
        "cost_rate": 0.001,
        "turnover_cap": 1.0,
    }
    values.update(overrides)
    return StrategySpec(**values)  # type: ignore[arg-type]


def reference_series() -> tuple[np.ndarray, tuple[dt.date, ...]]:
    """Reference returns of the fixture's own Top-2 equal-weight basket."""
    days = tuple(day for day in trading_days() if day <= WINDOW_END)
    returns = reference_daily_returns(
        panel(),
        calendar(),
        scores(),
        start=TRADING_START,
        end=WINDOW_END,
        candidates=2,
        model=MODEL,
    )
    return returns, days


_DEFAULT_REFERENCE = object()


def inputs(
    *,
    stale_bbb: bool = False,
    drift_on: dt.date | None = None,
    reference_returns: np.ndarray | None | object = _DEFAULT_REFERENCE,
    panel_frame: pl.DataFrame | None = None,
) -> BacktestInputs:
    """Build the engine inputs of the fixture.

    ``reference_returns`` defaults to the fixture's own reference series; pass
    ``None`` explicitly to exercise the rejection of a missing series.
    """
    returns, dates = reference_series()
    if reference_returns is not _DEFAULT_REFERENCE:
        returns = reference_returns  # type: ignore[assignment]
    frame = (
        panel(stale_bbb=stale_bbb, drift_on=drift_on)
        if panel_frame is None
        else panel_frame
    )
    return BacktestInputs(
        panel=frame,
        calendar=calendar(),
        universes=universes(),
        scores=scores(),
        regime=regime(),
        start=WINDOW_START,
        end=WINDOW_END,
        reference_returns=returns,  # type: ignore[arg-type]
        reference_dates=dates,
    )
