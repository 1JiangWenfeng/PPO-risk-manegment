"""Volatility/drawdown rule baseline (design §8.2; plan Stage 2 Task 3).

The rule baseline is the non-learning reference for the market state, and the
last link of the design §8.3 fallback chain when no HMM fit is usable.

Inputs are the two §8.1 market indicators only:

* ``mkt_vol_20`` -- 20-day annualised realised volatility (higher = riskier);
* ``mkt_dd_60`` -- 60-day drawdown ``NAV_t / max(NAV) - 1 <= 0``.

Sign convention
---------------
"Above the 80th percentile" is read in the **risk** direction. A drawdown is a
non-positive number, so a *deeper* drawdown is *smaller*; the risk-scaled
indicator is therefore :data:`DRAWDOWN_RISK = -mkt_dd_60`, and the recorded
thresholds ``dd_risk_p80`` / ``dd_risk_p40`` live on that non-negative scale.
A row is above the drawdown threshold when ``-mkt_dd_60 >= dd_risk_p80``, which
is the same as ``mkt_dd_60 <= -dd_risk_p80``.

State rule (user-confirmed, design §8.2)
----------------------------------------
* ``stress`` -- volatility at/above its 80th percentile **or** risk-scaled
  drawdown at/above its 80th percentile (boundaries inclusive);
* ``low`` -- both indicators at/below their 40th percentiles;
* ``normal`` -- anything else.

Point-in-time contract
----------------------
Thresholds come **only** from the rows strictly before ``as_of_date`` (the
training window; the same boundary the HMM uses) and are then frozen while the
model version emits. Rows at or after ``as_of_date`` therefore never move a
threshold, which is what makes the baseline leak-free. A row whose indicators
are missing is labelled ``unavailable`` with null probabilities -- it is never
silently classified.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import polars as pl

from ..config import RuleBaselineConfig
from ..contracts import COL_SIGNAL_DATE, DataContractError
from ..data.calendar import to_date_expr

__all__ = [
    "COL_RULE_STATE",
    "DRAWDOWN_COLUMN",
    "DRAWDOWN_RISK",
    "MIN_RULE_TRAINING_ROWS",
    "RULE_STATES",
    "RuleBaselineError",
    "RuleConfig",
    "VOLATILITY_COLUMN",
    "rule_probabilities",
]

#: ``config.rule_baseline`` is the only source of thresholds and quantiles.
RuleConfig = RuleBaselineConfig

VOLATILITY_COLUMN = "mkt_vol_20"
DRAWDOWN_COLUMN = "mkt_dd_60"
#: Risk-scaled drawdown: deeper drawdown -> larger positive value.
DRAWDOWN_RISK = f"-{DRAWDOWN_COLUMN}"

COL_RULE_STATE = "rule_state"
PROBABILITY_COLUMNS: tuple[str, ...] = ("p_low", "p_normal", "p_stress")
THRESHOLD_COLUMNS: tuple[str, ...] = (
    "vol_p80",
    "vol_p40",
    "dd_risk_p80",
    "dd_risk_p40",
)
COL_N_RULE_TRAIN_ROWS = "n_rule_train_rows"

RULE_STATES: tuple[str, ...] = ("low", "normal", "stress")
STATE_UNAVAILABLE = "unavailable"

#: A percentile needs at least two observations to be a quantile at all.
MIN_RULE_TRAINING_ROWS = 2

_REQUIRED_COLUMNS: tuple[str, ...] = (
    COL_SIGNAL_DATE,
    VOLATILITY_COLUMN,
    DRAWDOWN_COLUMN,
)


class RuleBaselineError(ValueError):
    """Raised when the training window is too short to define the thresholds."""


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"as_of_date must be an ISO date, got {value!r}") from exc
    raise TypeError(f"as_of_date must be a date, got {type(value).__name__}")


def _finite(column: str) -> pl.Expr:
    return pl.col(column).is_not_null() & pl.col(column).is_finite()


def _one_hot(state: str) -> pl.Expr:
    return (
        pl.when(pl.col(COL_RULE_STATE) == state)
        .then(pl.lit(1.0))
        .when(pl.col(COL_RULE_STATE) == STATE_UNAVAILABLE)
        .then(pl.lit(None, dtype=pl.Float64))
        .otherwise(pl.lit(0.0))
    )


def rule_probabilities(
    history: pl.DataFrame, as_of_date: date, config: RuleConfig
) -> pl.DataFrame:
    """Classify market states with the training-window volatility/drawdown rule.

    Args:
        history: One row per signal date with ``signal_date``,
            :data:`VOLATILITY_COLUMN` and :data:`DRAWDOWN_COLUMN` (the Stage 2
            market feature table). Rows may precede or follow ``as_of_date``.
        as_of_date: First date of the model version. Only rows with
            ``signal_date < as_of_date`` provide thresholds, matching the HMM
            training window.
        config: ``config.rule_baseline`` -- quantiles and the documented rule.

    Returns:
        One row per input signal date (ascending) with the one-hot
        ``p_low`` / ``p_normal`` / ``p_stress``, ``rule_state``, the frozen
        thresholds and ``n_rule_train_rows``. Rows with a missing indicator are
        ``unavailable`` with null probabilities.

    Raises:
        DataContractError: If a required column is missing or a date is
            unparsable.
        RuleBaselineError: If fewer than :data:`MIN_RULE_TRAINING_ROWS` usable
            training rows exist before ``as_of_date``.
        TypeError: If ``history`` is not a Polars DataFrame.
    """
    if not isinstance(history, pl.DataFrame):
        raise TypeError(f"history must be a polars DataFrame, got {type(history).__name__}")
    missing = [column for column in _REQUIRED_COLUMNS if column not in history.columns]
    if missing:
        raise DataContractError(
            "history is missing required column(s): " + ", ".join(missing)
        )
    as_of = _as_date(as_of_date)

    frame = history.select(*_REQUIRED_COLUMNS).with_columns(
        to_date_expr(COL_SIGNAL_DATE).alias(COL_SIGNAL_DATE),
        pl.col(VOLATILITY_COLUMN).cast(pl.Float64, strict=False),
        pl.col(DRAWDOWN_COLUMN).cast(pl.Float64, strict=False),
    )
    if frame[COL_SIGNAL_DATE].null_count():
        raise DataContractError("history contains unparsable signal_date value(s)")

    usable = _finite(VOLATILITY_COLUMN) & _finite(DRAWDOWN_COLUMN)
    training = frame.filter((pl.col(COL_SIGNAL_DATE) < as_of) & usable)
    if training.height < MIN_RULE_TRAINING_ROWS:
        raise RuleBaselineError(
            "the rule baseline needs at least "
            f"{MIN_RULE_TRAINING_ROWS} usable training rows before "
            f"{as_of.isoformat()}, found {training.height}"
        )

    stress_quantile = float(config.stress_quantile) * 100.0
    low_quantile = float(config.low_quantile) * 100.0
    vol_p80, vol_p40 = (
        float(np.percentile(training[VOLATILITY_COLUMN].to_numpy(), quantile))
        for quantile in (stress_quantile, low_quantile)
    )
    dd_risk_p80, dd_risk_p40 = (
        float(np.percentile(-training[DRAWDOWN_COLUMN].to_numpy(), quantile))
        for quantile in (stress_quantile, low_quantile)
    )

    drawdown_risk = -pl.col(DRAWDOWN_COLUMN)
    state = (
        pl.when(~usable)
        .then(pl.lit(STATE_UNAVAILABLE))
        .when(
            (pl.col(VOLATILITY_COLUMN) >= vol_p80) | (drawdown_risk >= dd_risk_p80)
        )
        .then(pl.lit("stress"))
        .when((pl.col(VOLATILITY_COLUMN) <= vol_p40) & (drawdown_risk <= dd_risk_p40))
        .then(pl.lit("low"))
        .otherwise(pl.lit("normal"))
    )

    return (
        frame.with_columns(state.alias(COL_RULE_STATE))
        .with_columns(
            [_one_hot(label).alias(column) for label, column in zip(RULE_STATES, PROBABILITY_COLUMNS, strict=True)]
        )
        .with_columns(
            pl.lit(vol_p80).alias("vol_p80"),
            pl.lit(vol_p40).alias("vol_p40"),
            pl.lit(dd_risk_p80).alias("dd_risk_p80"),
            pl.lit(dd_risk_p40).alias("dd_risk_p40"),
            pl.lit(training.height, dtype=pl.Int64).alias(COL_N_RULE_TRAIN_ROWS),
        )
        .select(
            COL_SIGNAL_DATE,
            *PROBABILITY_COLUMNS,
            COL_RULE_STATE,
            *THRESHOLD_COLUMNS,
            COL_N_RULE_TRAIN_ROWS,
        )
        .sort(COL_SIGNAL_DATE)
    )
