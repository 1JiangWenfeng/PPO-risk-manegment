"""Daily valuation and weekly walk-forward backtest engine (design §6, §13).

The engine owns the timeline. For every signal date ``T`` of the weekly calendar
it marks the book at ``T``'s close, builds one optimisation request from data
dated on or before ``T`` only, solves it, executes the target on ``T``'s
``next_trade_date`` at that day's VWAP, and keeps valuing the book at every
close until the next execution.

Leakage guard
-------------
The signal path never touches a raw table. It receives an :class:`AsOfView`,
which exposes one frame per input sliced to ``date <= as_of`` and raises
:class:`LeakageError` when asked for a later date. Execution prices are read from
the raw tables by :func:`_execution_snapshot`, which runs only on the execution
day, so "the decision cannot see the execution day" is a property of the call
graph rather than of reviewer discipline.

Valuation and staleness
-----------------------
``nav_t = cash_t + sum(shares_i * price_i(t))``. A holding without a usable close
carries its last known price for at most :data:`MAX_STALE_TRADING_DAYS`
consecutive trading days; on the next one the position is written to zero and
the code is recorded in ``daily.zero_written`` (design §13.2).

The book is self-financing: cash only changes in an execution, and the executor
guarantees it never goes negative. ``daily_return`` is ``nav_t / nav_{t-1} - 1``,
so an execution day's return already includes the costs charged that day.

Budget scale
------------
The CVaR budget is ``state_weighted_budget(probabilities, m, multipliers)`` where
``m`` is the median rolling CVaR of the reference strategy over training data
only (design §11.3). ``m`` is read strictly before the retrain date of the
signal's month and frozen for that month (:attr:`StrategySpec.scale_refit`), and
:attr:`BacktestInputs.scale_history_end` caps the window so a validation fold
never calibrates on its own evaluation period. Each signal date records the
scale, its last observation and its row count in the ``cvar_audit`` frame.

Fallbacks
---------
A signal date without a usable score is not treated as "hold cash": the book is
left untouched, the solve log records ``solver_status="no_signal_data"`` with the
cause, and the CVaR audit records the budget without target or actual CVaR
(design §18).
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

from ..config import ExperimentConfig
from ..contracts import (
    ACTUAL_WEIGHT_COLUMNS,
    COL_ACTUAL_WEIGHT,
    COL_AMT,
    COL_BUDGET,
    COL_CAN_INCREASE,
    COL_CASH,
    COL_CASH_FLOOR,
    COL_CASH_WEIGHT,
    COL_CLOSE,
    COL_COST,
    COL_CVAR_BUDGET,
    COL_CVAR_BUDGET_VIOLATION,
    COL_CVAR_RESIDUAL,
    COL_ELIGIBLE,
    COL_EXEC_DATE,
    COL_FILLED_NOTIONAL,
    COL_FILLED_WEIGHT,
    COL_FILL_STATUS,
    COL_GAMMA,
    COL_GROSS_EXPOSURE,
    COL_IS_INCUMBENT,
    COL_IS_SIGNAL_DATE,
    COL_IS_STALE,
    COL_NAV,
    COL_NEXT_TRADE_DATE,
    COL_OBJECTIVE_VALUE,
    COL_PCT_CHG,
    COL_SCORE_PERCENTILE,
    COL_SHARES,
    COL_SIDE,
    COL_SIGNAL_DATE,
    COL_SOLVER_STATUS,
    COL_STOCK_CAP,
    COL_TARGET_WEIGHT,
    COL_TRADE_DATE,
    COL_TS_CODE,
    COL_TURNOVER,
    COL_UNFILLED_NOTIONAL,
    COL_VOLUME,
    COL_VWAP,
    LEDGER_TRADE_COLUMNS,
    SOLVE_LOG_COLUMNS,
    TARGET_WEIGHT_COLUMNS,
    ArtifactManifest,
)
from ..portfolio import (
    OptimizationRequest,
    OptimizationResult,
    solve_with_relaxation,
)
from ..regime.walkforward import RULE_PROBABILITY_COLUMNS
from ..risk import (
    BudgetGrid,
    ScenarioMatrix,
    build_scenarios,
    calibrate_budget_scale,
    empirical_cvar,
    state_weighted_budget,
)
from .execution import (
    ExecutionResult,
    ExecutionSnapshot,
    TargetWeights,
    execute_targets,
    position_table,
    trade_table,
)
from .ledger import CASH, PortfolioLedger, Position

__all__ = [
    "AsOfView",
    "BacktestArtifacts",
    "BacktestInputs",
    "LeakageError",
    "NO_SIGNAL_STATUS",
    "ReferenceSeries",
    "SignalPlan",
    "StrategySpec",
    "plan_signal",
    "reference_daily_returns",
    "run_backtest",
]

#: Consecutive missing-close trading days a holding may carry its last price.
MAX_STALE_TRADING_DAYS: Final = 5

#: Unit cash the book starts with on the first trading day of the window.
INITIAL_CASH: Final = 1.0

#: State probability columns of the Stage 2 regime artifact (design §8.1).
_STATE_PROBABILITY_COLUMNS: Final[tuple[str, ...]] = (
    "p_low",
    "p_normal",
    "p_stress",
)

#: Stage 2 / Stage 3 artifact columns the engine reads by name.
_COL_MODEL_SOURCE = "model_source"
_COL_MODEL_ID = "model_id"

#: Preferred regime source; a table carrying only one source is accepted as is.
_HMM_SOURCE: Final = "hmm"
#: Regime arms the engine can read: the HMM probabilities or the rule baseline.
_REGIME_SOURCES: Final[tuple[str, ...]] = ("hmm", "rule")

_SCORE_MODES: Final[tuple[str, ...]] = ("scores", "equal_weight")
_METHODS: Final[tuple[str, ...]] = ("hard", "soft")
_SCALE_REFITS: Final[tuple[str, ...]] = ("monthly", "weekly")

#: Solve-log status of a signal date without usable scores (design §18).
NO_SIGNAL_STATUS: Final = "no_signal_data"

_DAILY_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_TRADE_DATE: pl.Date,
    COL_NAV: pl.Float64,
    "daily_return": pl.Float64,
    COL_CASH: pl.Float64,
    COL_GROSS_EXPOSURE: pl.Float64,
    COL_COST: pl.Float64,
    COL_IS_SIGNAL_DATE: pl.Boolean,
    "stale_positions": pl.Int64,
    "zero_written": pl.List(pl.String),
}

_TARGET_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_TS_CODE: pl.String,
    COL_TARGET_WEIGHT: pl.Float64,
    COL_CASH_WEIGHT: pl.Float64,
    COL_IS_INCUMBENT: pl.Boolean,
    COL_CAN_INCREASE: pl.Boolean,
    COL_CASH_FLOOR: pl.Float64,
    COL_STOCK_CAP: pl.Float64,
    COL_BUDGET: pl.Float64,
    COL_GAMMA: pl.Float64,
    COL_SOLVER_STATUS: pl.String,
}

_SOLVE_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_SOLVER_STATUS: pl.String,
    "backend": pl.String,
    COL_OBJECTIVE_VALUE: pl.Float64,
    COL_CVAR_BUDGET: pl.Float64,
    COL_CVAR_BUDGET_VIOLATION: pl.Float64,
    COL_CVAR_RESIDUAL: pl.Float64,
    COL_TURNOVER: pl.Float64,
    "weight_sum_residual": pl.Float64,
    "fallback_reason": pl.String,
}

_ACTUAL_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_TRADE_DATE: pl.Date,
    COL_TS_CODE: pl.String,
    COL_ACTUAL_WEIGHT: pl.Float64,
    COL_SHARES: pl.Float64,
    COL_CLOSE: pl.Float64,
    COL_IS_STALE: pl.Boolean,
}

_TRADE_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_EXEC_DATE: pl.Date,
    COL_TS_CODE: pl.String,
    COL_SIDE: pl.String,
    COL_TARGET_WEIGHT: pl.Float64,
    COL_VWAP: pl.Float64,
    COL_VOLUME: pl.Float64,
    COL_AMT: pl.Float64,
    COL_FILLED_NOTIONAL: pl.Float64,
    COL_FILLED_WEIGHT: pl.Float64,
    COL_UNFILLED_NOTIONAL: pl.Float64,
    COL_COST: pl.Float64,
    COL_FILL_STATUS: pl.String,
}

_AUDIT_SCHEMA: Final[dict[str, pl.DataType]] = {
    COL_SIGNAL_DATE: pl.Date,
    COL_BUDGET: pl.Float64,
    "target_cvar": pl.Float64,
    "actual_cvar": pl.Float64,
    "target_violation": pl.Float64,
    "actual_violation": pl.Float64,
    "scale": pl.Float64,
    "scale_as_of": pl.Date,
    "scale_rows": pl.Int64,
}


class LeakageError(RuntimeError):
    """Raised when an as-of view is asked for data dated after its ``as_of``."""


# --------------------------------------------------------------------------- #
# Input description
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class StrategySpec:
    """One named backtest configuration of the four primary strategies.

    Attributes:
        name: Short identifier used in the artifact manifest path.
        alpha_model: ``model_id`` value selecting rows of the score table.
        score_mode: ``"scores"`` uses ``score_percentile`` as the objective
            weight; ``"equal_weight"`` assigns ``1.0`` to every new candidate.
        method: ``"hard"`` or ``"soft"`` CVaR arm.
        rho: Soft-arm penalty per unit of budget excess; ignored when hard.
        dynamic_budget: ``True`` takes the probabilities of the regime table;
            ``False`` uses a one-hot on ``static_state``.
        static_state: State name of the static arm; required when
            ``dynamic_budget`` is ``False``.
        multipliers: State budget multipliers in ``(low, normal, stress)``
            order, or ``None`` to take the first triple the config grid admits.
        gamma: Ridge penalty of the objective.
        candidates: Number of ranked candidates entering the optimizer.
        cost_rate: Per-side cost rate charged on actual traded notional.
        turnover_cap: Maximum ``0.5 * sum(abs(weight change))`` including cash.
        scale_refit: ``"monthly"`` fits the CVaR budget scale once at the first
            signal date of each calendar month and freezes it for the rest of
            that month (design §11.3, ``folds.monthly_retrain``); ``"weekly"``
            re-fits it at every signal date.
        regime_source: ``"hmm"`` reads ``p_low``/``p_normal``/``p_stress``,
            ``"rule"`` reads the parallel volatility-drawdown rule arm
            ``rule_p_low``/``rule_p_normal``/``rule_p_stress`` of the same
            regime row (design §14.2). Ignored when ``dynamic_budget`` is
            ``False``.
    """

    name: str
    alpha_model: str
    score_mode: str
    method: str
    rho: float
    dynamic_budget: bool
    static_state: str | None
    multipliers: tuple[float, float, float] | None
    gamma: float
    candidates: int
    cost_rate: float
    turnover_cap: float
    scale_refit: str = "monthly"
    regime_source: str = _HMM_SOURCE

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.alpha_model, str) or not self.alpha_model:
            raise ValueError(
                f"alpha_model must be a non-empty string, got {self.alpha_model!r}"
            )
        if self.score_mode not in _SCORE_MODES:
            raise ValueError(
                f"score_mode must be one of {_SCORE_MODES}, got {self.score_mode!r}"
            )
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {self.method!r}")
        if self.scale_refit not in _SCALE_REFITS:
            raise ValueError(
                f"scale_refit must be one of {_SCALE_REFITS}, got "
                f"{self.scale_refit!r}"
            )
        if not isinstance(self.regime_source, str):
            raise TypeError(
                "regime_source must be a string, got "
                f"{type(self.regime_source).__name__}"
            )
        if self.regime_source not in _REGIME_SOURCES:
            raise ValueError(
                f"regime_source must be one of {_REGIME_SOURCES}, got "
                f"{self.regime_source!r}"
            )
        if isinstance(self.candidates, bool) or not isinstance(self.candidates, int):
            raise TypeError(
                f"candidates must be an int, got {type(self.candidates).__name__}"
            )
        if self.candidates < 1:
            raise ValueError(f"candidates must be positive, got {self.candidates}")
        for name in ("rho", "gamma", "cost_rate", "turnover_cap"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {value}")
            object.__setattr__(self, name, value)
        if not 0.0 < self.turnover_cap <= 1.0:
            raise ValueError(f"turnover_cap must be in (0, 1], got {self.turnover_cap}")
        if not self.dynamic_budget and not self.static_state:
            raise ValueError("static_state is required when dynamic_budget is False")
        if self.multipliers is not None:
            values = tuple(float(value) for value in self.multipliers)
            if len(values) != len(_STATE_PROBABILITY_COLUMNS):
                raise ValueError(
                    f"multipliers must hold one value per market state, got {values}"
                )
            if not all(np.isfinite(value) and value > 0.0 for value in values):
                raise ValueError(
                    f"multipliers must be positive and finite, got {values}"
                )
            object.__setattr__(self, "multipliers", values)


@dataclass(frozen=True, slots=True)
class BacktestInputs:
    """Every table the engine reads, plus the window and the reference series.

    Attributes:
        panel: Daily panel whose ``trade_date`` is a ``Date``; ``y_ret_1d`` is
            present but never read.
        calendar: ``trade_date, week_id, is_signal_date, next_trade_date``.
        universes: Weekly point-in-time eligibility per signal date.
        scores: Stage 3 score table; rows are selected by ``model_id``.
        regime: Stage 2 state-probability table.
        start: First trading day of the backtest window (inclusive).
        end: Last trading day of the window (inclusive). A signal dated on
            ``end`` still executes on its ``next_trade_date``, which then
            becomes the final daily row.
        reference_returns: Daily returns of the reference strategy that
            calibrates the budget scale. ``None`` is rejected: inventing a scale
            would silently fabricate the risk budget.
        reference_dates: Trade dates of ``reference_returns``. When ``None`` the
            series is the trailing block of calendar trading days ending on the
            last trading day strictly before ``start``.
        scale_history_end: Latest date the budget scale may read, exclusive.
            ``None`` lets the scale expand up to each retrain date. On top of
            this cap the engine always bounds a validation signal at its fold's
            ``validate_start``, so a fold's budget is fitted on its training
            window only (design §11.3); the input remains for callers that price
            a single boundary (Stage 5 passes a fold's ``train_end``).
    """

    panel: pl.DataFrame
    calendar: pl.DataFrame
    universes: pl.DataFrame
    scores: pl.DataFrame
    regime: pl.DataFrame
    start: dt.date
    end: dt.date
    reference_returns: np.ndarray | None = None
    reference_dates: tuple[dt.date, ...] | None = None
    scale_history_end: dt.date | None = None

    def __post_init__(self) -> None:
        for name in ("panel", "calendar", "universes", "scores", "regime"):
            if not isinstance(getattr(self, name), pl.DataFrame):
                raise TypeError(f"{name} must be a polars DataFrame")
        for name in ("start", "end", "scale_history_end"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
                raise TypeError(f"{name} must be a date, got {type(value).__name__}")
        if self.start > self.end:
            raise ValueError(
                f"start must not be after end, got {self.start} vs {self.end}"
            )
        if self.reference_dates is not None:
            dates = tuple(self.reference_dates)
            for value in dates:
                if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
                    raise TypeError(
                        "reference_dates must hold dates, got "
                        f"{type(value).__name__}"
                    )
            object.__setattr__(self, "reference_dates", dates)


@dataclass(frozen=True, slots=True)
class BacktestArtifacts:
    """Every audit table of one run plus its content-hashed manifest."""

    daily: pl.DataFrame
    targets: pl.DataFrame
    actuals: pl.DataFrame
    trades: pl.DataFrame
    solves: pl.DataFrame
    cvar_audit: pl.DataFrame
    manifest: ArtifactManifest


# --------------------------------------------------------------------------- #
# As-of view
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _Tables:
    """The raw inputs, held by the engine and never handed to a strategy."""

    panel: pl.DataFrame
    calendar: pl.DataFrame
    universes: pl.DataFrame
    scores: pl.DataFrame
    regime: pl.DataFrame


@dataclass(frozen=True, slots=True)
class AsOfView:
    """Point-in-time slice of every input table at one ``as_of`` date.

    Each accessor returns only the rows dated on or before the requested
    ``as_of``, which defaults to the view's own date. Asking for a later date
    raises :class:`LeakageError`; a view can be narrowed with :meth:`at` but
    never widened, so a strategy holding a view of ``T`` has no path to the
    execution day's data.
    """

    _tables: _Tables
    as_of: dt.date

    def __post_init__(self) -> None:
        if isinstance(self.as_of, dt.datetime) or not isinstance(self.as_of, dt.date):
            raise TypeError(f"as_of must be a date, got {type(self.as_of).__name__}")

    @classmethod
    def from_inputs(cls, inputs: BacktestInputs, as_of: dt.date) -> "AsOfView":
        """Return the view of ``inputs`` fixed at ``as_of``.

        This is the only public constructor: the raw tables it wraps stay
        private, so caller code cannot bypass the date filter by reaching for
        the frames directly.
        """
        return cls(
            _Tables(
                panel=inputs.panel,
                calendar=inputs.calendar,
                universes=inputs.universes,
                scores=inputs.scores,
                regime=inputs.regime,
            ),
            as_of,
        )

    def at(self, as_of: dt.date) -> "AsOfView":
        """Return an earlier-or-equal view; a later date is rejected."""
        return AsOfView(self._tables, self._guard(as_of))

    def _guard(self, as_of: dt.date | None) -> dt.date:
        if as_of is None:
            return self.as_of
        if isinstance(as_of, dt.datetime) or not isinstance(as_of, dt.date):
            raise TypeError(f"as_of must be a date, got {type(as_of).__name__}")
        if as_of > self.as_of:
            raise LeakageError(
                f"this view is fixed at {self.as_of.isoformat()} and cannot "
                f"expose data dated {as_of.isoformat()}"
            )
        return as_of

    @staticmethod
    def _restrict(frame: pl.DataFrame, column: str, as_of: dt.date) -> pl.DataFrame:
        if column not in frame.columns:
            raise ValueError(
                f"table has no {column!r} column; the as-of filter cannot apply"
            )
        return frame.filter(pl.col(column) <= as_of)

    def panel(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Daily panel rows with ``trade_date <= as_of``."""
        return self._restrict(self._tables.panel, COL_TRADE_DATE, self._guard(as_of))

    def calendar(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Calendar rows with ``trade_date <= as_of``."""
        return self._restrict(
            self._tables.calendar, COL_TRADE_DATE, self._guard(as_of)
        )

    def universes(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Universe rows with ``signal_date <= as_of``."""
        return self._restrict(
            self._tables.universes, COL_SIGNAL_DATE, self._guard(as_of)
        )

    def scores(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Score rows with ``signal_date <= as_of``."""
        return self._restrict(self._tables.scores, COL_SIGNAL_DATE, self._guard(as_of))

    def regime(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Regime rows with ``signal_date <= as_of``."""
        return self._restrict(self._tables.regime, COL_SIGNAL_DATE, self._guard(as_of))

    @staticmethod
    def _restrict_on(
        frame: pl.DataFrame, column: str, as_of: dt.date
    ) -> pl.DataFrame:
        """Rows dated exactly on ``as_of`` -- a strict subset of ``<= as_of``."""
        if column not in frame.columns:
            raise ValueError(
                f"table has no {column!r} column; the as-of filter cannot apply"
            )
        return frame.filter(pl.col(column) == as_of)

    def universes_on(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Universe rows dated exactly ``as_of``."""
        return self._restrict_on(
            self._tables.universes, COL_SIGNAL_DATE, self._guard(as_of)
        )

    def scores_on(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Score rows dated exactly ``as_of``."""
        return self._restrict_on(
            self._tables.scores, COL_SIGNAL_DATE, self._guard(as_of)
        )

    def regime_on(self, as_of: dt.date | None = None) -> pl.DataFrame:
        """Regime rows dated exactly ``as_of``."""
        return self._restrict_on(
            self._tables.regime, COL_SIGNAL_DATE, self._guard(as_of)
        )


class _DailyValues:
    """Per-day ``code -> value`` lookups over one panel column.

    The requested rows are partitioned once and each day's mapping is built on
    first use. A five-year window therefore never materialises millions of
    Python dictionary entries; its per-day data stays in Polars buffers until
    the day is actually read.
    """

    __slots__ = ("_frames", "_column", "_day", "_mapping")

    def __init__(
        self, frames: Mapping[dt.date, pl.DataFrame], column: str
    ) -> None:
        self._frames = frames
        self._column = column
        self._day: dt.date | None = None
        self._mapping: dict[str, float] = {}

    @classmethod
    def from_panel(
        cls, panel: pl.DataFrame, column: str, days: Sequence[dt.date]
    ) -> "_DailyValues":
        """Partition the usable ``column`` values of ``days`` by trading day."""
        wanted = list(dict.fromkeys(days))
        frame = (
            panel.filter(pl.col(COL_TRADE_DATE).is_in(wanted))
            .select(
                pl.col(COL_TRADE_DATE),
                pl.col(COL_TS_CODE),
                pl.col(column).cast(pl.Float64, strict=False).alias(column),
            )
            .filter(pl.col(column).is_finite() & (pl.col(column) > 0.0))
        )
        if frame.height == 0:
            return cls({}, column)
        partitions = frame.partition_by(COL_TRADE_DATE, as_dict=True)
        return cls({key[0]: value for key, value in partitions.items()}, column)

    def day(self, day: dt.date) -> Mapping[str, float]:
        """Usable values of ``day``; empty when the day has no usable row."""
        if self._day == day:
            return self._mapping
        frame = self._frames.get(day)
        mapping = (
            {}
            if frame is None
            else dict(
                zip(
                    frame[COL_TS_CODE].to_list(),
                    frame[self._column].to_list(),
                    strict=True,
                )
            )
        )
        self._day = day
        self._mapping = mapping
        return mapping



# --------------------------------------------------------------------------- #
# Reference scale series
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ReferenceSeries:
    """Dated daily returns of the reference strategy behind the budget scale.

    :meth:`before` is the only way the engine reads the series, so the scale of
    a signal dated ``T`` can never be calibrated on an observation dated ``T``
    or later.
    """

    returns: np.ndarray
    dates: tuple[dt.date, ...]

    def __post_init__(self) -> None:
        values = np.asarray(self.returns, dtype=float)
        if values.ndim != 1:
            raise ValueError(f"returns must be 1-D, got shape {values.shape}")
        if values.size == 0:
            raise ValueError("the reference return series is empty")
        if not np.isfinite(values).all():
            raise ValueError("reference returns must be finite")
        dates = tuple(self.dates)
        if len(dates) != values.size:
            raise ValueError(
                f"dates must hold one entry per return ({values.size}), got "
                f"{len(dates)}"
            )
        if any(
            later <= earlier for earlier, later in zip(dates, dates[1:], strict=False)
        ):
            raise ValueError("reference dates must be strictly ascending")
        object.__setattr__(self, "returns", values)
        object.__setattr__(self, "dates", dates)

    def before(self, day: dt.date) -> tuple[np.ndarray, tuple[dt.date, ...]]:
        """Return the observations dated strictly before ``day``."""
        keep = [index for index, value in enumerate(self.dates) if value < day]
        if not keep:
            return np.empty(0), ()
        stop = keep[-1] + 1
        return self.returns[:stop], self.dates[:stop]


def _reference_series(inputs: BacktestInputs) -> ReferenceSeries:
    """Build the reference series, deriving its dates when none are given."""
    if inputs.reference_returns is None:
        raise ValueError(
            "reference_returns is required: the CVaR budget scale is calibrated "
            "on the reference strategy, and a fallback would fabricate it"
        )
    returns = np.asarray(inputs.reference_returns, dtype=float)
    if inputs.reference_dates is not None:
        return ReferenceSeries(returns=returns, dates=inputs.reference_dates)
    trading = sorted(set(_date_values(inputs.calendar, COL_TRADE_DATE)))
    before = [day for day in trading if day < inputs.start]
    if len(before) < returns.size:
        raise ValueError(
            f"reference_returns holds {returns.size} observation(s) but only "
            f"{len(before)} trading day(s) precede {inputs.start}; pass "
            "reference_dates to place the series explicitly"
        )
    dates = tuple(before[-returns.size :]) if returns.size else ()
    return ReferenceSeries(returns=returns, dates=dates)


def _date_values(frame: pl.DataFrame, column: str) -> list[dt.date]:
    """Return the values of a date column, rejecting anything else."""
    if column not in frame.columns:
        raise ValueError(f"table has no {column!r} column")
    values = frame[column].to_list()
    for value in values:
        if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
            raise TypeError(
                f"{column} must hold dates, got {type(value).__name__}; parse the "
                "artifact before backtesting"
            )
    return values


def _positive(value: object) -> float | None:
    """Return ``value`` when it is a finite positive number, else ``None``."""
    if value is None:
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0.0:
        return None
    return number


def _mark(
    known: Mapping[str, float],
    price: float | None,
    code: str,
    stale_days: int,
) -> float:
    """Price of ``code``: fresh, else its last known price, else zero.

    ``stale_days`` counts trading days since the last fresh mark. The last known
    price is carried for :data:`MAX_STALE_TRADING_DAYS` days only; after that the
    holding is worth zero, exactly as :func:`_mark_to_close` writes it off.
    """
    if price is not None:
        return price
    if stale_days > MAX_STALE_TRADING_DAYS:
        return 0.0
    return known.get(code, 0.0)


# --------------------------------------------------------------------------- #
# Reference strategy returns (design §11.3)
# --------------------------------------------------------------------------- #
def _require_columns(frame: pl.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required column(s): {missing}")


def _top_codes(
    scores: pl.DataFrame, model: str, signal_date: dt.date, count: int
) -> tuple[str, ...]:
    """Return the ``count`` best-scored codes of one signal date."""
    frame = scores.filter(
        (pl.col(COL_SIGNAL_DATE) == signal_date) & (pl.col(_COL_MODEL_ID) == model)
    ).drop_nulls([COL_SCORE_PERCENTILE])
    ranked = frame.sort(
        [COL_SCORE_PERCENTILE, COL_TS_CODE], descending=[True, False]
    )
    return tuple(ranked[COL_TS_CODE].head(count).to_list())


def reference_daily_returns(
    panel: pl.DataFrame,
    calendar: pl.DataFrame,
    scores: pl.DataFrame,
    *,
    start: dt.date,
    end: dt.date,
    candidates: int,
    model: str,
) -> np.ndarray:
    """Daily returns of the fixed-factor Top-N equal-weight reference strategy.

    Every signal date holds the ``candidates`` assets with the highest
    ``score_percentile`` of ``model``; the basket is entered, and later
    rebalanced, at the next trading day's VWAP and valued at each close until
    the next rebalance. Costs, lot sizes and eligibility screens are ignored --
    this series only calibrates the scale of the CVaR budget (design §11.3).

    An execution whose signal predates ``start`` is included when it lands
    inside the window, so the series does not start with avoidable cash days.

    Args:
        panel: Daily panel with ``ts_code, trade_date, close, vwap``.
        calendar: Trading calendar with ``is_signal_date, next_trade_date``.
        scores: Score table; rows are selected by ``signal_date`` and
            ``model_id``.
        start: First trading day of the valued window (inclusive).
        end: Last trading day of the valued window (inclusive).
        candidates: Basket size (the design's 50).
        model: ``model_id`` of the fixed-factor baseline.

    Returns:
        One daily return per trading day of ``[start, end]``, ascending. Golden
        cash days before the first execution contribute ``0.0``. Every value
        uses only the row of the day it marks, so the series cannot encode later
        information.

    Raises:
        ValueError: If the window holds no trading day, ``candidates`` is not
            positive, or a required column is missing.
    """
    if isinstance(candidates, bool) or not isinstance(candidates, int):
        raise TypeError(f"candidates must be an int, got {type(candidates).__name__}")
    if candidates < 1:
        raise ValueError(f"candidates must be positive, got {candidates}")
    if start > end:
        raise ValueError(f"start must not be after end, got {start} vs {end}")
    if not isinstance(panel, pl.DataFrame):
        raise TypeError("panel must be a polars DataFrame")
    _require_columns(panel, (COL_TS_CODE, COL_TRADE_DATE, COL_CLOSE, COL_VWAP), "panel")
    _require_columns(calendar, (COL_TRADE_DATE, COL_IS_SIGNAL_DATE), "calendar")
    _require_columns(
        scores, (COL_SIGNAL_DATE, COL_TS_CODE, _COL_MODEL_ID, COL_SCORE_PERCENTILE),
        "scores",
    )

    ordered = calendar.sort(COL_TRADE_DATE)
    trading = _date_values(ordered, COL_TRADE_DATE)
    days = [day for day in trading if start <= day <= end]
    if not days:
        raise ValueError(f"the calendar holds no trading day between {start} and {end}")
    next_of = dict(
        zip(trading, ordered[COL_NEXT_TRADE_DATE].to_list(), strict=True)
    )
    signal_flags = dict(
        zip(trading, ordered[COL_IS_SIGNAL_DATE].to_list(), strict=True)
    )
    signals = [day for day in trading if signal_flags[day]]
    in_window = [day for day in signals if start <= day <= end]
    earlier = [day for day in signals if day < start]
    if earlier:
        in_window.insert(0, earlier[-1])

    picks: dict[dt.date, tuple[str, ...]] = {}
    for signal_date in in_window:
        exec_date = next_of.get(signal_date)
        if exec_date is None or not start <= exec_date <= end:
            continue
        codes = _top_codes(scores, model, signal_date, candidates)
        if codes:
            picks[exec_date] = codes

    needed = sorted(set(days) | set(picks))
    closes = _DailyValues.from_panel(panel, COL_CLOSE, needed)
    vwaps = _DailyValues.from_panel(panel, COL_VWAP, needed)

    known: dict[str, float] = {}
    fresh_at: dict[str, int] = {}
    shares: dict[str, float] = {}
    cash = 1.0
    value = 1.0
    returns: list[float] = []
    for index, day in enumerate(days):
        if day in picks:
            vwap_day = vwaps.day(day)
            held = cash + sum(
                quantity
                * _mark(
                    known,
                    vwap_day.get(code),
                    code,
                    index - fresh_at.get(code, index),
                )
                for code, quantity in shares.items()
            )
            basket = picks[day]
            slot = held / float(len(basket))
            shares = {}
            fresh_at = {}
            cash = 0.0
            for code in basket:
                price = vwap_day.get(code)
                if price is None:
                    cash += slot
                    continue
                shares[code] = slot / price
                known[code] = price
                fresh_at[code] = index
            value = held
        close_day = closes.day(day) if shares else {}
        total = cash
        for code in list(shares):
            price = close_day.get(code)
            if price is not None:
                known[code] = price
                fresh_at[code] = index
            if index - fresh_at.get(code, index) > MAX_STALE_TRADING_DAYS:
                # Written to zero for good, like the daily valuation (design §13.2).
                shares.pop(code)
                continue
            total += shares[code] * known[code]
        returns.append(total / value - 1.0)
        value = total
    return np.asarray(returns, dtype=float)


# --------------------------------------------------------------------------- #
# Signal construction
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SignalPlan:
    """One signal date's optimisation input, or the reason there is none.

    ``request`` is ``None`` when the date has no usable score for the requested
    model (:attr:`no_signal`), or when it has neither a valid candidate nor an
    incumbent (an all-cash book with nothing eligible); ``budget`` and
    ``probabilities`` are still reported so the audit trail stays complete.

    Attributes:
        as_of: Signal date.
        request: Optimisation request, or ``None``.
        assets: Optimisation variables in request order.
        budget: State-weighted CVaR budget of the date.
        probabilities: State probabilities used.
        reason: Human-readable cause; the solve log's ``fallback_reason``.
        no_signal: True when the date has no usable score (design §18), so the
            caller must hold the actual book instead of trading.
        scale: Budget scale ``m`` used, and the window it was fitted on.
        scale_as_of: Last reference date the scale reads.
        scale_rows: Number of reference observations the scale reads.
    """

    as_of: dt.date
    request: OptimizationRequest | None
    assets: tuple[str, ...]
    budget: float
    probabilities: np.ndarray
    reason: str
    no_signal: bool = False
    scale: float = 0.0
    scale_as_of: dt.date | None = None
    scale_rows: int = 0


def _probabilities(
    view: AsOfView, strategy: StrategySpec, config: ExperimentConfig
) -> np.ndarray:
    """State probabilities at ``view.as_of``: the HMM, the rule arm or a one-hot.

    With ``dynamic_budget`` the vector comes from the regime table of the
    signal date. ``strategy.regime_source`` selects the arm: ``"hmm"`` reads
    :data:`_STATE_PROBABILITY_COLUMNS` (preferring the ``model_source="hmm"``
    rows when the table carries several sources) and ``"rule"`` reads
    :data:`~cvar_portfolio.regime.walkforward.RULE_PROBABILITY_COLUMNS`, which
    are a parallel arm of the same row, so no source filter applies.

    The vector is always finite, non-negative and normalised to one, and the
    table must hold exactly one row for the signal date. A null probability cell
    (warm-up rows of the real artifacts carry them) is an invalid value like any
    other: it raises ``ValueError`` naming the signal date, never the
    ``TypeError`` a bare ``float(None)`` would raise.
    """
    names = config.states.names
    if not strategy.dynamic_budget:
        index = config.states.state_index(str(strategy.static_state))
        vector = np.zeros(len(names))
        vector[index] = 1.0
        return vector

    columns = (
        RULE_PROBABILITY_COLUMNS
        if strategy.regime_source == "rule"
        else _STATE_PROBABILITY_COLUMNS
    )
    frame = view.regime_on()
    if frame.height == 0:
        raise ValueError(
            f"no regime probabilities for signal date {view.as_of.isoformat()}"
        )
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"regime table lacks the {strategy.regime_source} probability "
            f"column(s) required by regime_source={strategy.regime_source!r}: "
            + ", ".join(missing)
        )
    if strategy.regime_source == _HMM_SOURCE and _COL_MODEL_SOURCE in frame.columns:
        preferred = frame.filter(pl.col(_COL_MODEL_SOURCE) == _HMM_SOURCE)
        if preferred.height:
            frame = preferred
    if frame.height != 1:
        raise ValueError(
            f"regime table holds {frame.height} row(s) for {view.as_of}; exactly "
            "one source per signal date is required"
        )
    row = frame.row(0, named=True)
    values = [row[column] for column in columns]
    if any(value is None for value in values):
        raise ValueError(
            f"regime probabilities at {view.as_of} must be finite and "
            f"non-negative, got {values}"
        )
    vector = np.array([float(value) for value in values], dtype=float)
    if not np.isfinite(vector).all() or (vector < 0.0).any():
        raise ValueError(
            f"regime probabilities at {view.as_of} must be finite and "
            f"non-negative, got {vector.tolist()}"
        )
    total = float(vector.sum())
    if total <= 0.0:
        raise ValueError(f"regime probabilities at {view.as_of} sum to {total}")
    return vector / total


@dataclass(frozen=True, slots=True)
class _ScoreView:
    """Usable scores of one signal date, plus what had to be discarded.

    Attributes:
        eligible: Point-in-time eligible codes.
        percentiles: Finite score percentile per code (eligible or not).
        rows: Score rows of the requested model on the date.
        dropped: Rows whose percentile was null or non-finite; they never enter
            the ranking and are reported in the solve log.
    """

    eligible: frozenset[str]
    percentiles: Mapping[str, float]
    rows: int
    dropped: int

    @property
    def usable(self) -> int:
        """Number of rows that produced a finite percentile."""
        return len(self.percentiles)


def _scores(view: AsOfView, strategy: StrategySpec) -> _ScoreView:
    """Eligible codes and scored codes of this date (design §7.2, §18)."""
    as_of = view.as_of
    universe = view.universes_on().filter(pl.col(COL_ELIGIBLE))
    eligible = frozenset(universe[COL_TS_CODE].to_list())
    scores = view.scores_on().filter(
        pl.col(_COL_MODEL_ID) == strategy.alpha_model
    )
    if scores.height == 0:
        return _ScoreView(eligible, {}, 0, 0)
    duplicated = scores.height - scores[COL_TS_CODE].n_unique()
    if duplicated:
        raise ValueError(
            f"score table repeats {duplicated} (signal_date, ts_code) row(s) for "
            f"model {strategy.alpha_model!r} on {as_of}"
        )
    percentiles: dict[str, float] = {}
    dropped = 0
    for row in scores.iter_rows(named=True):
        value = row[COL_SCORE_PERCENTILE]
        if value is None:
            dropped += 1
            continue
        number = float(value)
        if not np.isfinite(number):
            dropped += 1
            continue
        percentiles[str(row[COL_TS_CODE])] = min(max(number, 0.0), 1.0)
    return _ScoreView(eligible, percentiles, scores.height, dropped)


def _no_signal_reason(score_view: _ScoreView, strategy: StrategySpec) -> str:
    """Solve-log text naming why a date has no usable score."""
    if score_view.rows == 0:
        return (
            f"no score rows for model {strategy.alpha_model!r}: holding the "
            "actual positions unchanged"
        )
    return (
        f"dropped_nonfinite_scores={score_view.dropped} of "
        f"{score_view.rows}: no usable score for model "
        f"{strategy.alpha_model!r}, holding the actual positions unchanged"
    )


def _ranked(
    eligible: set[str] | frozenset[str], percentiles: Mapping[str, float]
) -> tuple[str, ...]:
    """Eligible assets ranked by percentile, ties broken by ``ts_code``."""
    return tuple(
        sorted(
            (code for code in eligible if code in percentiles),
            key=lambda code: (-percentiles[code], code),
        )
    )


def _validity(
    panel: pl.DataFrame,
    codes: Sequence[str],
    as_of: dt.date,
    config: ExperimentConfig,
) -> np.ndarray:
    """Per-code scenario validity flag, measured on data up to ``as_of``."""
    if not codes:
        return np.zeros(0, dtype=bool)
    matrix = build_scenarios(
        panel,
        tuple(codes),
        as_of,
        config.cvar.scenarios,
        config.candidates.scenario_validity_min_ratio,
        missing_fill=config.cvar.missing_return_fill,
    )
    return np.asarray(matrix.valid_assets, dtype=bool)


def _select_candidates(
    panel: pl.DataFrame,
    ranked: Sequence[str],
    policy: StrategySpec,
    config: ExperimentConfig,
    as_of: dt.date,
) -> list[str]:
    """Pick ranked candidates, backfilling scenario-invalid names (design §7.2).

    The ranked list is scanned in fixed-size chunks so a sparse candidate does
    not force a scenario build over the whole eligible universe; selection stops
    at ``policy.candidates`` valid names or when the list is exhausted.
    """
    selected: list[str] = []
    cursor = 0
    while len(selected) < policy.candidates and cursor < len(ranked):
        batch = tuple(ranked[cursor : cursor + policy.candidates])
        valid = _validity(panel, batch, as_of, config)
        for code, ok in zip(batch, valid, strict=True):
            if not ok:
                continue
            selected.append(code)
            if len(selected) == policy.candidates:
                break
        cursor += len(batch)
    return selected


def _month_anchors(days: Sequence[dt.date]) -> dict[dt.date, dt.date]:
    """Map every signal date to the first signal date of its calendar month."""
    anchors: dict[dt.date, dt.date] = {}
    first: dict[tuple[int, int], dt.date] = {}
    for day in sorted(days):
        key = (day.year, day.month)
        first.setdefault(key, day)
        anchors[day] = first[key]
    return anchors


def _fold_scale_cap(
    config: ExperimentConfig, day: dt.date
) -> dt.date | None:
    """Exclusive scale cutoff of the validation fold that contains ``day``.

    Design §11.3 fits each validation fold's scale on that fold's *training*
    period: every 2021 signal must read ``m`` from 2017-2020, not from the 2021
    returns it is being evaluated on. A signal outside every validation window
    (the locked final test) returns ``None`` and lets the monthly retrain date
    bound the window instead.
    """
    for definition in config.folds.definitions:
        if definition.validate_start <= day <= definition.validate_end:
            return definition.validate_start
    return None


def _scale_window_end(
    strategy: StrategySpec,
    as_of: dt.date,
    anchor: dt.date | None,
    history_end: dt.date | None,
) -> dt.date:
    """Return the exclusive upper bound of the budget scale's reference window.

    The scale is the training-window ``m`` of design §11.3, so it may only read
    observations dated strictly before the retrain date. Under
    ``scale_refit="monthly"`` that date is the month's anchor, which freezes the
    scale until the next retrain; ``"weekly"`` re-fits on ``as_of``.
    ``history_end`` caps the window further, so a validation fold never reads
    its own evaluation period.

    Raises:
        ValueError: If the anchor is after the signal date or in another month.
    """
    if strategy.scale_refit == "monthly" and anchor is not None:
        if anchor > as_of:
            raise ValueError(
                f"scale anchor {anchor.isoformat()} is after the signal date "
                f"{as_of.isoformat()}"
            )
        if (anchor.year, anchor.month) != (as_of.year, as_of.month):
            raise ValueError(
                f"scale anchor {anchor.isoformat()} is not in the month of the "
                f"signal date {as_of.isoformat()}"
            )
        cutoff = anchor
    else:
        cutoff = as_of
    if history_end is not None:
        cutoff = min(cutoff, history_end)
    return cutoff


def plan_signal(
    view: AsOfView,
    book: PortfolioLedger,
    strategy: StrategySpec,
    config: ExperimentConfig,
    grid: BudgetGrid,
    reference: ReferenceSeries,
    *,
    scale_anchor: dt.date | None = None,
    scale_history_end: dt.date | None = None,
    scenario_panel: pl.DataFrame | None = None,
) -> SignalPlan:
    """Build the optimisation request of one signal date from its view only.

    Args:
        view: Point-in-time view fixed at the signal date; it is this function's
            only source of data.
        book: Actual pre-trade ledger, marked at the signal date's close.
        strategy: Strategy configuration.
        config: Frozen experiment configuration.
        grid: Budget multiplier grid carrying the selected triple.
        reference: Reference return series behind the budget scale.
        scale_anchor: Retrain date of the month the signal belongs to. Under
            ``scale_refit="monthly"`` the scale is read strictly before it and
            frozen for the month; ``None`` means ``view.as_of`` (a one-off
            refit, as when Stage 5 prices a single fold boundary).
        scale_history_end: Exclusive upper bound of the scale window; see
            :attr:`BacktestInputs.scale_history_end`.
        scenario_panel: Optional ``ts_code, trade_date, pct_chg`` frame covering
            the whole panel. :func:`build_scenarios` applies its own ``as_of``
            cutoff, so scenarios built from it are identical to scenarios built
            from :meth:`AsOfView.panel` while avoiding a copy of every panel
            column at each signal.

    Returns:
        A :class:`SignalPlan`; ``no_signal`` is set when the date has no usable
        score, and ``request`` is ``None`` when there is nothing to optimise.

    Raises:
        LeakageError: If ``view`` is asked for a later date.
        ValueError: If the reference window is too short, the score table is
            ambiguous, the scale anchor is unusable, or the probabilities are
            unusable.
        DataContractError: If a table violates its contract.
    """
    as_of = view.as_of
    probabilities = _probabilities(view, strategy, config)

    cutoff = _scale_window_end(strategy, as_of, scale_anchor, scale_history_end)
    returns, dates = reference.before(cutoff)
    if returns.size < grid.scenarios:
        raise ValueError(
            f"the reference series holds {returns.size} observation(s) before "
            f"{cutoff}, fewer than the {grid.scenarios}-day calibration window"
        )
    scale = calibrate_budget_scale(returns, grid, dates=dates)
    budget = state_weighted_budget(probabilities, scale.scale, grid.multipliers)
    scores_of = _scores(view, strategy)
    window = {
        "scale": float(scale.scale),
        "scale_as_of": dates[-1],
        "scale_rows": int(returns.size),
    }

    panel = view.panel() if scenario_panel is None else scenario_panel
    held = tuple(
        position.ts_code for position in book.positions if position.shares > 0.0
    )
    if scores_of.usable == 0:
        return SignalPlan(
            as_of=as_of,
            request=None,
            assets=(),
            budget=budget,
            probabilities=probabilities,
            reason=_no_signal_reason(scores_of, strategy),
            no_signal=True,
            **window,
        )

    ranked = _ranked(scores_of.eligible, scores_of.percentiles)
    selected = _select_candidates(panel, ranked, strategy, config, as_of)
    held_valid = _validity(panel, held, as_of, config)

    selected_set = set(selected)
    incumbents = [code for code in held if code not in selected_set]
    assets = tuple(selected) + tuple(incumbents)
    dropped = (
        f"dropped_nonfinite_scores={scores_of.dropped}" if scores_of.dropped else ""
    )
    if not assets:
        return SignalPlan(
            as_of=as_of,
            request=None,
            assets=(),
            budget=budget,
            probabilities=probabilities,
            reason=(
                "no eligible candidate and no holding: the target is all cash "
                f"(ranked {len(ranked)}, eligible {len(scores_of.eligible)}, "
                f"held {len(held)})"
                + (f"; {dropped}" if dropped else "")
            ),
            **window,
        )

    valid_of = dict(zip(held, held_valid, strict=True))
    base = [
        scores_of.percentiles[code] if strategy.score_mode == "scores" else 1.0
        for code in selected
    ]
    scores = np.array(base + [0.0] * len(incumbents), dtype=float)
    can_increase = np.array(
        [True] * len(selected) + [False] * len(incumbents), dtype=bool
    )
    forced_exit = np.array(
        [False] * len(selected) + [not valid_of[code] for code in incumbents],
        dtype=bool,
    )

    scenarios = build_scenarios(
        panel,
        assets,
        as_of,
        config.cvar.scenarios,
        config.candidates.scenario_validity_min_ratio,
        missing_fill=config.cvar.missing_return_fill,
    )
    weights = book.weights({})
    pre_weights = np.array(
        [weights.get(code, 0.0) for code in assets] + [weights[CASH]], dtype=float
    )
    total = float(pre_weights.sum())
    if total <= 0.0:
        raise ValueError(
            f"pre-trade weights at {as_of} sum to {total}; the book cannot be "
            "normalised"
        )
    pre_weights /= total

    request = OptimizationRequest(
        signal_date=as_of,
        assets=assets,
        scores=scores,
        pre_weights=pre_weights,
        can_increase=can_increase,
        forced_exit=forced_exit,
        scenarios=scenarios,
        probabilities=probabilities,
        budget_scale=scale,
        multipliers=grid.multipliers,
        gamma=strategy.gamma,
        cost_rate=strategy.cost_rate,
        turnover_cap=strategy.turnover_cap,
        config=config,
        rho=strategy.rho if strategy.method == "soft" else 0.0,
    )
    return SignalPlan(
        as_of=as_of,
        request=request,
        assets=assets,
        budget=budget,
        probabilities=probabilities,
        reason=dropped,
        **window,
    )


# --------------------------------------------------------------------------- #
# Book state and daily valuation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _Book:
    """Internal bookkeeping: cash, shares, last known prices and staleness."""

    trade_date: dt.date
    cash: float
    shares: Mapping[str, float]
    prices: Mapping[str, float]
    stale: Mapping[str, int]

    def ledger(self) -> PortfolioLedger:
        positions = tuple(
            Position(
                ts_code=code,
                shares=self.shares[code],
                last_price=self.prices[code],
                stale_days=self.stale.get(code, 0),
            )
            for code in sorted(self.shares)
            if self.shares[code] > 0.0
        )
        return PortfolioLedger(
            trade_date=self.trade_date, cash=self.cash, positions=positions
        )


@dataclass(frozen=True, slots=True)
class _Valuation:
    """One day's marked book: NAV, stock value, weights and staleness."""

    nav: float
    stock_value: float
    weights: Mapping[str, float]
    stale_positions: int


def _mark_to_close(
    book: _Book, day: dt.date, closes: Mapping[str, float]
) -> tuple[_Book, tuple[str, ...]]:
    """Mark every holding at ``closes`` and age the stale ones by one day."""
    shares: dict[str, float] = {}
    prices: dict[str, float] = {}
    stale: dict[str, int] = {}
    zero_written: list[str] = []
    for code, quantity in book.shares.items():
        close = _positive(closes.get(code))
        if close is not None:
            shares[code] = quantity
            prices[code] = close
            stale[code] = 0
            continue
        carried = book.stale.get(code, 0) + 1
        if carried > MAX_STALE_TRADING_DAYS:
            zero_written.append(code)
            continue
        shares[code] = quantity
        prices[code] = book.prices[code]
        stale[code] = carried
    marked = _Book(
        trade_date=day, cash=book.cash, shares=shares, prices=prices, stale=stale
    )
    return marked, tuple(sorted(zero_written))


def _valuate(book: _Book) -> _Valuation:
    """Mark the book at its own last known prices and derive weights."""
    stock_value = sum(book.shares[code] * book.prices[code] for code in book.shares)
    nav = book.cash + stock_value
    if not np.isfinite(nav) or nav <= 0.0:
        raise ValueError(
            f"portfolio NAV at {book.trade_date} must be positive, got {nav}"
        )
    weights = {
        code: book.shares[code] * book.prices[code] / nav for code in book.shares
    }
    weights[CASH] = book.cash / nav
    return _Valuation(
        nav=nav,
        stock_value=stock_value,
        weights=weights,
        stale_positions=sum(1 for value in book.stale.values() if value > 0),
    )


# --------------------------------------------------------------------------- #
# Execution plumbing
# --------------------------------------------------------------------------- #
def _closes_by_date(
    panel: pl.DataFrame, days: Sequence[dt.date]
) -> _DailyValues:
    """Map every requested day to its usable closes, one day at a time."""
    return _DailyValues.from_panel(panel, COL_CLOSE, days)


def _execution_snapshot(
    panel: pl.DataFrame, exec_date: dt.date, codes: Sequence[str]
) -> ExecutionSnapshot:
    """Execution-day market data; the only read of the execution day."""
    frame = panel.filter(
        (pl.col(COL_TRADE_DATE) == exec_date) & pl.col(COL_TS_CODE).is_in(list(codes))
    )
    fields: dict[str, dict[str, float]] = {
        COL_VWAP: {},
        COL_VOLUME: {},
        COL_AMT: {},
        COL_CLOSE: {},
    }
    for row in frame.iter_rows(named=True):
        code = row[COL_TS_CODE]
        for column, values in fields.items():
            value = row[column]
            if value is None:
                continue
            number = float(value)
            if np.isfinite(number):
                values[code] = number
    return ExecutionSnapshot(
        trade_date=exec_date,
        vwap=fields[COL_VWAP],
        volume=fields[COL_VOLUME],
        amt=fields[COL_AMT],
        close=fields[COL_CLOSE],
    )


def _post_execution_book(
    result: ExecutionResult, previous: _Book, day: dt.date
) -> _Book:
    """Take cash and shares from the execution, prices and staleness before."""
    shares = {
        position.ts_code: position.shares
        for position in result.ledger.positions
        if position.shares > 0.0
    }
    prices: dict[str, float] = {}
    stale: dict[str, int] = {}
    for code in shares:
        carried = previous.prices.get(code)
        if carried is None:
            position = result.ledger.position(code)
            carried = 0.0 if position is None else position.last_price
        prices[code] = carried
        stale[code] = previous.stale.get(code, 0)
    return _Book(
        trade_date=day, cash=result.ledger.cash, shares=shares, prices=prices,
        stale=stale,
    )


def _actual_weights(
    result: ExecutionResult,
    snapshot: ExecutionSnapshot,
    assets: Sequence[str],
) -> np.ndarray:
    """Post-execution stock weights at the execution-day VWAP."""
    nav = result.nav_exec
    positions = {position.ts_code: position for position in result.ledger.positions}
    weights = np.zeros(len(assets), dtype=float)
    for index, code in enumerate(assets):
        position = positions.get(code)
        if position is None:
            continue
        price = _positive(snapshot.vwap.get(code))
        if price is None:
            price = position.last_price
        weights[index] = position.shares * price / nav
    return weights


def _actual_cvar(
    result: ExecutionResult,
    snapshot: ExecutionSnapshot,
    scenarios: ScenarioMatrix,
    alpha: float,
) -> float:
    """Empirical CVaR of the post-execution book on the signal scenarios."""
    weights = _actual_weights(result, snapshot, scenarios.assets)
    exposure = float(weights.sum())
    if exposure > 1.0 + 1e-9:
        raise AssertionError(
            f"post-execution stock exposure exceeds one: {exposure}"
        )
    return empirical_cvar(scenarios.returns @ weights, alpha)


# --------------------------------------------------------------------------- #
# Frame assembly
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class _Pending:
    """A target waiting for its execution day."""

    plan: SignalPlan
    target: TargetWeights
    target_cvar: float

    @property
    def signal_date(self) -> dt.date:
        return self.plan.as_of

    @property
    def scenarios(self) -> ScenarioMatrix | None:
        return None if self.plan.request is None else self.plan.request.scenarios


@dataclass(slots=True)
class _Records:
    """Row buffers of one run, appended in chronological order."""

    daily: list[dict[str, object]]
    targets: list[dict[str, object]]
    actuals: list[pl.DataFrame]
    trades: list[pl.DataFrame]
    solves: list[dict[str, object]]
    audit: list[dict[str, object]]

    @classmethod
    def empty(cls) -> "_Records":
        return cls(
            daily=[], targets=[], actuals=[], trades=[], solves=[], audit=[]
        )


def _audit_row(
    plan: SignalPlan,
    target_cvar: float | None,
    actual_cvar: float | None,
) -> dict[str, object]:
    """One CVaR audit record: target and actual CVaR against the same budget.

    ``actual_cvar`` is filled in on the execution day; both measurements stay
    ``None`` when the date produced no target at all (design §18 fallback), so a
    missing measurement is never reported as a zero CVaR.
    """
    budget = plan.budget
    return {
        COL_SIGNAL_DATE: plan.as_of,
        COL_BUDGET: budget,
        "target_cvar": target_cvar,
        "actual_cvar": actual_cvar,
        "target_violation": (
            None if target_cvar is None else max(0.0, target_cvar - budget)
        ),
        "actual_violation": (
            None if actual_cvar is None else max(0.0, actual_cvar - budget)
        ),
        "scale": plan.scale,
        "scale_as_of": plan.scale_as_of,
        "scale_rows": plan.scale_rows,
    }


def _solve_row(
    signal_date: dt.date, result: OptimizationResult | None, plan: SignalPlan
) -> dict[str, object]:
    """One ``SOLVE_LOG_COLUMNS`` record."""
    if plan.no_signal or result is None:
        return {
            COL_SIGNAL_DATE: signal_date,
            COL_SOLVER_STATUS: (
                NO_SIGNAL_STATUS if plan.no_signal else "no_candidates"
            ),
            "backend": "",
            COL_OBJECTIVE_VALUE: 0.0,
            COL_CVAR_BUDGET: plan.budget,
            COL_CVAR_BUDGET_VIOLATION: 0.0,
            COL_CVAR_RESIDUAL: 0.0,
            COL_TURNOVER: 0.0,
            "weight_sum_residual": 0.0,
            "fallback_reason": plan.reason,
        }
    notes = [event.detail for event in result.events]
    if plan.reason:
        notes.append(plan.reason)
    return {
        COL_SIGNAL_DATE: signal_date,
        COL_SOLVER_STATUS: result.status,
        "backend": result.backend,
        COL_OBJECTIVE_VALUE: result.objective_value,
        COL_CVAR_BUDGET: result.budget,
        COL_CVAR_BUDGET_VIOLATION: result.residuals.cvar,
        COL_CVAR_RESIDUAL: abs(result.modeled_cvar - result.empirical_cvar),
        COL_TURNOVER: result.turnover,
        "weight_sum_residual": result.residuals.weight_sum,
        "fallback_reason": "; ".join(notes),
    }


def _target_rows(
    plan: SignalPlan,
    result: OptimizationResult | None,
    strategy: StrategySpec,
    config: ExperimentConfig,
) -> list[dict[str, object]]:
    """One ``TARGET_WEIGHT_COLUMNS`` record per optimisation variable."""
    request = plan.request
    if result is None or request is None:
        return []
    probabilities = np.asarray(request.probabilities, dtype=float)
    cash_floor = float(probabilities @ np.asarray(config.states.cash_floors))
    stock_cap = float(probabilities @ np.asarray(config.states.stock_caps))
    rows: list[dict[str, object]] = []
    for index, code in enumerate(request.assets):
        rows.append(
            {
                COL_SIGNAL_DATE: plan.as_of,
                COL_TS_CODE: code,
                COL_TARGET_WEIGHT: float(result.target_weights[index]),
                COL_CASH_WEIGHT: float(result.cash_weight),
                COL_IS_INCUMBENT: bool(not request.can_increase[index]),
                COL_CAN_INCREASE: bool(request.can_increase[index]),
                COL_CASH_FLOOR: cash_floor,
                COL_STOCK_CAP: stock_cap,
                COL_BUDGET: float(result.budget),
                COL_GAMMA: float(strategy.gamma),
                COL_SOLVER_STATUS: result.status,
            }
        )
    return rows


def _frame(
    rows: Sequence[Mapping[str, object]],
    schema: Mapping[str, pl.DataType],
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Build a frame from row dicts with an explicit, contract-checked schema."""
    declared = dict(schema)
    if columns is not None and tuple(declared) != tuple(columns):
        raise AssertionError("frame schema drifted from the contract")
    data: dict[str, list[object]] = {column: [] for column in declared}
    for row in rows:
        for column in declared:
            data[column].append(row[column])
    return pl.DataFrame(data, schema=declared)


def _digest(frames: Sequence[tuple[str, pl.DataFrame]]) -> tuple[str, int, int]:
    """Return ``(sha256, byte_size, row_count)`` of a deterministic rendering."""
    digest = hashlib.sha256()
    size = 0
    rows = 0
    for name, frame in frames:
        payload = (
            f"{name}\t{frame.height}\t{frame.schema}\t{frame.write_json()}"
        ).encode("utf-8")
        digest.update(payload)
        size += len(payload)
        rows += frame.height
    return digest.hexdigest(), size, rows


def _calendar_index(
    calendar: pl.DataFrame,
) -> tuple[dict[dt.date, bool], dict[dt.date, dt.date | None]]:
    """Return ``(is_signal, next_trade_date)`` maps keyed by trading day."""
    _require_columns(
        calendar,
        (COL_TRADE_DATE, COL_IS_SIGNAL_DATE, COL_NEXT_TRADE_DATE),
        "calendar",
    )
    ordered = calendar.sort(COL_TRADE_DATE)
    days = _date_values(ordered, COL_TRADE_DATE)
    if len(set(days)) != len(days):
        raise ValueError("calendar repeats a trade_date")
    flags = dict(zip(days, ordered[COL_IS_SIGNAL_DATE].to_list(), strict=True))
    nexts = dict(zip(days, ordered[COL_NEXT_TRADE_DATE].to_list(), strict=True))
    return {day: bool(flag) for day, flag in flags.items()}, nexts


def _target_of(
    plan: SignalPlan,
    result: OptimizationResult | None,
    signal_date: dt.date,
    exec_date: dt.date,
) -> TargetWeights:
    """Assemble the executable target of one signal date."""
    if result is None:
        return TargetWeights(
            signal_date=signal_date,
            exec_date=exec_date,
            assets=(),
            weights=np.zeros(0),
            cash_weight=1.0,
        )
    return TargetWeights(
        signal_date=signal_date,
        exec_date=exec_date,
        assets=plan.assets,
        weights=np.asarray(result.target_weights, dtype=float),
        cash_weight=float(result.cash_weight),
    )


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run_backtest(
    inputs: BacktestInputs,
    strategy: StrategySpec,
    config: ExperimentConfig,
) -> BacktestArtifacts:
    """Run the weekly walk-forward backtest over ``[inputs.start, inputs.end]``.

    The event order inside every trading day is fixed (design §6):

    1. a pending target executes at that day's VWAP, before any close is known;
    2. the book is marked at the close, ageing stale positions;
    3. on a signal date the marked book becomes the pre-trade book, the request
       is built through an :class:`AsOfView` and solved, and the result becomes
       the pending target of the next trading day.

    The budget scale of a signal date is read strictly before the first signal
    date of its month (``scale_refit="monthly"``) and, when
    :attr:`BacktestInputs.scale_history_end` is set, strictly before that date
    as well. A signal date without a usable score leaves the book untouched and
    is logged as ``no_signal_data``.

    Args:
        inputs: Tables, window, reference series and optional scale cutoff.
        strategy: Strategy configuration.
        config: Frozen experiment configuration.

    Returns:
        A :class:`BacktestArtifacts` holding the daily valuation, target and
        actual weights, trades, solver log, CVaR audit and a content-hashed
        manifest. Two runs of identical inputs and configuration produce
        identical frames and an identical manifest.

    Raises:
        ValueError: If ``reference_returns`` is missing, the reference window is
            too short, or a table lacks a required column.
        LeakageError: If a decision path reaches past its signal date.
        DataContractError: If a table violates its contract.
    """
    tables = _Tables(
        panel=inputs.panel,
        calendar=inputs.calendar,
        universes=inputs.universes,
        scores=inputs.scores,
        regime=inputs.regime,
    )
    reference = _reference_series(inputs)
    grid = BudgetGrid.from_config(config, strategy.multipliers)
    is_signal, next_of = _calendar_index(tables.calendar)

    days = sorted(day for day in is_signal if inputs.start <= day <= inputs.end)
    if not days:
        raise ValueError(
            f"the calendar holds no trading day between {inputs.start} and "
            f"{inputs.end}"
        )
    trailing = {
        next_of[day]
        for day in days
        if is_signal[day] and next_of.get(day) is not None
    }
    horizon = sorted(set(days) | {day for day in trailing if day is not None})
    closes = _closes_by_date(tables.panel, horizon)
    scenario_panel = tables.panel.select(
        pl.col(COL_TS_CODE),
        pl.col(COL_TRADE_DATE),
        pl.col(COL_PCT_CHG).cast(pl.Float64, strict=False),
    )

    records = _Records.empty()
    book = _Book(
        trade_date=horizon[0], cash=INITIAL_CASH, shares={}, prices={}, stale={}
    )
    pending: _Pending | None = None
    previous_nav = INITIAL_CASH
    anchors = _month_anchors([day for day in days if is_signal[day]])

    for day in horizon:
        cost_today = 0.0
        if pending is not None and pending.target.exec_date == day:
            snapshot = _execution_snapshot(
                tables.panel,
                day,
                tuple(pending.target.assets) + tuple(book.shares),
            )
            executed = execute_targets(
                book.ledger(), pending.target, snapshot, strategy.cost_rate
            )
            trades = trade_table(executed, pending.signal_date)
            records.trades.append(trades)
            cost_today = executed.total_cost
            actual = (
                0.0
                if pending.scenarios is None
                else _actual_cvar(
                    executed, snapshot, pending.scenarios, config.cvar.alpha
                )
            )
            records.audit.append(
                _audit_row(pending.plan, pending.target_cvar, actual)
            )
            book = _post_execution_book(executed, book, day)
            pending = None

        book, zero_written = _mark_to_close(book, day, closes.day(day))
        valuation = _valuate(book)
        daily_return = valuation.nav / previous_nav - 1.0
        previous_nav = valuation.nav
        records.daily.append(
            {
                COL_TRADE_DATE: day,
                COL_NAV: valuation.nav,
                "daily_return": daily_return,
                COL_CASH: book.cash,
                COL_GROSS_EXPOSURE: valuation.stock_value / valuation.nav,
                COL_COST: cost_today,
                COL_IS_SIGNAL_DATE: is_signal.get(day, False),
                "stale_positions": valuation.stale_positions,
                "zero_written": list(zero_written),
            }
        )
        ledger = book.ledger()
        if ledger.positions:
            records.actuals.append(position_table(ledger, closes.day(day)))

        if not is_signal.get(day, False) or day > inputs.end:
            continue

        view = AsOfView.from_inputs(inputs, day)
        caps = [
            cap
            for cap in (
                _fold_scale_cap(config, day),
                inputs.scale_history_end,
            )
            if cap is not None
        ]
        plan = plan_signal(
            view,
            ledger,
            strategy,
            config,
            grid,
            reference,
            scale_anchor=anchors[day],
            scale_history_end=min(caps) if caps else None,
            scenario_panel=scenario_panel,
        )
        if plan.no_signal:
            # Design §18: an unusable score is a recorded fallback, not a reason
            # to liquidate. No target is emitted, so no order is placed.
            records.solves.append(_solve_row(day, None, plan))
            records.audit.append(_audit_row(plan, None, None))
            continue
        result = (
            None
            if plan.request is None
            else solve_with_relaxation(plan.request, strategy.method)
        )
        records.solves.append(_solve_row(day, result, plan))
        records.targets.extend(_target_rows(plan, result, strategy, config))
        target_cvar = 0.0 if result is None else float(result.modeled_cvar)
        exec_date = next_of.get(day)
        if exec_date is None:
            records.audit.append(_audit_row(plan, target_cvar, None))
            pending = None
            continue
        pending = _Pending(
            plan=plan,
            target=_target_of(plan, result, day, exec_date),
            target_cvar=target_cvar,
        )

    daily = _frame(records.daily, _DAILY_SCHEMA)
    targets = _frame(records.targets, _TARGET_SCHEMA, TARGET_WEIGHT_COLUMNS)
    solves = _frame(records.solves, _SOLVE_SCHEMA, SOLVE_LOG_COLUMNS)
    audit = _frame(records.audit, _AUDIT_SCHEMA)
    actuals = (
        pl.concat(records.actuals, how="vertical")
        if records.actuals
        else _frame([], _ACTUAL_SCHEMA, ACTUAL_WEIGHT_COLUMNS)
    )
    trades = (
        pl.concat(records.trades, how="vertical")
        if records.trades
        else _frame([], _TRADE_SCHEMA, LEDGER_TRADE_COLUMNS)
    )

    content_hash, byte_size, row_count = _digest(
        (
            ("daily", daily),
            ("targets", targets),
            ("actuals", actuals),
            ("trades", trades),
            ("solves", solves),
            ("cvar_audit", audit),
        )
    )
    manifest = ArtifactManifest(
        path=f"artifacts/stage4/backtest/{strategy.name}",
        as_of_date=horizon[-1],
        schema_version=config.project.schema_version,
        config_hash=config.fingerprint(),
        content_hash=content_hash,
        byte_size=byte_size,
        row_count=row_count,
        date_range=(horizon[0], horizon[-1]),
    )
    return BacktestArtifacts(
        daily=daily,
        targets=targets,
        actuals=actuals,
        trades=trades,
        solves=solves,
        cvar_audit=audit,
        manifest=manifest,
    )
