"""Historical scenario matrix for the CVaR constraint (design §11.1-§11.2).

The CVaR layer consumes a fixed-size matrix of realised daily stock returns
that ends on -- never after -- the signal date. That matrix is built in exactly
one place, because "which days, which assets, in which order" is a leakage-
relevant decision and must not be re-derived by the optimizer.

Leakage contract
----------------
* only rows with ``trade_date <= as_of_date`` are read, so a signal on ``t``
  can never see day ``t+1`` (or any later row of an otherwise full panel);
* the scenario return is ``pct_chg / 100`` (design §11.1); ``y_ret_1d`` is a
  label and is never referenced, not even to detect a missing observation;
* validity is measured on raw presence *before* the missing fill, so a sparse
  candidate is reported as invalid instead of being made to look complete by
  the zero fill (design §11.2).

The matrix is not filtered down to the valid assets: callers keep the full
requested asset order and use :attr:`ScenarioMatrix.valid_assets` to decide
which candidates may enter the optimizer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import polars as pl

from ..contracts import COL_PCT_CHG, COL_TRADE_DATE, COL_TS_CODE, DataContractError
from ..data.calendar import to_date_expr

__all__ = ["ScenarioMatrix", "build_scenarios"]

#: Columns the scenario builder reads; every other panel column is ignored.
_REQUIRED_COLUMNS: tuple[str, ...] = (COL_TS_CODE, COL_TRADE_DATE, COL_PCT_CHG)

_ASSET_POSITION = "_asset_pos"


def _as_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"as_of_date must be an ISO date, got {value!r}"
            ) from exc
    raise TypeError(f"as_of_date must be a date, got {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class ScenarioMatrix:
    """``window`` historical daily return scenarios for an ordered asset list.

    Attributes:
        returns: ``(window, len(assets))`` realised daily returns, row order =
            ascending trade date, column order = the ``assets`` argument order.
            Missing observations already hold :attr:`missing_fill`.
        dates: The ``window`` trade dates, ascending; the last one is the last
            trading day on or before :attr:`as_of_date`.
        assets: ``ts_code`` values in the caller's order.
        missing_fraction: Per-asset share of the window with no usable
            observation, measured before the fill.
        valid_assets: Per-asset flag, true when
            ``1 - missing_fraction >= min_valid``.
        window: Number of trading days (scenarios) in the matrix.
        min_valid: Minimum observed share required to be a valid asset.
        as_of_date: Requested signal date; no row after it was read.
        missing_fill: Value substituted for every missing observation.
    """

    returns: np.ndarray
    dates: tuple[date, ...]
    assets: tuple[str, ...]
    missing_fraction: np.ndarray
    valid_assets: np.ndarray
    window: int
    min_valid: float
    as_of_date: date
    missing_fill: float

    def __post_init__(self) -> None:
        n_assets = len(self.assets)
        if self.returns.shape != (self.window, n_assets):
            raise ValueError(
                f"returns must have shape ({self.window}, {n_assets}), "
                f"got {self.returns.shape}"
            )
        if len(self.dates) != self.window:
            raise ValueError(
                f"dates must hold {self.window} entries, got {len(self.dates)}"
            )
        if self.missing_fraction.shape != (n_assets,):
            raise ValueError(
                f"missing_fraction must have shape ({n_assets},), "
                f"got {self.missing_fraction.shape}"
            )
        if self.valid_assets.shape != (n_assets,):
            raise ValueError(
                f"valid_assets must have shape ({n_assets},), "
                f"got {self.valid_assets.shape}"
            )

    @property
    def date_range(self) -> tuple[date, date]:
        """First and last scenario trade date (inclusive)."""
        return (self.dates[0], self.dates[-1])

    @property
    def n_assets(self) -> int:
        """Number of asset columns."""
        return len(self.assets)

    def losses(self, weights: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return the per-scenario portfolio loss ``-(returns @ weights)``.

        Args:
            weights: One weight per asset, in :attr:`assets` order.

        Returns:
            ``(window,)`` losses; positive means the scenario loses money.

        Raises:
            ValueError: If ``weights`` is not a 1-D vector with exactly
                :attr:`n_assets` entries. This is the single place where a
                mismatched weight vector is rejected, so no caller can
                silently pair scenarios with the wrong assets.
        """
        vector = np.asarray(weights, dtype=float)
        if vector.ndim != 1 or vector.shape[0] != len(self.assets):
            raise ValueError(
                f"weights must be a 1-D vector of {len(self.assets)} entries "
                f"matching assets {list(self.assets)}, got shape {vector.shape}"
            )
        return -(self.returns @ vector)


def build_scenarios(
    panel: pl.DataFrame,
    assets: Sequence[str],
    as_of_date: date | datetime | str,
    window: int,
    min_valid: float = 0.90,
    *,
    missing_fill: float = 0.0,
) -> ScenarioMatrix:
    """Build the point-in-time scenario matrix ending on ``as_of_date``.

    Args:
        panel: Daily panel with at least ``ts_code``, ``trade_date`` and
            ``pct_chg`` (see :data:`cvar_portfolio.contracts.DAILY_PANEL_COLUMNS`).
            Rows dated after ``as_of_date`` are ignored.
        assets: ``ts_code`` values in the desired column order. Duplicates are
            rejected; a code that never appears in the panel yields an
            all-missing, invalid column.
        as_of_date: Signal date; the matrix ends on the last observed trading
            day on or before it, so a trading-day signal ends exactly on it.
        window: Number of trading days (scenarios) to include.
        min_valid: Minimum observed share (in ``(0, 1]``) for an asset to be
            valid, normally ``config.candidates.scenario_validity_min_ratio``.
        missing_fill: Return substituted for a missing observation. Callers
            pass ``config.cvar.missing_return_fill`` (0.0); it is applied only
            after validity has been measured, so the fill can never make a
            sparse asset look complete.

    Returns:
        A :class:`ScenarioMatrix` in the requested asset order.

    Raises:
        ValueError: If ``assets`` is empty or contains duplicates, ``window``
            is not positive, ``min_valid`` is outside ``(0, 1]``,
            ``missing_fill`` is not finite, or fewer than ``window`` trading
            days exist on or before ``as_of_date``.
        DataContractError: If the panel lacks a required column, has an
            unparsable ``trade_date``, or repeats a ``(ts_code, trade_date)``
            pair.
        TypeError: If ``panel`` is not a Polars DataFrame.
    """
    if not isinstance(panel, pl.DataFrame):
        raise TypeError(f"panel must be a polars DataFrame, got {type(panel).__name__}")

    asset_codes = tuple(assets)
    if not asset_codes:
        raise ValueError("at least one asset code is required")
    if len(set(asset_codes)) != len(asset_codes):
        raise ValueError(f"duplicate asset codes in the requested order: {asset_codes}")
    if any(not isinstance(code, str) or not code for code in asset_codes):
        raise ValueError(f"asset codes must be non-empty strings, got {asset_codes}")

    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(f"window must be an int, got {type(window).__name__}")
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    min_valid = float(min_valid)
    if not 0.0 < min_valid <= 1.0:
        raise ValueError(f"min_valid must be in (0, 1], got {min_valid}")
    missing_fill = float(missing_fill)
    if not np.isfinite(missing_fill):
        raise ValueError(f"missing_fill must be finite, got {missing_fill}")
    as_of = _as_date(as_of_date)

    missing_columns = [
        column for column in _REQUIRED_COLUMNS if column not in panel.columns
    ]
    if missing_columns:
        raise DataContractError(
            "scenario panel is missing required column(s): "
            + ", ".join(missing_columns)
        )

    frame = panel.select(
        pl.col(COL_TS_CODE).cast(pl.String),
        to_date_expr(COL_TRADE_DATE).alias(COL_TRADE_DATE),
        pl.col(COL_PCT_CHG).cast(pl.Float64, strict=False),
    )
    if frame[COL_TRADE_DATE].null_count():
        raise DataContractError(
            "scenario panel contains unparsable trade_date value(s)"
        )

    history = (
        frame.select(pl.col(COL_TRADE_DATE))
        .unique()
        .filter(pl.col(COL_TRADE_DATE) <= as_of)
        .sort(COL_TRADE_DATE)
    )
    if history.height < window:
        raise ValueError(
            f"need {window} trading days on or before {as_of.isoformat()}, "
            f"the panel holds {history.height}"
        )
    window_dates = history.tail(window)[COL_TRADE_DATE].to_list()

    observed = frame.filter(
        pl.col(COL_TRADE_DATE).is_in(window_dates)
        & pl.col(COL_TS_CODE).is_in(list(asset_codes))
    )
    duplicates = observed.height - observed.unique(
        subset=[COL_TS_CODE, COL_TRADE_DATE]
    ).height
    if duplicates:
        raise DataContractError(
            "scenario panel repeats "
            f"{duplicates} (ts_code, trade_date) pair(s) inside the window"
        )

    grid = (
        pl.DataFrame({COL_TRADE_DATE: window_dates})
        .join(
            pl.DataFrame(
                {
                    COL_TS_CODE: list(asset_codes),
                    _ASSET_POSITION: list(range(len(asset_codes))),
                }
            ),
            how="cross",
        )
        .join(observed, on=[COL_TS_CODE, COL_TRADE_DATE], how="left")
        .sort([COL_TRADE_DATE, _ASSET_POSITION])
    )
    shape = (window, len(asset_codes))
    present = (
        (grid[COL_PCT_CHG].is_not_null() & grid[COL_PCT_CHG].is_finite())
        .to_numpy()
        .reshape(shape)
    )
    observed_values = (
        grid[COL_PCT_CHG].fill_null(float("nan")).to_numpy().reshape(shape)
    )

    returns = np.where(present, observed_values / 100.0, missing_fill)
    present_counts = present.sum(axis=0)
    observed_share = present_counts / float(window)

    return ScenarioMatrix(
        returns=np.ascontiguousarray(returns, dtype=np.float64),
        dates=tuple(window_dates),
        assets=asset_codes,
        missing_fraction=1.0 - observed_share,
        valid_assets=observed_share >= min_valid,
        window=window,
        min_valid=min_valid,
        as_of_date=as_of,
        missing_fill=missing_fill,
    )
