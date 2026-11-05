"""State-conditional CVaR budgets (design §11.3).

Every signal date carries one absolute loss budget ``B_t``, formed from three
state budgets weighted by the HMM probabilities::

    B_t = p_low * B_low + p_normal * B_normal + p_stress * B_stress

The absolute size must track the market's daily loss scale, so it is anchored
to a reference strategy: the rolling 95%/252-day CVaR of the training-window
fixed-factor Top-50 equal-weight portfolio, summarised by its **median** ``m``.
Only the training window may enter ``m`` -- the final test period re-estimates
``m`` from the then-current training window on every monthly retrain, while the
three multipliers stay locked (design §11.3).

The multiplier triples come from ``config.states.budget_multiplier`` and must
satisfy the strict risk ordering ``B_stress < B_normal < B_low``; the filtering
lives in :meth:`cvar_portfolio.config.StateConfig.valid_budget_triples` and is
deliberately not repeated here. :meth:`BudgetGrid.from_config` only re-orders a
valid config triple from ``(stress, normal, low)`` to the state order
``(low, normal, stress)`` used by every array in this module and by the HMM
probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from ..config import ExperimentConfig
from .cvar import empirical_cvar

__all__ = [
    "BudgetGrid",
    "BudgetScale",
    "calibrate_budget_scale",
    "state_weighted_budget",
]

#: The design fixes exactly three market states (``low, normal, stress``).
STATE_COUNT = 3

#: Tolerance for "probabilities sum to one" (matches ``optimizer`` tolerances).
PROBABILITY_SUM_TOLERANCE = 1e-8


def _strictly_decreasing(values: Sequence[float]) -> bool:
    return all(
        higher > lower for higher, lower in zip(values, values[1:], strict=False)
    )


def _check_multiplier_order(
    multipliers: Sequence[float], names: Sequence[str], where: str
) -> None:
    if not _strictly_decreasing(multipliers):
        raise ValueError(
            f"{where}: multipliers must strictly decrease from {names[0]} to "
            f"{names[-1]} so that budgets satisfy stress < normal < low, got "
            f"{tuple(multipliers)}"
        )


@dataclass(frozen=True, slots=True)
class BudgetGrid:
    """Frozen inputs of the budget calibration.

    Attributes:
        names: State names in ascending risk order (``low, normal, stress``).
        multiplier_grids: Per-state candidate multipliers, aligned with
            ``names``.
        alpha: CVaR confidence level used for the reference scale.
        scenarios: Scenario window (trading days) of the reference scale.
        reference_strategy: Identity of the reference strategy; copied from
            ``config.cvar.budget_scale_rule``.
        multipliers: The selected multiplier per state, aligned with ``names``.
            It must be a member of the matching grid.
    """

    names: tuple[str, ...]
    multiplier_grids: tuple[tuple[float, ...], ...]
    alpha: float
    scenarios: int
    reference_strategy: str
    multipliers: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.names) != STATE_COUNT:
            raise ValueError(
                f"the design fixes {STATE_COUNT} market states, got {self.names}"
            )
        if len(self.multiplier_grids) != len(self.names):
            raise ValueError(
                "multiplier_grids must provide one grid per state, got "
                f"{len(self.multiplier_grids)} for {len(self.names)} states"
            )
        for name, grid in zip(self.names, self.multiplier_grids, strict=True):
            if not grid:
                raise ValueError(f"multiplier grid for state {name!r} is empty")
            if not all(np.isfinite(value) and value > 0.0 for value in grid):
                raise ValueError(
                    f"multiplier grid for state {name!r} must hold positive "
                    f"finite values, got {grid}"
                )
        if len(self.multipliers) != len(self.names):
            raise ValueError(
                f"multipliers must have {len(self.names)} entries, "
                f"got {len(self.multipliers)}"
            )
        for name, grid, selected in zip(
            self.names, self.multiplier_grids, self.multipliers, strict=True
        ):
            if selected not in grid:
                raise ValueError(
                    f"selected multiplier {selected} for state {name!r} is not "
                    f"in the approved grid {grid}"
                )
        _check_multiplier_order(self.multipliers, self.names, "BudgetGrid")
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError(
                f"alpha must be strictly between 0 and 1, got {self.alpha}"
            )
        if self.scenarios < 2:
            raise ValueError(f"scenarios must be at least 2, got {self.scenarios}")
        if not self.reference_strategy:
            raise ValueError("reference_strategy must name the calibration strategy")

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        multipliers: Sequence[float] | None = None,
    ) -> "BudgetGrid":
        """Build the grid from the frozen configuration.

        Args:
            config: Loaded ``configs/main.yaml``.
            multipliers: Selected multipliers in state order (``low, normal,
                stress``). Defaults to the first triple returned by
                :meth:`cvar_portfolio.config.StateConfig.valid_budget_triples`
                (the lowest-budget valid combination), re-ordered to state
                order. Validation folds choose the final triple; this default
                only keeps the interface usable before that choice is frozen.

        Returns:
            An immutable :class:`BudgetGrid`.

        Raises:
            ValueError: If the selected multipliers are missing, out of their
                grids, or violate ``stress < normal < low``.
        """
        states = config.states
        if multipliers is None:
            stress, normal, low = states.valid_budget_triples()[0]
            selected: tuple[float, ...] = (low, normal, stress)
        else:
            selected = tuple(float(value) for value in multipliers)
        if len(selected) != STATE_COUNT:
            raise ValueError(
                f"multipliers need {STATE_COUNT} entries in state order "
                f"{states.names}, got {selected}"
            )
        return cls(
            names=states.names,
            multiplier_grids=states.budget_multiplier_grids,
            alpha=config.cvar.alpha,
            scenarios=config.cvar.scenarios,
            reference_strategy=config.cvar.budget_scale_rule,
            multipliers=selected,
        )


@dataclass(frozen=True, slots=True)
class BudgetScale:
    """Calibrated absolute budgets for the three market states.

    Attributes:
        scale: Reference scale ``m`` -- the median rolling empirical CVaR of
            the training-window reference strategy.
        multipliers: Selected multiplier per state, aligned with ``states``.
        states: State names in ascending risk order.
        alpha: CVaR confidence level used for the scale.
        scenarios: Scenario window (trading days) used for the scale.
        reference_strategy: Identity of the strategy that produced ``scale``.
        as_of: Last training date, when the caller supplied dates.
        date_range: First and last training date, when supplied.
        n_observations: Number of training returns used.
        n_windows: Number of rolling CVaR windows used (one per start date).
    """

    scale: float
    multipliers: tuple[float, float, float]
    states: tuple[str, ...]
    alpha: float
    scenarios: int
    reference_strategy: str
    as_of: date | None = None
    date_range: tuple[date, date] | None = None
    n_observations: int = 0
    n_windows: int = 0

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(
                "scale must be a positive finite number; a non-positive "
                f"reference CVaR cannot define a budget, got {self.scale}"
            )
        if len(self.states) != STATE_COUNT:
            raise ValueError(
                f"the design fixes {STATE_COUNT} market states, got {self.states}"
            )
        if len(self.multipliers) != len(self.states):
            raise ValueError(
                f"multipliers must have {len(self.states)} entries, "
                f"got {len(self.multipliers)}"
            )
        _check_multiplier_order(self.multipliers, self.states, "BudgetScale")
        if not 0.0 < float(self.alpha) < 1.0:
            raise ValueError(
                f"alpha must be strictly between 0 and 1, got {self.alpha}"
            )
        if self.scenarios < 2:
            raise ValueError(f"scenarios must be at least 2, got {self.scenarios}")
        if self.date_range is not None:
            if len(self.date_range) != 2:
                raise ValueError(
                    f"date_range must hold a start and an end, got {self.date_range}"
                )
            if self.date_range[0] > self.date_range[1]:
                raise ValueError(
                    f"date_range must start on or before it ends, got {self.date_range}"
                )

    def budgets(self) -> tuple[float, float, float]:
        """Return the absolute budgets in ``low, normal, stress`` state order.

        Raises:
            ValueError: If the resulting budgets are not strictly decreasing
                from ``low`` to ``stress``, which would invert the risk
                ordering required by design §11.1.
        """
        budgets = tuple(self.scale * multiplier for multiplier in self.multipliers)
        if not _strictly_decreasing(budgets):
            raise ValueError(
                "absolute budgets must satisfy stress < normal < low, got "
                f"{budgets} from scale {self.scale}"
            )
        return budgets  # type: ignore[return-value]


def calibrate_budget_scale(
    training_returns: np.ndarray,
    config: BudgetGrid,
    *,
    dates: Sequence[date] | None = None,
) -> BudgetScale:
    """Calibrate the budget scale from the training-window reference strategy.

    Args:
        training_returns: 1-D daily portfolio returns of the reference strategy
            (fixed-factor Top-50 equal weight) over the training window only.
            The function never sees -- and never queries for -- any later data.
        config: Frozen grid, confidence level, scenario window and the
            multipliers to attach to the calibrated scale.
        dates: Optional training trade dates, one per return, recorded as the
            calibration window so the caller can audit it.

    Returns:
        A :class:`BudgetScale` whose ``scale`` is the median of the rolling
        ``config.alpha`` / ``config.scenarios`` empirical CVaR series.

    Raises:
        ValueError: If the returns are not a finite 1-D series, are shorter
            than one scenario window, disagree in length with ``dates``, or
            calibrate to a non-positive scale (no loss tail in the training
            window, so no state budget can be defined).
    """
    returns = np.asarray(training_returns, dtype=float)
    if returns.ndim != 1:
        raise ValueError(f"training_returns must be 1-D, got shape {returns.shape}")
    if not np.isfinite(returns).all():
        raise ValueError("training_returns must be finite")
    if returns.size < config.scenarios:
        raise ValueError(
            f"budget calibration needs at least one full {config.scenarios}-day "
            f"window of training returns, got {returns.size}"
        )
    if dates is not None:
        if len(dates) != returns.size:
            raise ValueError(
                f"dates must hold one entry per return ({returns.size}), "
                f"got {len(dates)}"
            )
        ascending = all(
            later >= earlier
            for earlier, later in zip(dates, dates[1:], strict=False)
        )
        if not ascending:
            raise ValueError("dates must be non-decreasing")

    windows = np.lib.stride_tricks.sliding_window_view(returns, config.scenarios)
    series = np.array(
        [empirical_cvar(window, config.alpha) for window in windows], dtype=float
    )
    scale = float(np.median(series))
    if not scale > 0.0:
        raise ValueError(
            "the reference strategy shows no loss tail in the training window "
            f"(median rolling {config.alpha:.0%}/{config.scenarios}d CVaR = "
            f"{scale:.6g}); state budgets cannot be calibrated"
        )

    return BudgetScale(
        scale=scale,
        multipliers=config.multipliers,
        states=config.names,
        alpha=config.alpha,
        scenarios=config.scenarios,
        reference_strategy=config.reference_strategy,
        as_of=dates[-1] if dates is not None else None,
        date_range=(dates[0], dates[-1]) if dates is not None else None,
        n_observations=int(returns.size),
        n_windows=int(series.size),
    )


def state_weighted_budget(
    probabilities: Sequence[float] | np.ndarray,
    scale: float,
    multipliers: Sequence[float] | np.ndarray,
) -> float:
    """Return ``scale * (probabilities @ multipliers)`` for one signal date.

    Args:
        probabilities: HMM state probabilities in the :class:`BudgetScale`
            state order; must be non-negative and sum to one within
            :data:`PROBABILITY_SUM_TOLERANCE`.
        scale: Calibrated budget scale ``m``.
        multipliers: Per-state multipliers, aligned with ``probabilities``.

    Returns:
        The absolute loss budget ``B_t`` for this signal date.

    Raises:
        ValueError: If the vectors have different lengths or are empty, hold a
            non-finite or negative probability, or do not sum to one; or if
            ``scale`` is not finite.
    """
    p = np.asarray(probabilities, dtype=float)
    m = np.asarray(multipliers, dtype=float)
    if p.ndim != 1 or m.ndim != 1:
        raise ValueError(
            f"probabilities and multipliers must be 1-D, got {p.shape} and {m.shape}"
        )
    if p.size != m.size:
        raise ValueError(
            f"probabilities ({p.size}) and multipliers ({m.size}) must align"
        )
    if p.size == 0:
        raise ValueError("at least one state is required")
    if not np.isfinite(p).all() or not np.isfinite(m).all():
        raise ValueError("probabilities and multipliers must be finite")
    if (p < 0.0).any():
        raise ValueError(f"probabilities must be non-negative, got {p.tolist()}")
    total = float(p.sum())
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise ValueError(
            f"probabilities must sum to 1 within {PROBABILITY_SUM_TOLERANCE}, "
            f"got {total}"
        )
    scale = float(scale)
    if not np.isfinite(scale):
        raise ValueError(f"scale must be finite, got {scale}")
    return scale * float(p @ m)
