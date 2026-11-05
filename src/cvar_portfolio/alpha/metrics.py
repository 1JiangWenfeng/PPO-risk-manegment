"""Ranking metrics for the alpha models (design §9.1, §15.3; plan Stage 3 Task 1).

All metrics are computed **per weekly query group** (one ``signal_date``) and
then aggregated, because the cross-sectional ordering inside a date is the only
thing the portfolio layer consumes.

Definitions (pinned by ``tests/unit/alpha/test_metrics.py``)
------------------------------------------------------------
NDCG@k
    Graded gain is ``2 ** relevance_20 - 1`` and the discount is
    ``log2(rank + 1)`` with a 1-based rank, so ``NDCG@k = DCG@k / IDCG@k`` where
    ``IDCG@k`` sorts the same gains descending (the ideal ordering *inside the
    group*). A group whose ideal DCG is 0 (every relevance is 0) scores 0.0.
    Ties in the model score are broken by ``ts_code`` ascending, so the metric
    is deterministic and never depends on the input row order.
Rank IC
    Spearman correlation between the model score and the continuous
    ``forward_vwap_return`` of the same group. Ranks use average ties, so the
    value is exactly the Pearson correlation of the two rank vectors. A group
    with fewer than two rows, or with a constant score or constant label, has
    an undefined correlation and is recorded as ``0.0`` (documented default --
    it keeps the group count honest instead of silently shrinking the sample).
ICIR
    ``mean(IC) / std(IC, ddof=1) * sqrt(number of groups)``. This is the weekly
    information ratio scaled by the square root of the number of weekly groups,
    i.e. the same convention as a t-statistic. **No** further annualisation
    (``sqrt(52)``) is applied, and none should be mixed in elsewhere: the
    reported number is therefore comparable across validation years only when
    the group count is reported alongside it.
IC hit rate
    Share of groups with a strictly positive IC. Groups with ``IC == 0`` (ties
    or a degenerate group) count as misses.

Only the validation-window frames are expected to reach this function; it does
no date filtering itself and must never see final-test rows before the freeze
(design §16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import polars as pl

from ..contracts import (
    COL_FORWARD_VWAP_RETURN,
    COL_RELEVANCE_20,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    DataContractError,
)

__all__ = [
    "DEFAULT_LABEL_COLUMN",
    "GroupRanking",
    "RELEVANCE_COLUMN",
    "RankingMetrics",
    "ranking_metrics",
]

#: Graded-relevance column of design §9.1 (fixed, always the NDCG input).
RELEVANCE_COLUMN: str = COL_RELEVANCE_20

#: Canonical continuous label used for Rank IC.
DEFAULT_LABEL_COLUMN: str = COL_FORWARD_VWAP_RETURN


@dataclass(frozen=True, slots=True)
class GroupRanking:
    """Per-date diagnostics kept alongside the aggregate metrics."""

    signal_date: date
    n_obs: int
    ndcg: float
    rank_ic: float


@dataclass(frozen=True, slots=True)
class RankingMetrics:
    """Aggregated ranking quality over every query group of a frame.

    Attributes:
        mean_ndcg: Mean NDCG@``k`` over the groups.
        mean_rank_ic: Mean weekly Rank IC over the groups.
        ic_std: Standard deviation of the weekly IC (``ddof=1``; 0.0 with a
            single group).
        icir: ``mean_rank_ic / ic_std * sqrt(n_groups)`` (0.0 when ``ic_std`` is
            0), see the module docstring for the exact scaling.
        ic_hit_rate: Share of groups with a strictly positive IC.
        n_groups: Number of query groups (weekly signal dates) evaluated.
        k: Truncation used for NDCG.
        per_group: :class:`GroupRanking` per group, in ascending date order.
    """

    mean_ndcg: float
    mean_rank_ic: float
    ic_std: float
    icir: float
    ic_hit_rate: float
    n_groups: int
    k: int
    per_group: tuple[GroupRanking, ...]


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties replaced by their average (deterministic)."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and sorted_values[stop + 1] == sorted_values[start]:
            stop += 1
        ranks[order[start : stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    left_centred = left - left.mean()
    right_centred = right - right.mean()
    denominator = math.sqrt(float(left_centred @ left_centred)) * math.sqrt(
        float(right_centred @ right_centred)
    )
    if denominator == 0.0:
        return 0.0
    return float(left_centred @ right_centred) / denominator


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2:
        return 0.0
    return _pearson(_average_ranks(left), _average_ranks(right))


def _finite_vector(frame: pl.DataFrame, column: str) -> np.ndarray:
    series = frame[column]
    nulls = series.null_count()
    values = series.cast(pl.Float64).to_numpy()
    if nulls:
        raise DataContractError(
            f"ranking_metrics: column {column!r} has {nulls} null value(s)"
        )
    if not np.isfinite(values).all():
        count = int((~np.isfinite(values)).sum())
        raise DataContractError(
            f"ranking_metrics: column {column!r} has {count} non-finite value(s); "
            "rank metrics are undefined on NaN or infinite scores/labels"
        )
    return values


def ranking_metrics(
    frame: pl.DataFrame,
    *,
    score_col: str,
    label_col: str = DEFAULT_LABEL_COLUMN,
    k: int = 50,
) -> RankingMetrics:
    """Compute NDCG@k, weekly Rank IC and ICIR for every query group.

    Args:
        frame: Model scores joined with labels; must carry ``signal_date``, the
            ordered ``ts_code`` tie-break column, ``score_col``, ``label_col``
            and the graded :data:`RELEVANCE_COLUMN` (``relevance_20``).
        score_col: Column holding the model score (higher is better).
        label_col: Column holding the continuous executable return used for
            Rank IC -- canonically ``forward_vwap_return``.
        k: NDCG truncation; groups smaller than ``k`` use their own length.

    Returns:
        :class:`RankingMetrics` with the aggregate values and the per-group
        diagnostics.

    Raises:
        DataContractError: On a missing column, an empty frame, a null or
            non-finite score/label, or a non-integral relevance column.
        TypeError: If ``frame`` is not a Polars DataFrame.
        ValueError: If ``k`` is not positive.
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"frame must be a polars DataFrame, got {type(frame).__name__}")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be positive, got {k}")
    required = (COL_SIGNAL_DATE, COL_TS_CODE, score_col, label_col, RELEVANCE_COLUMN)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataContractError(
            "ranking_metrics: frame is missing required column(s): " + ", ".join(missing)
        )
    if frame.height == 0:
        raise DataContractError("ranking_metrics: frame has no rows")

    relevance = frame[RELEVANCE_COLUMN]
    if not relevance.dtype.is_integer():
        raise DataContractError(
            f"ranking_metrics: {RELEVANCE_COLUMN!r} must be an integer column, got "
            f"{relevance.dtype}"
        )
    if relevance.null_count():
        raise DataContractError(
            f"ranking_metrics: {RELEVANCE_COLUMN!r} has {relevance.null_count()} null "
            "value(s)"
        )

    ordered = frame.sort([COL_SIGNAL_DATE, COL_TS_CODE])
    per_group: list[GroupRanking] = []
    for group in ordered.partition_by(COL_SIGNAL_DATE, maintain_order=True):
        signal_date = group[COL_SIGNAL_DATE][0]
        if isinstance(signal_date, datetime):  # pragma: no cover - defensive
            signal_date = signal_date.date()
        scores = _finite_vector(group, score_col)
        labels = _finite_vector(group, label_col)
        gains_source = group[RELEVANCE_COLUMN].cast(pl.Float64).to_numpy()
        # Deterministic ordering: score descending, ts_code ascending on ties.
        ranked = group.sort(
            [score_col, COL_TS_CODE], descending=[True, False]
        )
        gains = (np.power(2.0, ranked[RELEVANCE_COLUMN].cast(pl.Float64).to_numpy()) - 1.0)
        discounts = np.log2(np.arange(1, gains.size + 1, dtype=float) + 1.0)
        dcg = float(np.sum((gains / discounts)[:k]))
        ideal = np.power(2.0, np.sort(gains_source)[::-1]) - 1.0
        idcg = float(np.sum((ideal / discounts)[:k]))
        ndcg = dcg / idcg if idcg > 0.0 else 0.0

        per_group.append(
            GroupRanking(
                signal_date=signal_date,
                n_obs=group.height,
                ndcg=float(ndcg),
                rank_ic=_spearman(scores, labels),
            )
        )

    ics = np.asarray([group.rank_ic for group in per_group], dtype=float)
    ndcgs = np.asarray([group.ndcg for group in per_group], dtype=float)
    n_groups = len(per_group)
    mean_ic = float(ics.mean())
    ic_std = float(ics.std(ddof=1)) if n_groups > 1 else 0.0
    icir = mean_ic / ic_std * math.sqrt(n_groups) if ic_std > 0.0 else 0.0
    return RankingMetrics(
        mean_ndcg=float(ndcgs.mean()),
        mean_rank_ic=mean_ic,
        ic_std=ic_std,
        icir=float(icir),
        ic_hit_rate=float(np.mean(ics > 0.0)),
        n_groups=n_groups,
        k=k,
        per_group=tuple(per_group),
    )
