"""Ranking metric contracts (design §9.1, §15.3; plan Stage 3 Task 1).

Every expected number below is derived by hand from the definitions in
:mod:`cvar_portfolio.alpha.metrics`:

* NDCG@k uses ``gain = 2**relevance_20 - 1`` and ``discount = log2(rank + 1)``
  (1-based rank) normalised by the ideal ordering inside the group;
* Rank IC is the Pearson correlation of the average-tie ranks, i.e. Spearman;
* ICIR is ``mean(IC) / std(IC, ddof=1) * sqrt(number of groups)`` with no extra
  annualisation.

The fixtures are deliberately tiny so each value can be reproduced with a
calculator, and the tie test fixes the documented ``ts_code`` tie-break.
"""

from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest

from cvar_portfolio.alpha.metrics import GroupRanking, RankingMetrics, ranking_metrics
from cvar_portfolio.contracts import DataContractError

DATE_1 = dt.date(2021, 1, 8)
DATE_2 = dt.date(2021, 1, 15)
DATE_3 = dt.date(2021, 1, 22)


def _frame(
    rows: list[tuple[dt.date, str, float, int, float]]
) -> pl.DataFrame:
    """Build ``(signal_date, ts_code, score, relevance_20, forward_vwap_return)``."""
    return pl.DataFrame(
        rows,
        schema={
            "signal_date": pl.Date,
            "ts_code": pl.String,
            "score": pl.Float64,
            "relevance_20": pl.Int64,
            "forward_vwap_return": pl.Float64,
        },
        orient="row",
    )


def _dcg(gains: list[float]) -> float:
    """Reference DCG: sum(gain / log2(rank + 1)) with a 1-based rank."""
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def _reference_ndcg(relevance_in_score_order: list[int]) -> float:
    gains = [2.0**value - 1.0 for value in relevance_in_score_order]
    ideal = sorted(gains, reverse=True)
    return _dcg(gains) / _dcg(ideal)


# --------------------------------------------------------------------------- #
# NDCG
# --------------------------------------------------------------------------- #
def test_ndcg_at_50_matches_the_first_hand_example() -> None:
    # Score order gives relevance 2, 5, 0, 3.
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 0.9, 2, 0.02),
            (DATE_1, "000002.SZ", 0.8, 5, 0.05),
            (DATE_1, "000003.SZ", 0.7, 0, -0.01),
            (DATE_1, "000004.SZ", 0.6, 3, 0.03),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score", label_col="forward_vwap_return")

    # Hand-computed with the reference formula.
    dcg = 3.0 / math.log2(2) + 31.0 / math.log2(3) + 0.0 + 7.0 / math.log2(5)
    idcg = 31.0 / math.log2(2) + 7.0 / math.log2(3) + 3.0 / math.log2(4)
    assert dcg / idcg == pytest.approx(0.6927404422088127, rel=1e-12)
    assert metrics.mean_ndcg == pytest.approx(dcg / idcg, rel=1e-12)
    assert metrics.per_group[0].ndcg == pytest.approx(_reference_ndcg([2, 5, 0, 3]))


def test_ndcg_at_50_matches_the_second_hand_example() -> None:
    # A perfect ordering of relevance 0..3 scores exactly 1.0.
    perfect = _frame(
        [
            (DATE_1, "000001.SZ", 4.0, 3, 0.03),
            (DATE_1, "000002.SZ", 3.0, 2, 0.02),
            (DATE_1, "000003.SZ", 2.0, 1, 0.01),
            (DATE_1, "000004.SZ", 1.0, 0, 0.00),
        ]
    )
    assert ranking_metrics(perfect, score_col="score").mean_ndcg == pytest.approx(1.0)

    # The reversed ordering is the hand-computed lower value.
    reversed_frame = _frame(
        [
            (DATE_2, "000001.SZ", 1.0, 3, 0.03),
            (DATE_2, "000002.SZ", 2.0, 2, 0.02),
            (DATE_2, "000003.SZ", 3.0, 1, 0.01),
            (DATE_2, "000004.SZ", 4.0, 0, 0.00),
        ]
    )
    metrics = ranking_metrics(
        reversed_frame, score_col="score", label_col="forward_vwap_return"
    )
    assert metrics.mean_ndcg == pytest.approx(0.547831481922746, rel=1e-12)

    # Hand check: 0 + 1/log2(3) + 3/log2(4) + 7/log2(5) over the ideal DCG.
    dcg = 0.0 + 1.0 / math.log2(3) + 3.0 / math.log2(4) + 7.0 / math.log2(5)
    idcg = 7.0 / math.log2(2) + 3.0 / math.log2(3) + 1.0 / math.log2(4)
    assert metrics.mean_ndcg == pytest.approx(dcg / idcg, rel=1e-12)


def test_ndcg_truncates_at_k_and_idealises_inside_the_group() -> None:
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 3.0, 0, 0.00),
            (DATE_1, "000002.SZ", 2.0, 19, 0.05),
            (DATE_1, "000003.SZ", 1.0, 5, 0.02),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score", k=2)

    # Only the first two scored rows are discounted; the ideal also keeps two.
    dcg = (2.0**0 - 1.0) / math.log2(2) + (2.0**19 - 1.0) / math.log2(3)
    idcg = (2.0**19 - 1.0) / math.log2(2) + (2.0**5 - 1.0) / math.log2(3)
    assert metrics.k == 2
    assert metrics.mean_ndcg == pytest.approx(dcg / idcg, rel=1e-12)


def test_ties_are_broken_by_ts_code_and_ignore_input_order() -> None:
    rows = [
        (DATE_1, "000001.SZ", 1.0, 0, 0.00),
        (DATE_1, "000002.SZ", 1.0, 5, 0.05),
    ]
    forward = ranking_metrics(_frame(rows), score_col="score")
    backward = ranking_metrics(_frame(list(reversed(rows))), score_col="score")

    # Equal scores -> ascending ts_code, so 000001 (relevance 0) is ranked first.
    assert forward.mean_ndcg == pytest.approx(_reference_ndcg([0, 5]), rel=1e-12)
    assert backward.mean_ndcg == forward.mean_ndcg


# --------------------------------------------------------------------------- #
# Rank IC
# --------------------------------------------------------------------------- #
def test_rank_ic_matches_hand_computed_spearman() -> None:
    # scores ranks 3,1,2,4; return ranks 4,1,3,2 -> d^2 = 1+0+1+4 = 6
    # rho = 1 - 6*6 / (4*(16-1)) = 0.4
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 3.0, 9, 0.4),
            (DATE_1, "000002.SZ", 1.0, 0, 0.1),
            (DATE_1, "000003.SZ", 2.0, 4, 0.3),
            (DATE_1, "000004.SZ", 4.0, 14, 0.2),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score", label_col="forward_vwap_return")

    assert metrics.n_groups == 1
    assert metrics.per_group[0].rank_ic == pytest.approx(0.4, rel=1e-12)
    assert metrics.mean_rank_ic == pytest.approx(0.4, rel=1e-12)
    assert metrics.ic_hit_rate == pytest.approx(1.0)


def test_icir_matches_hand_computation_on_three_groups() -> None:
    # Each group holds five names scored 1..5, so the return ranks decide the IC:
    #   group 1: return ranks 1,4,2,5,3 -> sum d^2 = 10 -> rho = 1 - 10/20 = 0.5
    #   group 2: return ranks 4,2,1,5,3 -> sum d^2 = 18 -> rho = 1 - 18/20 = 0.1
    #   group 3: return ranks 5,3,1,2,4 -> sum d^2 = 26 -> rho = 1 - 26/20 = -0.3
    fixture = [
        (DATE_1, "000001.SZ", 1.0, 0, 0.1),
        (DATE_1, "000002.SZ", 2.0, 1, 0.4),
        (DATE_1, "000003.SZ", 3.0, 2, 0.2),
        (DATE_1, "000004.SZ", 4.0, 3, 0.5),
        (DATE_1, "000005.SZ", 5.0, 4, 0.3),
        (DATE_2, "000001.SZ", 1.0, 0, 0.4),
        (DATE_2, "000002.SZ", 2.0, 1, 0.2),
        (DATE_2, "000003.SZ", 3.0, 2, 0.1),
        (DATE_2, "000004.SZ", 4.0, 3, 0.5),
        (DATE_2, "000005.SZ", 5.0, 4, 0.3),
        (DATE_3, "000001.SZ", 1.0, 0, 0.5),
        (DATE_3, "000002.SZ", 2.0, 1, 0.3),
        (DATE_3, "000003.SZ", 3.0, 2, 0.1),
        (DATE_3, "000004.SZ", 4.0, 3, 0.2),
        (DATE_3, "000005.SZ", 5.0, 4, 0.4),
    ]
    metrics = ranking_metrics(_frame(fixture), score_col="score")

    ics = [group.rank_ic for group in metrics.per_group]
    assert ics == pytest.approx([0.5, 0.1, -0.3], rel=1e-12)
    assert metrics.n_groups == 3
    assert metrics.mean_rank_ic == pytest.approx(0.1, rel=1e-12)
    assert metrics.ic_std == pytest.approx(0.4, rel=1e-12)
    # mean / std(ddof=1) * sqrt(3) = 0.25 * sqrt(3)
    assert metrics.icir == pytest.approx(0.25 * math.sqrt(3.0), rel=1e-12)
    assert metrics.ic_hit_rate == pytest.approx(2.0 / 3.0)


# --------------------------------------------------------------------------- #
# Edge cases and contracts
# --------------------------------------------------------------------------- #
def test_single_group_returns_zero_icir_without_raising() -> None:
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 2.0, 3, 0.03),
            (DATE_1, "000002.SZ", 1.0, 0, 0.00),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score")

    assert isinstance(metrics, RankingMetrics)
    assert isinstance(metrics.per_group[0], GroupRanking)
    assert metrics.n_groups == 1
    assert metrics.ic_std == 0.0
    assert metrics.icir == 0.0  # documented: a single group has no dispersion
    assert metrics.mean_rank_ic == pytest.approx(1.0)


def test_constant_score_group_scores_zero_ic_but_is_counted() -> None:
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 1.0, 3, 0.03),
            (DATE_1, "000002.SZ", 1.0, 0, 0.00),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score", label_col="forward_vwap_return")

    assert metrics.n_groups == 1
    assert metrics.mean_rank_ic == 0.0
    assert metrics.ic_hit_rate == 0.0


def test_group_count_covers_every_signal_date() -> None:
    frame = _frame(
        [
            (DATE_1, "000001.SZ", 2.0, 1, 0.02),
            (DATE_1, "000002.SZ", 1.0, 0, 0.00),
            (DATE_3, "000001.SZ", 1.0, 0, 0.02),
            (DATE_3, "000002.SZ", 2.0, 1, 0.00),
        ]
    )
    metrics = ranking_metrics(frame, score_col="score")
    assert metrics.n_groups == 2
    assert [group.signal_date for group in metrics.per_group] == [DATE_1, DATE_3]


def test_non_finite_scores_are_rejected() -> None:
    frame = _frame(
        [
            (DATE_1, "000001.SZ", float("nan"), 1, 0.02),
            (DATE_1, "000002.SZ", 1.0, 0, 0.00),
        ]
    )
    with pytest.raises(DataContractError, match="non-finite"):
        ranking_metrics(frame, score_col="score")


def test_missing_columns_and_bad_k_are_rejected() -> None:
    frame = _frame([(DATE_1, "000001.SZ", 1.0, 0, 0.0)])
    with pytest.raises(DataContractError, match="missing required column"):
        ranking_metrics(frame.drop("score"), score_col="score")
    with pytest.raises(ValueError, match="k must be positive"):
        ranking_metrics(frame, score_col="score", k=0)
