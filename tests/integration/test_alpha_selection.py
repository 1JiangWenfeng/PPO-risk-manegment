"""Validation-only alpha selection: stability rule, deterministic tie-breaks, guard.

The tests build synthetic :class:`~cvar_portfolio.alpha.selection.ValidationResult`
records directly -- selection only reads fold metrics, parameters and the scored
signal dates, never a score frame -- so each rule of design §10.3 can be isolated
without retraining a model.

Pinned behaviour:

* a candidate that wins a single fold by a wide margin but varies strongly
  across folds loses to a stable candidate, and the penalty (not the plain mean)
  is what decides it;
* the tie-break order is the documented one -- simpler model, lower turnover
  proxy, lower cross-fold NDCG variance, lexicographic config hash -- and the
  frozen record names the criterion that decided it;
* selection is deterministic (input order irrelevant, same hash);
* any selection input dated 2024 or later raises.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from cvar_portfolio.alpha.selection import (
    FoldMetrics,
    FrozenAlphaSpec,
    SelectionPolicy,
    ValidationResult,
    select_alpha_spec,
    turnover_proxy,
)
from cvar_portfolio.contracts import (
    COL_SCORE_PERCENTILE,
    COL_SIGNAL_DATE,
    COL_TS_CODE,
    DataContractError,
)

VALIDATION_DATES: tuple[dt.date, ...] = (
    dt.date(2021, 1, 8),
    dt.date(2021, 6, 4),
    dt.date(2022, 1, 7),
    dt.date(2022, 6, 3),
    dt.date(2023, 1, 6),
    dt.date(2023, 6, 2),
)

FEATURES = ("ret_20", "ret_5", "vol_20", "amihud_20", "p_low", "p_normal", "p_stress")


def make_result(
    candidate_id: str,
    fold_ndcg: tuple[float, float, float],
    *,
    rank_ic: float = 0.02,
    icir: float = 0.5,
    leaves: int = 15,
    depth: int = 0,
    turnover: float = 0.10,
    config_hash: str = "aaaaaaaaaaaaaaaa",
    signal_dates: tuple[dt.date, ...] = VALIDATION_DATES,
) -> ValidationResult:
    folds = tuple(
        FoldMetrics(
            name=f"fold_{index + 1}",
            mean_ndcg=float(value),
            mean_rank_ic=float(rank_ic),
            icir=float(icir),
            ic_std=0.05,
            n_groups=52,
            k=50,
        )
        for index, value in enumerate(fold_ndcg)
    )
    return ValidationResult(
        candidate_id=candidate_id,
        role="main",
        params={"num_leaves": leaves, "max_depth": depth, "learning_rate": 0.05},
        seeds=(7,),
        feature_names=FEATURES,
        config_hash=config_hash,
        folds=folds,
        pooled_ndcg=float(sum(fold_ndcg) / len(fold_ndcg)),
        pooled_rank_ic=float(rank_ic),
        pooled_icir=float(icir),
        signal_dates=signal_dates,
        turnover_proxy=float(turnover),
    )


# --------------------------------------------------------------------------- #
# Stability rule
# --------------------------------------------------------------------------- #
def test_one_exceptional_fold_loses_to_a_stable_candidate() -> None:
    # Plain mean NDCG favours ``unstable`` (0.2667 > 0.2200) and it also has the
    # higher Rank IC, but its three folds spread from 0.10 to 0.60.
    unstable = make_result(
        "unstable", (0.60, 0.10, 0.10), rank_ic=0.030, icir=0.80, config_hash="bbbb"
    )
    stable = make_result(
        "stable", (0.22, 0.22, 0.22), rank_ic=0.020, icir=0.50, config_hash="aaaa"
    )
    assert unstable.mean_ndcg > stable.mean_ndcg
    assert unstable.mean_rank_ic > stable.mean_rank_ic
    assert unstable.fold_ndcg_std > 0.25

    frozen = select_alpha_spec([unstable, stable], SelectionPolicy())
    assert frozen.candidate_id == "stable"
    assert frozen.fold_ndcg_std == pytest.approx(0.0)
    assert frozen.stability_adjusted_ndcg == pytest.approx(0.22)
    assert "stability_adjusted_ndcg" in frozen.tie_break_decision

    # The documented switch: with the penalty removed the mean wins again.
    unpenalised = select_alpha_spec([unstable, stable], SelectionPolicy(stability_penalty=0.0))
    assert unpenalised.candidate_id == "unstable"


def test_stability_penalty_magnitude_is_charged_per_fold_std() -> None:
    candidate = make_result("candidate", (0.30, 0.10, 0.20))
    expected_std = candidate.fold_ndcg_std
    assert expected_std == pytest.approx(0.1)
    assert candidate.stability_adjusted_ndcg(1.0) == pytest.approx(
        candidate.mean_ndcg - expected_std
    )
    assert candidate.stability_adjusted_ndcg(0.5) == pytest.approx(
        candidate.mean_ndcg - 0.5 * expected_std
    )


# --------------------------------------------------------------------------- #
# Tie-break order
# --------------------------------------------------------------------------- #
def test_tie_break_prefers_the_simpler_model() -> None:
    deep = make_result("deep", (0.25, 0.25, 0.25), leaves=31, config_hash="aaaa")
    shallow = make_result("shallow", (0.25, 0.25, 0.25), leaves=15, config_hash="zzzz")
    frozen = select_alpha_spec([deep, shallow], SelectionPolicy())
    assert frozen.candidate_id == "shallow"
    assert "num_leaves" in frozen.tie_break_decision


def test_tie_break_prefers_lower_turnover_proxy() -> None:
    high = make_result("high", (0.25, 0.25, 0.25), turnover=0.35, config_hash="aaaa")
    low = make_result("low", (0.25, 0.25, 0.25), turnover=0.12, config_hash="zzzz")
    frozen = select_alpha_spec([high, low], SelectionPolicy())
    assert frozen.candidate_id == "low"
    assert "turnover proxy" in frozen.tie_break_decision


def test_tie_break_prefers_lower_cross_fold_variance() -> None:
    # Equal plain mean and equal complexity; only the cross-fold spread differs.
    # With the penalty switched off the adjusted NDCG ties, so the explicit
    # variance tie-break has to decide.
    uneven = make_result("uneven", (0.30, 0.20, 0.25), config_hash="aaaa")
    even = make_result("even", (0.25, 0.25, 0.25), config_hash="zzzz")
    assert uneven.mean_ndcg == pytest.approx(even.mean_ndcg)
    frozen = select_alpha_spec([uneven, even], SelectionPolicy(stability_penalty=0.0))
    assert frozen.candidate_id == "even"
    assert "cross-fold NDCG std" in frozen.tie_break_decision
    # With the default penalty the same pair is already decided by criterion 1.
    penalised = select_alpha_spec([uneven, even], SelectionPolicy())
    assert penalised.candidate_id == "even"


def test_tie_break_falls_back_to_the_lexicographic_config_hash() -> None:
    left = make_result("left", (0.25, 0.25, 0.25), config_hash="aaaa1111")
    right = make_result("right", (0.25, 0.25, 0.25), config_hash="bbbb2222")
    frozen = select_alpha_spec([right, left], SelectionPolicy())
    assert frozen.candidate_id == "left"
    assert "config hash" in frozen.tie_break_decision


def test_selection_is_deterministic_and_order_independent() -> None:
    candidates = [
        make_result("a", (0.24, 0.23, 0.22), leaves=31, turnover=0.2, config_hash="c1"),
        make_result("b", (0.20, 0.21, 0.22), leaves=15, turnover=0.1, config_hash="c2"),
        make_result("c", (0.22, 0.22, 0.22), leaves=15, turnover=0.3, config_hash="c3"),
    ]
    first = select_alpha_spec(candidates, SelectionPolicy())
    second = select_alpha_spec(list(reversed(candidates)), SelectionPolicy())
    assert first.spec_hash == second.spec_hash
    assert first.candidate_id == second.candidate_id
    assert first.tie_break_decision == second.tie_break_decision


# --------------------------------------------------------------------------- #
# Frozen record
# --------------------------------------------------------------------------- #
def test_frozen_spec_records_features_params_seeds_and_metrics() -> None:
    winner = make_result("winner", (0.30, 0.26, 0.28), leaves=15, config_hash="abcd1234")
    frozen = select_alpha_spec([winner], SelectionPolicy())

    assert isinstance(frozen, FrozenAlphaSpec)
    assert frozen.feature_names == FEATURES  # order preserved, not re-sorted
    assert list(frozen.params) == sorted(frozen.params)
    assert frozen.seeds == (7,)
    assert [fold.name for fold in frozen.folds] == ["fold_1", "fold_2", "fold_3"]
    assert frozen.mean_ndcg == pytest.approx(0.28)
    assert frozen.worst_fold_ndcg == pytest.approx(0.26)
    assert frozen.candidate_hash == "abcd1234"
    assert frozen.pooled_ndcg == pytest.approx(winner.pooled_ndcg)
    assert "single candidate" in frozen.tie_break_decision
    assert len(frozen.spec_hash) == 16

    payload = frozen.as_dict()
    assert payload["features"] == list(FEATURES)
    assert payload["folds"][0]["name"] == "fold_1"
    assert "spec_hash" not in payload

    # The hash covers the parameters: a different candidate hashes differently.
    other = select_alpha_spec(
        [make_result("winner", (0.30, 0.26, 0.28), leaves=31, config_hash="abcd1234")],
        SelectionPolicy(),
    )
    assert other.spec_hash != frozen.spec_hash


def test_selection_rejects_final_test_dates() -> None:
    poisoned = make_result(
        "poisoned",
        (0.25, 0.25, 0.25),
        signal_dates=(*VALIDATION_DATES, dt.date(2024, 1, 5)),
    )
    with pytest.raises(DataContractError, match="final-test"):
        select_alpha_spec([poisoned], SelectionPolicy())


def test_selection_requires_a_candidate() -> None:
    with pytest.raises(ValueError, match="at least one candidate"):
        select_alpha_spec([], SelectionPolicy())


def test_selection_rejects_a_different_ndcg_truncation() -> None:
    winner = make_result("winner", (0.25, 0.25, 0.25))
    with pytest.raises(DataContractError, match="policy selects on NDCG"):
        select_alpha_spec([winner], SelectionPolicy(k=20))


# --------------------------------------------------------------------------- #
# Turnover proxy
# --------------------------------------------------------------------------- #
def test_turnover_proxy_counts_top_k_membership_changes() -> None:
    first, second, third = (dt.date(2023, 1, 6), dt.date(2023, 1, 13), dt.date(2023, 1, 20))
    frame = pl.DataFrame(
        {
            COL_SIGNAL_DATE: [first, first, first, second, second, second, third, third, third],
            COL_TS_CODE: ["A", "B", "C"] * 3,
            COL_SCORE_PERCENTILE: [1.0, 0.5, 0.0, 0.5, 1.0, 0.0, 1.0, 0.0, 0.5],
        }
    )
    # d1 {A,B}; d2 {B,A} unchanged; d3 {A,C} swaps one of two members.
    assert turnover_proxy(frame, k=2) == pytest.approx(0.25)
    # With k=1 the membership is {A}, {B}, {A}: both pairs change completely.
    assert turnover_proxy(frame, k=1) == pytest.approx(1.0)
    # A single signal date cannot show turnover.
    assert turnover_proxy(frame.filter(pl.col(COL_SIGNAL_DATE) == first), k=2) == 0.0
