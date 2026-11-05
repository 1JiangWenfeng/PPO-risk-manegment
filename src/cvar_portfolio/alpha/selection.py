"""Validation-only alpha selection and the frozen specification (design §10.3).

Selection runs on the three annual validation folds only. The final-test period
is never an input: :func:`select_alpha_spec` raises if any ``ValidationResult``
carries a signal date at or after the policy's ``final_test_start``
(2024-01-01), so a frozen spec can never be motivated by test-period rows
(design §16, AGENTS.md §4.3).

Ranking key (documented order, highest priority first)
------------------------------------------------------
1. **stability-adjusted NDCG@50** --
   ``mean_fold_ndcg - stability_penalty * std_fold_ndcg`` (sample standard
   deviation, ``ddof=1``). NDCG@50 is the primary criterion of design §10.3, and
   the penalty is what turns its *cross-fold stability* into part of the same
   criterion: a candidate that wins one fold by a wide margin but varies wildly
   across folds is pushed below a stable candidate even though its plain mean is
   higher. With ``stability_penalty = 0`` the rule reduces to the unadjusted
   mean.
2. **mean Rank IC** across folds.
3. **mean ICIR** across folds (``mean_ic / ic_std * sqrt(n_groups)`` exactly as
   :mod:`cvar_portfolio.alpha.metrics` defines it; no annualisation).
4. **simpler model** -- fewer ``num_leaves``, then shallower ``max_depth``
   (an absent/``0`` depth means unlimited and is treated as the deepest).
5. **lower predicted turnover proxy** -- mean share of the Top-50 that changes
   between consecutive validation signal dates (see :func:`turnover_proxy`).
6. **lower cross-fold NDCG standard deviation**.
7. **lexicographic config hash** (ascending), the final deterministic tie-break.

Because steps 1-7 form a total order over distinct config hashes, the selection
is deterministic: the same inputs always produce the same frozen spec and the
same ``tie_break_decision`` text naming the criterion that separated the winner
from the runner-up.

Frozen record
-------------
:class:`FrozenAlphaSpec` stores the selected ordered features, the exact
hyperparameters, the seeds, the per-fold and pooled metrics, the tie-break
decision text and a hash over all of it, so the downstream stages can assert the
alpha configuration they consume is exactly the one that was frozen.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import Any, Mapping, Sequence

import polars as pl

from ..config import canonical_json
from ..contracts import COL_SCORE_PERCENTILE, COL_SIGNAL_DATE, COL_TS_CODE, DataContractError
from .metrics import RankingMetrics

__all__ = [
    "FrozenAlphaSpec",
    "FoldMetrics",
    "SelectionPolicy",
    "ValidationResult",
    "pool_ranking_metrics",
    "select_alpha_spec",
    "turnover_proxy",
]

#: Default final-test start of design §10.1; selection refuses later dates.
FINAL_TEST_START = date(2024, 1, 1)

#: Top-k membership used by the turnover proxy (same k as NDCG@50).
DEFAULT_TOP_K = 50

#: ``max_depth`` value used when a candidate does not limit tree depth.
_UNLIMITED_DEPTH = 1_000_000

#: Characters of the canonical hashes written into the frozen record.
_HASH_CHARS = 16


# --------------------------------------------------------------------------- #
# Metrics records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class FoldMetrics:
    """Ranking quality of one candidate on one validation fold.

    Attributes:
        name: Fold name (``fold_1``...``fold_3``).
        mean_ndcg: Mean weekly NDCG@``k`` of the fold.
        mean_rank_ic: Mean weekly Rank IC of the fold.
        icir: ``mean_rank_ic / ic_std * sqrt(n_groups)`` of the fold.
        ic_std: Standard deviation of the weekly IC (``ddof=1``).
        n_groups: Number of scored signal dates.
        k: NDCG truncation.
    """

    name: str
    mean_ndcg: float
    mean_rank_ic: float
    icir: float
    ic_std: float
    n_groups: int
    k: int = DEFAULT_TOP_K

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("fold name must be a non-empty string")
        for field_name in ("mean_ndcg", "mean_rank_ic", "icir", "ic_std"):
            value = getattr(self, field_name)
            if not isinstance(value, float):
                raise TypeError(f"{field_name} must be a float, got {type(value).__name__}")
        if self.n_groups < 1:
            raise ValueError(f"n_groups must be positive, got {self.n_groups}")

    @classmethod
    def from_ranking_metrics(cls, name: str, metrics: RankingMetrics) -> "FoldMetrics":
        """Convert the per-fold :class:`RankingMetrics` into the fold record."""
        if not isinstance(metrics, RankingMetrics):
            raise TypeError(
                f"metrics must be a RankingMetrics, got {type(metrics).__name__}"
            )
        return cls(
            name=name,
            mean_ndcg=float(metrics.mean_ndcg),
            mean_rank_ic=float(metrics.mean_rank_ic),
            icir=float(metrics.icir),
            ic_std=float(metrics.ic_std),
            n_groups=int(metrics.n_groups),
            k=int(metrics.k),
        )


def pool_ranking_metrics(
    metrics: Sequence[RankingMetrics],
) -> tuple[float, float, float]:
    """Pool per-fold metrics over all their query groups.

    The pooled NDCG@50 and mean Rank IC are the unweighted means over *every*
    group of every fold (so a fold with more signal dates weighs more, unlike
    the fold-mean used for selection), and the pooled ICIR is recomputed from
    the pooled weekly IC series with the same formula as
    :func:`~cvar_portfolio.alpha.metrics.ranking_metrics`.

    Returns:
        ``(pooled_ndcg, pooled_rank_ic, pooled_icir)``.
    """
    ndcgs: list[float] = []
    ics: list[float] = []
    for entry in metrics:
        if not isinstance(entry, RankingMetrics):
            raise TypeError(
                f"metrics must hold RankingMetrics, got {type(entry).__name__}"
            )
        ndcgs.extend(float(group.ndcg) for group in entry.per_group)
        ics.extend(float(group.rank_ic) for group in entry.per_group)
    if not ndcgs:
        raise ValueError("pool_ranking_metrics needs at least one query group")
    n_groups = len(ics)
    mean_ic = sum(ics) / n_groups
    if n_groups > 1:
        variance = sum((value - mean_ic) ** 2 for value in ics) / (n_groups - 1)
        ic_std = variance**0.5
    else:
        ic_std = 0.0
    icir = mean_ic / ic_std * n_groups**0.5 if ic_std > 0.0 else 0.0
    return (sum(ndcgs) / n_groups, mean_ic, icir)


# --------------------------------------------------------------------------- #
# Candidate results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Validation evidence of one candidate hyperparameter configuration.

    Attributes:
        candidate_id: Human-facing label of the candidate (e.g. the grid index
            or a short parameter description).
        role: ``"main"`` or ``"ablation"``; which model family was evaluated.
        params: The exact LightGBM parameter set that produced the scores.
        seeds: Seed list averaged inside every monthly model version.
        feature_names: Ordered model inputs used by the walk-forward.
        config_hash: Hash of the model identity (from
            :attr:`~cvar_portfolio.alpha.walkforward.AlphaModelSpec.config_hash`).
        folds: Per-fold metrics, one :class:`FoldMetrics` per validation fold.
        pooled_ndcg: NDCG@50 pooled over all groups of all folds.
        pooled_rank_ic: Mean weekly Rank IC pooled over all groups.
        pooled_icir: ICIR recomputed on the pooled weekly IC series.
        signal_dates: Every validation signal date the candidate was scored on;
            :func:`select_alpha_spec` refuses any date at or after the final-test
            start.
        turnover_proxy: Mean Top-50 membership change between consecutive
            validation signal dates (:func:`turnover_proxy`).
    """

    candidate_id: str
    role: str
    params: Mapping[str, float | int]
    seeds: tuple[int, ...]
    feature_names: tuple[str, ...]
    config_hash: str
    folds: tuple[FoldMetrics, ...]
    pooled_ndcg: float
    pooled_rank_ic: float
    pooled_icir: float
    signal_dates: tuple[date, ...]
    turnover_proxy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if not self.params:
            raise ValueError(f"{self.candidate_id}: params must not be empty")
        if not self.seeds:
            raise ValueError(f"{self.candidate_id}: seeds must not be empty")
        if not self.feature_names:
            raise ValueError(f"{self.candidate_id}: feature_names must not be empty")
        if not isinstance(self.config_hash, str) or not self.config_hash:
            raise ValueError(f"{self.candidate_id}: config_hash must be a string")
        folds = tuple(self.folds)
        if not folds:
            raise ValueError(f"{self.candidate_id}: at least one fold is required")
        names = [fold.name for fold in folds]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.candidate_id}: duplicate fold names {names}")
        object.__setattr__(self, "folds", folds)
        dates = tuple(sorted(set(self.signal_dates)))
        if not dates:
            raise ValueError(f"{self.candidate_id}: signal_dates must not be empty")
        if len(dates) != len(self.signal_dates):
            raise ValueError(f"{self.candidate_id}: signal_dates must be unique")
        object.__setattr__(self, "signal_dates", dates)
        if self.turnover_proxy < 0.0:
            raise ValueError(
                f"{self.candidate_id}: turnover_proxy must be non-negative, got "
                f"{self.turnover_proxy}"
            )

    # -- derived fold statistics --------------------------------------------
    @property
    def mean_ndcg(self) -> float:
        """Unweighted mean of the per-fold NDCG@50 (one vote per fold)."""
        return sum(fold.mean_ndcg for fold in self.folds) / len(self.folds)

    @property
    def mean_rank_ic(self) -> float:
        return sum(fold.mean_rank_ic for fold in self.folds) / len(self.folds)

    @property
    def mean_icir(self) -> float:
        return sum(fold.icir for fold in self.folds) / len(self.folds)

    @property
    def fold_ndcg_std(self) -> float:
        """Sample standard deviation (``ddof=1``) of the per-fold NDCG@50."""
        values = [fold.mean_ndcg for fold in self.folds]
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5

    @property
    def worst_fold_ndcg(self) -> float:
        return min(fold.mean_ndcg for fold in self.folds)

    def stability_adjusted_ndcg(self, stability_penalty: float) -> float:
        """``mean_ndcg - stability_penalty * fold_ndcg_std`` (primary criterion)."""
        return self.mean_ndcg - stability_penalty * self.fold_ndcg_std


# --------------------------------------------------------------------------- #
# Policy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SelectionPolicy:
    """Frozen selection rule of design §10.3.

    Attributes:
        stability_penalty: Weight of the cross-fold NDCG standard deviation in
            the primary criterion. ``0.0`` reduces selection to the plain mean
            NDCG@50; the default ``1.0`` makes a one-fold outlier lose to a
            stable candidate of equal or slightly lower mean.
        final_test_start: First date of the locked final-test period; any
            selection input at or after it raises.
        k: NDCG truncation the fold metrics were computed with.
    """

    stability_penalty: float = 1.0
    final_test_start: date = FINAL_TEST_START
    k: int = DEFAULT_TOP_K

    def __post_init__(self) -> None:
        if isinstance(self.stability_penalty, bool) or not isinstance(
            self.stability_penalty, (int, float)
        ):
            raise TypeError("stability_penalty must be a number")
        if self.stability_penalty < 0.0:
            raise ValueError(
                f"stability_penalty must be non-negative, got {self.stability_penalty}"
            )
        if not isinstance(self.final_test_start, date):
            raise TypeError("final_test_start must be a date")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError(f"k must be a positive int, got {self.k!r}")

    @property
    def policy_hash(self) -> str:
        return _digest(
            {
                "stability_penalty": float(self.stability_penalty),
                "final_test_start": self.final_test_start,
                "k": self.k,
                "ranking_key": [
                    "stability_adjusted_ndcg",
                    "mean_rank_ic",
                    "mean_icir",
                    "num_leaves",
                    "max_depth",
                    "turnover_proxy",
                    "fold_ndcg_std",
                    "config_hash",
                ],
            }
        )


# --------------------------------------------------------------------------- #
# Turnover proxy
# --------------------------------------------------------------------------- #
def turnover_proxy(
    scores: pl.DataFrame,
    *,
    k: int = DEFAULT_TOP_K,
    score_col: str = COL_SCORE_PERCENTILE,
) -> float:
    """Mean share of the Top-``k`` that changes between consecutive dates.

    The proxy estimates how much the downstream Top-50 selection would have to
    trade between two adjacent validation signal dates *without* touching any
    return, cost or portfolio input: it only reads the score table. Members are
    taken per signal date by a descending score with the ``ts_code`` ascending
    tie-break (the canonical ordering of
    :func:`~cvar_portfolio.alpha.base.score_frame`), truncated to ``k`` and to
    the smallest group size.

    Returns:
        For each consecutive date pair ``1 - |intersection| / effective_k``,
        averaged over the pairs. ``0.0`` when fewer than two signal dates are
        present (no turnover can be measured).

    Raises:
        DataContractError: If the frame lacks the key/score columns or a score is
            null.
    """
    if not isinstance(scores, pl.DataFrame):
        raise TypeError(f"scores must be a polars DataFrame, got {type(scores).__name__}")
    missing = [
        column
        for column in (COL_SIGNAL_DATE, COL_TS_CODE, score_col)
        if column not in scores.columns
    ]
    if missing:
        raise DataContractError(
            "turnover_proxy: frame is missing required column(s): " + ", ".join(missing)
        )
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    if scores[score_col].null_count():
        raise DataContractError(
            f"turnover_proxy: {score_col!r} has {scores[score_col].null_count()} null "
            "value(s); a null score cannot be ranked"
        )
    dates = scores[COL_SIGNAL_DATE].unique().sort().to_list()
    if len(dates) < 2:
        return 0.0
    ordered = scores.sort(
        [COL_SIGNAL_DATE, score_col, COL_TS_CODE], descending=[False, True, False]
    )
    members: list[set[str]] = [
        set(group[COL_TS_CODE].head(k).to_list())
        for group in ordered.partition_by(COL_SIGNAL_DATE, maintain_order=True)
    ]
    changes: list[float] = []
    for previous, current in zip(members, members[1:]):
        effective = min(k, len(previous), len(current))
        if effective == 0:
            continue
        changes.append(1.0 - len(previous & current) / effective)
    if not changes:
        return 0.0
    return float(sum(changes) / len(changes))


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def _simplicity(params: Mapping[str, float | int]) -> tuple[int, int]:
    """``(num_leaves, effective max_depth)``; smaller is simpler."""
    leaves = int(params.get("num_leaves", 0))
    depth = int(params.get("max_depth", 0))
    return (leaves, depth if depth > 0 else _UNLIMITED_DEPTH)


def _ranking_key(result: ValidationResult, policy: SelectionPolicy) -> tuple:
    leaves, depth = _simplicity(result.params)
    return (
        -result.stability_adjusted_ndcg(policy.stability_penalty),
        -result.mean_rank_ic,
        -result.mean_icir,
        leaves,
        depth,
        result.turnover_proxy,
        result.fold_ndcg_std,
        result.config_hash,
    )


_CRITERIA: tuple[str, ...] = (
    "stability_adjusted_ndcg",
    "mean_rank_ic",
    "mean_icir",
    "num_leaves",
    "max_depth",
    "turnover_proxy",
    "fold_ndcg_std",
    "config_hash",
)


def _decision_text(
    winner: ValidationResult,
    runner_up: ValidationResult | None,
    policy: SelectionPolicy,
    position: int | None,
) -> str:
    """Human-readable record of which criterion decided the selection."""
    headline = (
        f"stability_adjusted_ndcg={winner.stability_adjusted_ndcg(policy.stability_penalty):.6f} "
        f"(mean_ndcg={winner.mean_ndcg:.6f} - {policy.stability_penalty:g} * "
        f"fold_ndcg_std={winner.fold_ndcg_std:.6f})"
    )
    if runner_up is None:
        return f"single candidate; {headline}"
    margin = (
        runner_up.stability_adjusted_ndcg(policy.stability_penalty)
        - winner.stability_adjusted_ndcg(policy.stability_penalty)
    )
    if position == 0:
        return (
            f"primary criterion {headline} beats runner-up "
            f"{runner_up.candidate_id} by {margin:.6f}"
        )
    reason = {
        1: f"tie on stability-adjusted NDCG@50; higher mean Rank IC "
        f"({winner.mean_rank_ic:.6f} vs {runner_up.mean_rank_ic:.6f})",
        2: f"tie on NDCG@50 and Rank IC; higher mean ICIR "
        f"({winner.mean_icir:.6f} vs {runner_up.mean_icir:.6f})",
        3: f"tie on NDCG@50, Rank IC and ICIR; fewer num_leaves "
        f"({int(winner.params.get('num_leaves', 0))} vs "
        f"{int(runner_up.params.get('num_leaves', 0))})",
        4: "tie on NDCG@50, Rank IC, ICIR and num_leaves; shallower max_depth",
        5: f"tie on the model-complexity criteria; lower turnover proxy "
        f"({winner.turnover_proxy:.6f} vs {runner_up.turnover_proxy:.6f})",
        6: f"tie on NDCG@50 criteria; lower cross-fold NDCG std "
        f"({winner.fold_ndcg_std:.6f} vs {runner_up.fold_ndcg_std:.6f})",
        7: f"fully tied; lexicographic config hash "
        f"({winner.config_hash} < {runner_up.config_hash})",
    }[position]
    return f"{headline}; {reason}"


@dataclass(frozen=True, slots=True)
class FrozenAlphaSpec:
    """Frozen alpha configuration: features, parameters, seeds, evidence, hash.

    Every field is copied out of the winning :class:`ValidationResult` so the
    record does not depend on any in-memory dataset, and :attr:`spec_hash`
    covers all of it -- downstream stages can assert the alpha configuration
    they consume is exactly the frozen one.
    """

    role: str
    candidate_id: str
    params: Mapping[str, float | int]
    seeds: tuple[int, ...]
    feature_names: tuple[str, ...]
    folds: tuple[FoldMetrics, ...]
    pooled_ndcg: float
    pooled_rank_ic: float
    pooled_icir: float
    mean_ndcg: float
    mean_rank_ic: float
    mean_icir: float
    worst_fold_ndcg: float
    fold_ndcg_std: float
    stability_adjusted_ndcg: float
    turnover_proxy: float
    candidate_hash: str
    policy_hash: str
    tie_break_decision: str

    def as_dict(self) -> dict[str, Any]:
        """Canonical mapping of the frozen record (without :attr:`spec_hash`)."""
        return {
            "role": self.role,
            "candidate_id": self.candidate_id,
            "params": {name: self.params[name] for name in sorted(self.params)},
            "seeds": list(self.seeds),
            "features": list(self.feature_names),
            "folds": [
                {
                    "name": fold.name,
                    "mean_ndcg": fold.mean_ndcg,
                    "mean_rank_ic": fold.mean_rank_ic,
                    "icir": fold.icir,
                    "ic_std": fold.ic_std,
                    "n_groups": fold.n_groups,
                    "k": fold.k,
                }
                for fold in self.folds
            ],
            "pooled_ndcg": self.pooled_ndcg,
            "pooled_rank_ic": self.pooled_rank_ic,
            "pooled_icir": self.pooled_icir,
            "mean_ndcg": self.mean_ndcg,
            "mean_rank_ic": self.mean_rank_ic,
            "mean_icir": self.mean_icir,
            "worst_fold_ndcg": self.worst_fold_ndcg,
            "fold_ndcg_std": self.fold_ndcg_std,
            "stability_adjusted_ndcg": self.stability_adjusted_ndcg,
            "turnover_proxy": self.turnover_proxy,
            "candidate_hash": self.candidate_hash,
            "policy_hash": self.policy_hash,
            "tie_break_decision": self.tie_break_decision,
        }

    @property
    def spec_hash(self) -> str:
        return _digest(self.as_dict())


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = canonical_json(dict(payload)).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:_HASH_CHARS]


def select_alpha_spec(
    results: list[ValidationResult], policy: SelectionPolicy
) -> FrozenAlphaSpec:
    """Pick the validation winner and freeze its configuration.

    Args:
        results: One :class:`ValidationResult` per candidate hyperparameter
            configuration, all evaluated with the same folds and features.
        policy: Frozen selection rule (stability penalty and final-test guard).

    Returns:
        :class:`FrozenAlphaSpec` recording the winner, its evidence, the
        criterion that decided the ranking and a hash over the whole record.

    Raises:
        ValueError: If ``results`` is empty or a candidate has no fold metrics.
        DataContractError: If any candidate was scored on a signal date at or
            after ``policy.final_test_start`` (the final test is not a selection
            input).
        TypeError: If an input has the wrong type.
    """
    if not isinstance(policy, SelectionPolicy):
        raise TypeError(
            f"policy must be a SelectionPolicy, got {type(policy).__name__}"
        )
    candidates = list(results)
    if not candidates:
        raise ValueError("select_alpha_spec needs at least one candidate result")
    for result in candidates:
        if not isinstance(result, ValidationResult):
            raise TypeError(
                "results must hold ValidationResult records, got "
                f"{type(result).__name__}"
            )
        late = [
            value
            for value in result.signal_dates
            if value >= policy.final_test_start
        ]
        if late:
            raise DataContractError(
                f"{result.candidate_id}: {len(late)} selection signal date(s) fall at "
                f"or after the locked final-test start {policy.final_test_start} "
                f"(first {late[0]}); the final test is not a selection input"
            )
        for fold in result.folds:
            if fold.k != policy.k:
                raise DataContractError(
                    f"{result.candidate_id}/{fold.name}: fold metrics use k={fold.k} "
                    f"but the policy selects on NDCG@{policy.k}"
                )

    ordered = sorted(candidates, key=lambda item: _ranking_key(item, policy))
    winner = ordered[0]
    runner_up = ordered[1] if len(ordered) > 1 else None

    position: int | None = None
    if runner_up is not None:
        winner_key = _ranking_key(winner, policy)
        runner_up_key = _ranking_key(runner_up, policy)
        for index, (left, right) in enumerate(zip(winner_key, runner_up_key)):
            if left != right:
                position = index
                break
        if position is None:  # pragma: no cover - distinct hashes make this impossible
            position = len(_CRITERIA) - 1

    return FrozenAlphaSpec(
        role=winner.role,
        candidate_id=winner.candidate_id,
        params={name: winner.params[name] for name in sorted(winner.params)},
        seeds=tuple(winner.seeds),
        feature_names=tuple(winner.feature_names),
        folds=winner.folds,
        pooled_ndcg=winner.pooled_ndcg,
        pooled_rank_ic=winner.pooled_rank_ic,
        pooled_icir=winner.pooled_icir,
        mean_ndcg=winner.mean_ndcg,
        mean_rank_ic=winner.mean_rank_ic,
        mean_icir=winner.mean_icir,
        worst_fold_ndcg=winner.worst_fold_ndcg,
        fold_ndcg_std=winner.fold_ndcg_std,
        stability_adjusted_ndcg=winner.stability_adjusted_ndcg(
            policy.stability_penalty
        ),
        turnover_proxy=winner.turnover_proxy,
        candidate_hash=winner.config_hash,
        policy_hash=policy.policy_hash,
        tie_break_decision=_decision_text(winner, runner_up, policy, position),
    )
