"""Paired stationary block bootstrap for strategy-difference uncertainty.

Design §15 asks for an interval on the *difference* between a treatment and its
control, not on either strategy alone, so the whole sample -- dates included --
is shared. One stationary-bootstrap index sequence per replicate is applied to
both return series, which is what makes the interval a statement about
``treatment - control`` rather than the difference of two separate intervals.

Algorithm (Politis & Romano, 1994)
----------------------------------
Blocks are geometric with mean ``mean_block``. Each replicate starts at a
uniformly drawn index; at every further step it continues the current block
(``index + 1``, wrapping past the end of the series, i.e. *circular*) with
probability ``1 - 1 / mean_block`` and otherwise jumps to a fresh uniform
index. ``mean_block = 1`` therefore produces independent draws and
``mean_block = n`` near-rotations of the whole sample. A single
:class:`numpy.random.Generator` seeded with ``seed`` draws every index, so the
same seed reproduces the replicates bit for bit.

Metrics are recomputed, never bootstrapped
------------------------------------------
Bootstrapping precomputed scalars (the full-sample Sharpe repeated 1,000 times)
has no spread and would report a zero-width interval. Each replicate therefore
rebuilds the resampled return path of both strategies and recomputes it with the
*same functions of a path* that :mod:`cvar_portfolio.evaluation.metrics` applies
to the realised path, so a bootstrap table and the metric table of the same
window can be printed side by side without a convention gap:

* ``cvar_95`` -- :func:`cvar_portfolio.risk.empirical_cvar` of the resampled
  daily returns, i.e. of *every* observation: the mean loss of the worst 5%
  tail, reported as a positive loss and floored at ``0.0``, the same convention
  as ``MetricSet.realized_daily_cvar_95``;
* ``annualized_return`` -- ``prod(1 + r[1:]) ** (252 / n) - 1``, mirroring
  ``MetricSet.annualized_return_net``. ``r[0]`` is the *anchor*, not a realised
  return: like ``nav[0]``, the first mark's return was earned against a mark
  before the sample, so it forms the base the later returns compound from
  instead of entering the growth factor. The growth spans the ``n - 1``
  periods after the anchor while the exponent counts all ``n`` observations --
  the one-period-long convention ``metrics.py`` documents (it annualises
  ``nav[-1] / nav[0]`` by ``252 / n_days``) and the report tables use.
  ``252 / (n - 1)`` would annualise the same path higher and no longer equal the
  reported figure;
* ``sharpe`` -- ``mean(r) / std(r, ddof=1) * sqrt(252)`` over every observation,
  the anchor included, as ``MetricSet.sharpe``; reported as ``0.0`` when the
  sample deviation is zero because the ratio is undefined;
* ``max_drawdown`` -- positive magnitude on the NAV path
  ``[1, cumprod(1 + r[1:])]``: the pre-sample anchor ``1.0`` followed by the
  marks the post-anchor observations produce, the same path
  ``metrics._daily_path`` reads. A loss in ``r[1]`` is a drawdown, the anchor
  itself never is;
* ``annualized_volatility`` -- ``std(r, ddof=1) * sqrt(252)`` over every
  observation.

``observed`` is the same recomputation on the full aligned sample, so a
replicate that draws the identity permutation reproduces it exactly, and on a
daily frame whose ``nav[0]`` is the pre-run anchor ``observed`` equals
``compute_metrics`` on that frame to the last bits.

Interval
--------
``ci_low``/``ci_high`` are the ``(1 - confidence) / 2`` and
``1 - (1 - confidence) / 2`` percentiles of the replicate differences, using
:func:`numpy.percentile`'s default linear interpolation. This is a plain
percentile interval: it is neither bias-corrected (no BCa) nor studentised, so
a metric with a skewed bootstrap distribution -- maximum drawdown, above all,
which only ever moves away from zero -- can have an interval that does not
straddle its observed value. Read it as an uncertainty band, not as a test.

Reproducibility
---------------
``result_hash`` is a sha256 over the paired dates, the seed, the block length,
the repetition count, the confidence, the metric names and the raw float64
bytes of ``replicates``. The same seed and inputs give the same replicates and
the same hash, but the bytes are platform-native, so the hash and the last
bits of a percentile are reproducible only on the same numpy version and byte
order.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from dataclasses import dataclass
from typing import Final, Sequence

import numpy as np

from ..risk import empirical_cvar
from .metrics import ANNUALIZATION_DAYS

__all__ = [
    "BOOTSTRAP_METRICS",
    "BootstrapResult",
    "block_length_sensitivity",
    "paired_stationary_bootstrap",
]

#: Every metric a replicate recomputes, in canonical column order.
BOOTSTRAP_METRICS: Final[tuple[str, ...]] = (
    "cvar_95",
    "annualized_return",
    "sharpe",
    "max_drawdown",
    "annualized_volatility",
)

#: Domain separator of :attr:`BootstrapResult.result_hash`.
_HASH_TAG: Final = "paired-stationary-bootstrap-v1"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Percentile interval on ``treatment - control`` of one metric block.

    ``observed`` holds the difference on the full aligned sample and
    ``replicates[i, j]`` the difference of ``metrics[j]`` on replicate ``i``,
    recomputed from that replicate's resampled paths. ``ci_low``/``ci_high``
    are the plain percentile bounds (no bias correction).

    ``dates`` is the paired date index the caller supplied; it is empty when
    the bootstrap was run on bare arrays, in which case ``n_dates`` alone keeps
    the sample size. ``realized_mean_block`` is the block length the drawn
    indices actually averaged, which shows the effect of a short sample on the
    geometric blocks: it drifts away from ``mean_block`` as ``n`` approaches it.

    ``replicates`` is handed out as a read-only view over a buffer that is
    itself read-only, so a report cannot rewrite a validated result behind its
    own ``result_hash``: writing fails and even ``setflags(write=True)`` fails,
    because numpy refuses to make a view of a read-only base writable.
    """

    metrics: tuple[str, ...]
    observed: dict[str, float]
    ci_low: dict[str, float]
    ci_high: dict[str, float]
    replicates: np.ndarray
    mean_block: int
    repetitions: int
    seed: int
    confidence: float
    n_dates: int
    dates: tuple[dt.date, ...]
    result_hash: str
    realized_mean_block: float


# --------------------------------------------------------------------------- #
# Input checking
# --------------------------------------------------------------------------- #
def _validated_series(values: Sequence[float] | np.ndarray, label: str) -> np.ndarray:
    """Finite 1-D return series whose NAV path stays positive."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{label} must be 1-D, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(
            f"{label} holds a non-finite (NaN or infinite) value: align and "
            "impute both series before bootstrapping"
        )
    if array.size and (array <= -1.0).any():
        raise ValueError(
            f"{label} holds a return at or below -100%: the NAV path of a "
            "resampled block would be non-positive"
        )
    return array


def _validated_dates(
    dates: Sequence[dt.date] | None, n: int
) -> tuple[dt.date, ...]:
    """The paired date index, or ``()`` when the caller gave none."""
    if dates is None:
        return ()
    values = tuple(dates)
    if len(values) != n:
        raise ValueError(
            f"dates holds {len(values)} date(s) but the aligned series hold "
            f"{n}: pairing needs exactly one date per observation"
        )
    for value in values:
        if isinstance(value, dt.datetime) or not isinstance(value, dt.date):
            raise ValueError(
                f"dates must hold dates, got {type(value).__name__}"
            )
    if any(later <= earlier for earlier, later in zip(values, values[1:])):
        raise ValueError(
            "dates must be strictly increasing: the paired index is a "
            "single dated series, not a bag of days"
        )
    return values


def _validated_metrics(metrics: Sequence[str]) -> tuple[str, ...]:
    """Requested metric names, unique and known."""
    if isinstance(metrics, str):
        raise ValueError(
            f"metrics must be a sequence of names, not the single string "
            f"{metrics!r}"
        )
    names = tuple(metrics)
    if not names:
        raise ValueError("metrics must name at least one metric")
    unknown = [name for name in names if name not in BOOTSTRAP_METRICS]
    if unknown:
        raise ValueError(
            f"unknown bootstrap metric(s) {unknown}; known metrics are "
            f"{list(BOOTSTRAP_METRICS)}"
        )
    if len(set(names)) != len(names):
        raise ValueError("metrics repeats a name: each metric needs one column")
    return names


def _require_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    return value


# --------------------------------------------------------------------------- #
# Stationary bootstrap indices
# --------------------------------------------------------------------------- #
def _stationary_index_matrix(
    rng: np.random.Generator, n: int, mean_block: int, repetitions: int
) -> np.ndarray:
    """Circular stationary-bootstrap indices, shape ``(repetitions, n)``.

    Column ``0`` is the block start; every later column continues the current
    block with probability ``1 - 1 / mean_block`` (``index + 1``, wrapped) and
    otherwise jumps to a fresh uniform index. Repetitions are drawn together so
    a 1,000-replicate run costs ``n`` vectorised steps instead of ``n * 1,000``
    Python steps; every draw comes from ``rng`` in a fixed order.
    """
    jump_probability = 1.0 / float(mean_block)
    indices = np.empty((repetitions, n), dtype=np.intp)
    current = rng.integers(0, n, size=repetitions).astype(np.intp)
    indices[:, 0] = current
    for position in range(1, n):
        jump = rng.random(repetitions) < jump_probability
        fresh = rng.integers(0, n, size=repetitions).astype(np.intp)
        current = np.where(jump, fresh, (current + 1) % n)
        indices[:, position] = current
    return indices


def _realized_mean_block(indices: np.ndarray, n: int) -> float:
    """Block length the drawn indices actually averaged.

    A step continues with probability ``1 - p + p / n``: ``1 - p`` keeps the
    block going and the ``p / n`` jump that lands on ``index + 1`` looks like a
    continuation. Inverting that relation removes the bias, so
    ``mean_block = 1`` reports ``1.0`` and a full-length block reports ``n``.
    """
    if n < 2 or indices.size == 0:
        return float(n)
    continuation = float(((np.diff(indices, axis=1) % n) == 1).mean())
    if continuation >= 1.0:
        return float(n)
    jump_probability = (1.0 - continuation) / (1.0 - 1.0 / n)
    return float(max(1.0, min(1.0 / jump_probability, float(n))))


# --------------------------------------------------------------------------- #
# Metrics of a resampled path
# --------------------------------------------------------------------------- #
def _path_metrics(returns: np.ndarray, metrics: tuple[str, ...]) -> np.ndarray:
    """Recompute every requested metric on each row of a path matrix.

    ``returns`` is ``(paths, n)``; the result is ``(paths, len(metrics))`` in
    ``metrics`` order. A single row is the full sample, so ``observed`` and the
    replicates share one definition, and each metric mirrors what
    :func:`cvar_portfolio.evaluation.metrics.compute_metrics` does with a
    realised path: the first observation is the anchor against a pre-sample
    mark, so it is left out of the growth factor and of the NAV path while it
    still counts in the volatility, Sharpe and CVaR samples.

    Raises:
        ValueError: If ``metrics`` names a metric this function cannot compute.
    """
    n = returns.shape[1]
    compounded = 1.0 + returns
    # Column 0 is the anchor, not a realised period, so the growth factor starts
    # at column 1 while the exponent counts the n observations -- the same
    # one-period-long convention as ``MetricSet.annualized_return_net``.
    post_anchor = compounded[:, 1:]
    growth = post_anchor.prod(axis=1)
    annualized = growth ** (ANNUALIZATION_DAYS / n) - 1.0

    mean = returns.mean(axis=1)
    deviation = returns.std(axis=1, ddof=1)
    sharpe = np.zeros_like(mean)
    np.divide(mean, deviation, out=sharpe, where=deviation > 0.0)
    sharpe *= np.sqrt(ANNUALIZATION_DAYS)
    volatility = deviation * np.sqrt(ANNUALIZATION_DAYS)

    # The anchor 1.0 plus the post-anchor marks: the frame's ``nav`` column.
    nav = np.concatenate(
        (np.ones((returns.shape[0], 1)), np.cumprod(post_anchor, axis=1)),
        axis=1,
    )
    peak = np.maximum.accumulate(nav, axis=1)
    drawdown = ((peak - nav) / peak).max(axis=1)

    values = np.empty((returns.shape[0], len(metrics)), dtype=float)
    for column, name in enumerate(metrics):
        if name == "cvar_95":
            values[:, column] = [empirical_cvar(row, 0.95) for row in returns]
        elif name == "annualized_return":
            values[:, column] = annualized
        elif name == "sharpe":
            values[:, column] = sharpe
        elif name == "max_drawdown":
            values[:, column] = drawdown
        elif name == "annualized_volatility":
            values[:, column] = volatility
        else:
            raise ValueError(
                f"cannot recompute the metric {name!r}; supported metric names "
                f"are {list(BOOTSTRAP_METRICS)}"
            )
    return values


# --------------------------------------------------------------------------- #
# Content hash
# --------------------------------------------------------------------------- #
def _content_hash(
    dates: tuple[dt.date, ...],
    seed: int,
    mean_block: int,
    repetitions: int,
    confidence: float,
    metrics: tuple[str, ...],
    replicates: np.ndarray,
) -> str:
    """sha256 over the canonical content of one bootstrap result."""
    digest = hashlib.sha256()
    digest.update(_HASH_TAG.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(",".join(day.isoformat() for day in dates).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(
        f"{seed}|{mean_block}|{repetitions}|{confidence!r}".encode("utf-8")
    )
    digest.update(b"\x00")
    digest.update(",".join(metrics).encode("utf-8"))
    digest.update(b"\x00")
    digest.update(np.ascontiguousarray(replicates, dtype=np.float64).tobytes())
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def paired_stationary_bootstrap(
    treatment: np.ndarray,
    control: np.ndarray,
    *,
    mean_block: int,
    repetitions: int,
    seed: int,
    metrics: Sequence[str],
    dates: Sequence[dt.date] | None = None,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Percentile interval on ``treatment - control`` under one index draw.

    One stationary-bootstrap index sequence per replicate is applied to both
    return series, then every metric of :data:`BOOTSTRAP_METRICS` is recomputed
    on the two resampled paths and differenced. Nothing precomputed is
    bootstrapped.

    Args:
        treatment: 1-D per-date returns of the strategy under test.
        control: 1-D per-date returns of the baseline on the *same* dates.
        mean_block: Expected stationary-block length; ``1`` draws independent
            observations, ``n`` almost rotates the whole sample.
        repetitions: Number of bootstrap replications.
        seed: Seed of the single :class:`numpy.random.Generator`.
        metrics: Subset of :data:`BOOTSTRAP_METRICS` to recompute.
        dates: Paired date index, one strictly increasing date per return.
            Optional, but a result without it cannot say which days it covers.
        confidence: Interval level in ``(0, 1)``; two-sided.

    Returns:
        A :class:`BootstrapResult` with the observed differences, the replicate
        matrix ``(repetitions, len(metrics))``, the percentile bounds and a
        content hash.

    Raises:
        ValueError: If the series differ in length, hold a non-finite value or
            a return at or below ``-100%``, if the sample has fewer than two
            observations, if ``mean_block`` is non-positive or longer than the
            sample, if ``repetitions`` is non-positive, if ``dates`` is
            misplaced or not strictly increasing, if a metric name is unknown
            or repeated, or if ``confidence`` is outside ``(0, 1)``.
        TypeError: If ``mean_block``, ``repetitions`` or ``seed`` is not an
            ``int``.

    Notes:
        **The block-length guard.** ``mean_block > n`` is rejected outright:
        with an expected block longer than the whole sample nearly every
        replicate is a circular rotation of the original series, so the
        bootstrap loses its sampling variability and reports an interval it
        cannot justify. ``mean_block == n`` stays legal -- one block per
        replicate -- because it is the documented boundary case.

        The interval is a plain percentile band, not a bias-corrected one; see
        the module docstring.
    """
    treatment_values = _validated_series(treatment, "treatment")
    control_values = _validated_series(control, "control")
    if treatment_values.size != control_values.size:
        raise ValueError(
            "treatment and control must have the same length to be paired: "
            f"got {treatment_values.size} and {control_values.size}"
        )
    n = int(treatment_values.size)
    if n < 2:
        raise ValueError(
            f"a paired bootstrap needs at least two observations, got {n}"
        )

    block = _require_int(mean_block, "mean_block")
    if block <= 0:
        raise ValueError(f"mean_block must be positive, got {block}")
    if block > n:
        raise ValueError(
            f"mean_block {block} is longer than the {n}-observation sample: "
            "every replicate would be a rotation of the whole series"
        )
    draws = _require_int(repetitions, "repetitions")
    if draws <= 0:
        raise ValueError(f"repetitions must be positive, got {draws}")
    random_seed = _require_int(seed, "seed")
    if random_seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {random_seed}")
    level = float(confidence)
    if not 0.0 < level < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {level}")
    names = _validated_metrics(metrics)
    paired_dates = _validated_dates(dates, n)

    rng = np.random.default_rng(random_seed)
    indices = _stationary_index_matrix(rng, n, block, draws)
    difference = _path_metrics(
        treatment_values[indices], names
    ) - _path_metrics(control_values[indices], names)
    observed = (
        _path_metrics(treatment_values[None, :], names)
        - _path_metrics(control_values[None, :], names)
    )[0]

    tail = (1.0 - level) / 2.0
    lower = np.percentile(difference, 100.0 * tail, axis=0)
    upper = np.percentile(difference, 100.0 * (1.0 - tail), axis=0)

    # Freeze the buffer first, then hand out a view of it: a view of a read-only
    # base stays read-only, so ``setflags(write=True)`` cannot undo the freeze.
    difference.setflags(write=False)
    replicates = difference.view()
    return BootstrapResult(
        metrics=names,
        observed={name: float(observed[i]) for i, name in enumerate(names)},
        ci_low={name: float(lower[i]) for i, name in enumerate(names)},
        ci_high={name: float(upper[i]) for i, name in enumerate(names)},
        replicates=replicates,
        mean_block=block,
        repetitions=draws,
        seed=random_seed,
        confidence=level,
        n_dates=n,
        dates=paired_dates,
        result_hash=_content_hash(
            paired_dates, random_seed, block, draws, level, names, replicates
        ),
        realized_mean_block=_realized_mean_block(indices, n),
    )


def block_length_sensitivity(
    treatment: np.ndarray,
    control: np.ndarray,
    *,
    mean_blocks: Sequence[int],
    repetitions: int,
    seed: int,
    metrics: Sequence[str],
    dates: Sequence[dt.date] | None = None,
    confidence: float = 0.95,
) -> dict[int, BootstrapResult]:
    """Run the paired bootstrap once per block length in ``mean_blocks``.

    ``configs/main.yaml`` pre-registers ``block_length_sensitivity: [10, 40]``
    around ``mean_block_length: 20``. Every block length reuses the same seed,
    so the interval widths are compared on identical index draws rather than on
    fresh randomness; the observed difference is a full-sample figure and is
    identical in every entry.

    Returns:
        One :class:`BootstrapResult` per block length, keyed by that length.

    Raises:
        ValueError: If ``mean_blocks`` is empty or repeats a length, or for any
            guard of :func:`paired_stationary_bootstrap`.
    """
    blocks = tuple(mean_blocks)
    if not blocks:
        raise ValueError("mean_blocks must name at least one block length")
    if len(set(blocks)) != len(blocks):
        raise ValueError(
            "mean_blocks repeats a block length: a sensitivity table needs "
            "one entry per length"
        )
    return {
        block: paired_stationary_bootstrap(
            treatment,
            control,
            mean_block=block,
            repetitions=repetitions,
            seed=seed,
            metrics=metrics,
            dates=dates,
            confidence=confidence,
        )
        for block in blocks
    }
