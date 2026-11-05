"""Paired stationary block bootstrap pinned on hand-computable paths.

The block structure is observed through the module-private
``_stationary_index_matrix``: continuation probabilities and the rotation
fraction only exist at the index level, and the pairing tests rebuild that same
matrix to prove one index sequence serves both strategies.

The reference metrics below are written out independently of the module, so a
replicate is checked against an explicit definition rather than against the
implementation it is meant to pin. They follow the conventions of
:mod:`cvar_portfolio.evaluation.metrics` -- the first observation is the anchor
against a pre-sample mark, so it is dropped from the growth factor and from the
NAV path but kept in the volatility, Sharpe and CVaR samples -- because the
bootstrap block is printed next to the reported metric table.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from cvar_portfolio.evaluation.bootstrap import (
    BOOTSTRAP_METRICS,
    BootstrapResult,
    _path_metrics,
    _stationary_index_matrix,
    block_length_sensitivity,
    paired_stationary_bootstrap,
)
from cvar_portfolio.evaluation.metrics import compute_metrics
from cvar_portfolio.risk import empirical_cvar

DAY = dt.timedelta(days=1)
ALL = BOOTSTRAP_METRICS

#: ``MetricSet`` field each bootstrap metric must coincide with.
_METRICS_FIELD = {
    "cvar_95": "realized_daily_cvar_95",
    "annualized_return": "annualized_return_net",
    "sharpe": "sharpe",
    "max_drawdown": "max_drawdown",
    "annualized_volatility": "annualized_volatility",
}


def _dates(n: int) -> tuple[dt.date, ...]:
    return tuple(dt.date(2024, 1, 1) + index * DAY for index in range(n))


def _reference(returns: np.ndarray, name: str) -> float:
    """Independent definition of every bootstrap metric on one return path."""
    n = returns.size
    if name == "cvar_95":
        return empirical_cvar(returns, 0.95)
    if name == "annualized_return":
        # nav[0] is the anchor, so the growth factor starts at the second mark
        # while the exponent counts every observation, as metrics.py does.
        return float(np.prod(1.0 + returns[1:]) ** (252.0 / n) - 1.0)
    if name == "annualized_volatility":
        return float(np.std(returns, ddof=1) * np.sqrt(252.0))
    if name == "sharpe":
        deviation = float(np.std(returns, ddof=1))
        if deviation == 0.0:
            return 0.0
        return float(np.mean(returns) / deviation * np.sqrt(252.0))
    if name == "max_drawdown":
        nav = np.concatenate(([1.0], np.cumprod(1.0 + returns[1:])))
        peak = np.maximum.accumulate(nav)
        return float(((peak - nav) / peak).max())
    raise AssertionError(f"no reference for {name}")


def _reported_frames(returns: np.ndarray) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The frames ``compute_metrics`` reads for the path ``returns``.

    ``nav[0]`` is the pre-run anchor -- day one's return was earned against a
    mark before the sample -- and ``nav[k] = nav[k-1] * (1 + returns[k])`` for
    ``k >= 1``, exactly the path ``metrics.py`` documents. The weekly frame is
    one week spanning the whole slice, which is all the comparison needs.
    """
    days = list(_dates(returns.size))
    nav = np.concatenate(([1.0], np.cumprod(1.0 + returns[1:])))
    daily = pl.DataFrame(
        {"trade_date": days, "nav": nav, "daily_return": returns},
        schema_overrides={"trade_date": pl.Date},
    )
    weekly = pl.DataFrame(
        {
            "week_start": [days[0]],
            "week_end": [days[-1]],
            "week_return": [float(np.prod(1.0 + returns) - 1.0)],
        },
        schema_overrides={"week_start": pl.Date, "week_end": pl.Date},
    )
    return daily, weekly


def _noisy_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20240101)
    control = rng.normal(0.0, 0.010, n)
    treatment = control + 0.0015 + rng.normal(0.0, 0.004, n)
    return treatment, control


def _front_loaded_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    """A pair whose first observation is the worst return of the sample.

    The anchor convention is only observable when day one is an outlier: a
    large loss sits in the CVaR tail (so dropping column 0 changes CVaR) and
    is a candidate maximum drawdown once an anchor is prepended to the path
    (so folding it into the NAV path changes drawdown).
    """
    treatment, control = _noisy_pair(n)
    treatment[0] = -0.20
    control[0] = -0.15
    return treatment, control


# --------------------------------------------------------------------------- #
# Pairing
# --------------------------------------------------------------------------- #
def test_swapping_the_two_series_flips_every_difference_exactly() -> None:
    treatment, control = _noisy_pair(64)
    forward = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=6,
        repetitions=80,
        seed=17,
        metrics=ALL,
        dates=_dates(64),
    )
    reverse = paired_stationary_bootstrap(
        control,
        treatment,
        mean_block=6,
        repetitions=80,
        seed=17,
        metrics=ALL,
        dates=_dates(64),
    )

    assert np.array_equal(forward.replicates, -reverse.replicates)
    for name in ALL:
        assert forward.observed[name] == -reverse.observed[name]
        assert forward.ci_low[name] == pytest.approx(
            -reverse.ci_high[name], abs=1e-12
        )
        assert forward.ci_high[name] == pytest.approx(
            -reverse.ci_low[name], abs=1e-12
        )


def test_a_flat_pair_compounds_exactly_in_every_replicate() -> None:
    n = 252
    daily = 0.001
    result = paired_stationary_bootstrap(
        np.full(n, daily),
        np.zeros(n),
        mean_block=20,
        repetitions=64,
        seed=5,
        metrics=("annualized_return", "annualized_volatility", "max_drawdown"),
        dates=_dates(n),
    )

    expected = (1.0 + daily) ** (n - 1) - 1.0
    assert result.observed["annualized_return"] == pytest.approx(
        expected, rel=1e-12
    )
    assert np.allclose(result.replicates[:, 0], expected, rtol=1e-12, atol=0.0)
    assert np.allclose(result.replicates[:, 0], result.replicates[0, 0])
    assert result.observed["annualized_volatility"] == pytest.approx(
        0.0, abs=1e-15
    )
    assert np.allclose(result.replicates[:, 1], 0.0, atol=1e-15)
    assert result.observed["max_drawdown"] == 0.0
    assert np.array_equal(result.replicates[:, 2], np.zeros(64))


def test_the_observed_block_is_the_reported_metric_of_the_same_path() -> None:
    """The identity resample must reproduce ``compute_metrics`` exactly.

    ``_path_metrics`` on the unshuffled arrays *is* the replicate that happens
    to reproduce the original order, so this pins the bootstrap conventions to
    the reported ones instead of to a second set of formulas.
    """
    treatment, control = _front_loaded_pair(60)
    days = _dates(60)
    resampled = _path_metrics(treatment[None, :], ALL)[0]
    resampled_control = _path_metrics(control[None, :], ALL)[0]
    treatment_metrics = compute_metrics(*_reported_frames(treatment))
    control_metrics = compute_metrics(*_reported_frames(control))

    for column, name in enumerate(ALL):
        field = _METRICS_FIELD[name]
        assert resampled[column] == pytest.approx(
            getattr(treatment_metrics, field), abs=1e-12
        )
        assert resampled_control[column] == pytest.approx(
            getattr(control_metrics, field), abs=1e-12
        )

    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=5,
        repetitions=20,
        seed=3,
        metrics=ALL,
        dates=days,
    )
    for name in ALL:
        field = _METRICS_FIELD[name]
        expected = getattr(treatment_metrics, field) - getattr(
            control_metrics, field
        )
        assert result.observed[name] == pytest.approx(expected, abs=1e-12)


# --------------------------------------------------------------------------- #
# Block behaviour
# --------------------------------------------------------------------------- #
def _increment_is_one(indices: np.ndarray, n: int) -> np.ndarray:
    return (np.diff(indices, axis=1) % n) == 1


def test_mean_block_one_draws_iid_indices() -> None:
    n, repetitions = 40, 400
    indices = _stationary_index_matrix(np.random.default_rng(5), n, 1, repetitions)
    increments = _increment_is_one(indices, n)

    # mean_block = 1 jumps every step, so a successor equals its predecessor
    # plus one only by coincidence: probability 1 / n.
    assert increments.mean() == pytest.approx(1.0 / n, abs=0.006)
    assert indices.shape == (repetitions, n)
    assert indices.min() >= 0 and indices.max() < n


def test_mean_block_n_keeps_the_sample_almost_whole() -> None:
    n, repetitions = 60, 200
    indices = _stationary_index_matrix(
        np.random.default_rng(5), n, n, repetitions
    )
    increments = _increment_is_one(indices, n)

    assert increments.mean() == pytest.approx(1.0 - 1.0 / n, abs=0.01)
    rotations = increments.all(axis=1)
    # P(no jump over n - 1 steps) = (1 - 1/n) ** (n - 1), about exp(-1).
    assert rotations.mean() == pytest.approx(np.exp(-1.0), abs=0.08)

    values = np.arange(n, dtype=float)
    for row in indices[rotations]:
        assert np.array_equal(np.sort(values[row]), values)
        assert np.array_equal(row, (row[0] + np.arange(n)) % n)


def test_realized_mean_block_tracks_the_configured_one() -> None:
    treatment, control = _noisy_pair(120)
    for mean_block in (1, 5, 20, 120):
        result = paired_stationary_bootstrap(
            treatment,
            control,
            mean_block=mean_block,
            repetitions=200,
            seed=9,
            metrics=("sharpe",),
            dates=_dates(120),
        )
        assert result.realized_mean_block == pytest.approx(
            mean_block, rel=0.15
        )


def test_the_jump_probability_is_one_over_the_mean_block() -> None:
    """Pin ``p = 1 / mean_block``: a 15% tolerance also admits ``1/21``."""
    n, mean_block, repetitions = 400, 20, 4000
    indices = _stationary_index_matrix(
        np.random.default_rng(2024), n, mean_block, repetitions
    )
    continuation = _increment_is_one(indices, n).mean()
    # A step looks continuous either because the block was not cut (1 - p) or
    # because a fresh uniform draw happens to land on the successor (p / n);
    # inverting that relation leaves the jump probability itself.
    jump = (1.0 - continuation) / (1.0 - 1.0 / n)

    assert jump == pytest.approx(1.0 / mean_block, abs=0.01)
    # 1 / (mean_block + 1) = 0.0476 sits inside that band, so pin the estimate
    # well inside the gap the off-by-one block would fall into.
    assert jump == pytest.approx(1.0 / mean_block, abs=0.002)
    # Hence an expected block of 20 draws, not 21.
    assert 1.0 / jump == pytest.approx(float(mean_block), rel=0.02)


def test_every_fresh_block_start_is_equally_likely() -> None:
    n, repetitions = 40, 6000
    indices = _stationary_index_matrix(
        np.random.default_rng(77), n, 5, repetitions
    )
    counts = np.bincount(indices[:, 0], minlength=n)
    expected = repetitions / n

    assert counts.sum() == repetitions
    assert counts.min() >= 0.6 * expected
    assert counts.max() <= 1.4 * expected


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def test_the_same_seed_reproduces_the_replicates_and_the_hash() -> None:
    treatment, control = _noisy_pair(90)
    first = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=8,
        repetitions=100,
        seed=1234,
        metrics=ALL,
        dates=_dates(90),
    )
    second = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=8,
        repetitions=100,
        seed=1234,
        metrics=ALL,
        dates=_dates(90),
    )
    other = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=8,
        repetitions=100,
        seed=1235,
        metrics=ALL,
        dates=_dates(90),
    )

    assert np.array_equal(first.replicates, second.replicates)
    assert first.result_hash == second.result_hash
    assert first.observed == second.observed
    assert not np.array_equal(first.replicates, other.replicates)
    assert first.result_hash != other.result_hash


def test_the_result_is_frozen_and_its_replicates_are_read_only() -> None:
    treatment, control = _noisy_pair(40)
    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=4,
        repetitions=20,
        seed=1,
        metrics=("sharpe",),
        dates=_dates(40),
    )

    assert isinstance(result, BootstrapResult)
    assert not result.replicates.flags.writeable
    with pytest.raises(AttributeError):
        result.seed = 2  # type: ignore[misc]


def test_the_replicate_buffer_cannot_be_made_writeable_again() -> None:
    treatment, control = _noisy_pair(40)
    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=4,
        repetitions=20,
        seed=1,
        metrics=("sharpe",),
        dates=_dates(40),
    )

    with pytest.raises(ValueError):
        result.replicates[0, 0] = 0.0
    # The buffer is handed out as a view of a read-only array, so even asking
    # for write access back fails: the matrix cannot drift from its hash.
    with pytest.raises(ValueError):
        result.replicates.setflags(write=True)


# --------------------------------------------------------------------------- #
# Path metrics are recomputed per replicate
# --------------------------------------------------------------------------- #
def test_every_metric_is_recomputed_on_the_shared_resample() -> None:
    treatment, control = _noisy_pair(80)
    mean_block, repetitions, seed = 6, 60, 99
    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=mean_block,
        repetitions=repetitions,
        seed=seed,
        metrics=ALL,
        dates=_dates(80),
    )

    indices = _stationary_index_matrix(
        np.random.default_rng(seed), 80, mean_block, repetitions
    )
    for column, name in enumerate(ALL):
        expected = np.array(
            [
                _reference(treatment[row], name)
                - _reference(control[row], name)
                for row in indices
            ]
        )
        assert np.allclose(
            result.replicates[:, column], expected, rtol=1e-12, atol=1e-15
        )
    assert np.abs(result.replicates).max() > 0.0


def test_a_precomputed_scalar_would_hide_the_interval() -> None:
    rng = np.random.default_rng(3)
    control = rng.normal(0.0, 0.010, 60)
    treatment = rng.normal(0.0004, 0.010, 60)
    treatment[20] += 0.15  # one large day makes the resampled Sharpe vary
    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=5,
        repetitions=120,
        seed=31,
        metrics=("sharpe",),
        dates=_dates(60),
    )

    sharpe = result.replicates[:, 0]
    observed = _reference(treatment, "sharpe") - _reference(control, "sharpe")
    assert result.observed["sharpe"] == pytest.approx(observed, rel=1e-12)
    # Bootstrapping the two full-sample Sharpes would give one repeated number
    # and a zero-width interval.
    assert sharpe.std() > 0.0
    assert result.ci_high["sharpe"] > result.ci_low["sharpe"]


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #
def test_unequal_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(9),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_returns_are_rejected(bad: float) -> None:
    treatment, control = _noisy_pair(20)
    control[3] = bad
    with pytest.raises(ValueError, match="non-finite"):
        paired_stationary_bootstrap(
            treatment,
            control,
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
        )


def test_a_nonpositive_block_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="mean_block must be positive"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=0,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
        )


def test_a_block_longer_than_the_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="longer than the 10-observation"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=11,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
        )


def test_too_short_a_sample_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least two observations"):
        paired_stationary_bootstrap(
            np.zeros(1),
            np.zeros(1),
            mean_block=1,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
        )


def test_a_nonpositive_repetition_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="repetitions must be positive"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=0,
            seed=1,
            metrics=("sharpe",),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mean_block", 6.0),
        ("mean_block", True),
        ("repetitions", 10.0),
        ("seed", 1.0),
        ("seed", "1"),
    ],
)
def test_non_integer_draw_parameters_are_rejected(
    field: str, value: object
) -> None:
    arguments: dict[str, object] = {
        "mean_block": 2,
        "repetitions": 10,
        "seed": 1,
        "metrics": ("sharpe",),
    }
    arguments[field] = value
    with pytest.raises(TypeError, match="must be an int"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            **arguments,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "bad",
    ["2024-01-04", 20240104, dt.datetime(2024, 1, 4, 9, 0)],
)
def test_a_non_date_entry_in_the_paired_index_is_rejected(bad: object) -> None:
    days: list[object] = list(_dates(10))
    days[3] = bad
    with pytest.raises(ValueError, match="dates must hold dates"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=5,
            seed=1,
            metrics=("sharpe",),
            dates=days,  # type: ignore[arg-type]
        )


def test_dates_must_be_strictly_increasing() -> None:
    days = list(_dates(10))
    days[4], days[5] = days[5], days[4]
    with pytest.raises(ValueError, match="strictly increasing"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
            dates=days,
        )


def test_dates_must_match_the_series_length() -> None:
    with pytest.raises(ValueError, match="but the aligned series hold"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
            dates=_dates(9),
        )


def test_an_unknown_metric_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown bootstrap metric"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("alpha",),
        )


def test_an_unsupported_metric_raises_instead_of_reporting_volatility() -> None:
    with pytest.raises(ValueError, match="supported metric") as error:
        _path_metrics(np.zeros((2, 6)), ("sortino",))

    for name in BOOTSTRAP_METRICS:
        assert name in str(error.value)


def test_a_bare_metric_string_is_rejected() -> None:
    with pytest.raises(ValueError, match="not the single string"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics="sharpe",  # type: ignore[arg-type]
        )


def test_a_confidence_outside_the_open_unit_interval_is_rejected() -> None:
    with pytest.raises(ValueError, match="confidence must lie in"):
        paired_stationary_bootstrap(
            np.zeros(10),
            np.zeros(10),
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("sharpe",),
            confidence=1.0,
        )


def test_a_return_at_or_below_minus_one_is_rejected() -> None:
    treatment, control = _noisy_pair(12)
    control[2] = -1.0
    with pytest.raises(ValueError, match=r"at or below -100%"):
        paired_stationary_bootstrap(
            treatment,
            control,
            mean_block=2,
            repetitions=10,
            seed=1,
            metrics=("max_drawdown",),
        )


# --------------------------------------------------------------------------- #
# Metadata and the convenience wrapper
# --------------------------------------------------------------------------- #
def test_the_result_records_the_interval_and_the_paired_index() -> None:
    treatment, control = _noisy_pair(50)
    dates = _dates(50)
    result = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=7,
        repetitions=50,
        seed=42,
        metrics=("sharpe", "cvar_95"),
        dates=dates,
        confidence=0.90,
    )

    assert result.metrics == ("sharpe", "cvar_95")
    assert result.replicates.shape == (50, 2)
    assert result.n_dates == 50
    assert result.dates == dates
    assert result.mean_block == 7
    assert result.repetitions == 50
    assert result.seed == 42
    assert result.confidence == 0.90
    assert len(result.result_hash) == 64
    for name in result.metrics:
        assert result.ci_low[name] <= result.ci_high[name]
        assert result.observed[name] == pytest.approx(
            _reference(treatment, name) - _reference(control, name)
        )


def test_without_dates_the_index_stays_empty_and_is_hashed_as_such() -> None:
    treatment, control = _noisy_pair(30)
    bare = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=3,
        repetitions=20,
        seed=8,
        metrics=("sharpe",),
    )
    dated = paired_stationary_bootstrap(
        treatment,
        control,
        mean_block=3,
        repetitions=20,
        seed=8,
        metrics=("sharpe",),
        dates=_dates(30),
    )

    assert bare.dates == ()
    assert bare.n_dates == 30
    assert np.array_equal(bare.replicates, dated.replicates)
    assert bare.result_hash != dated.result_hash


def test_block_length_sensitivity_returns_one_result_per_block() -> None:
    treatment, control = _noisy_pair(70)
    results = block_length_sensitivity(
        treatment,
        control,
        mean_blocks=(5, 20),
        repetitions=40,
        seed=11,
        metrics=("annualized_return",),
        dates=_dates(70),
    )

    assert sorted(results) == [5, 20]
    observed = results[5].observed
    for block, result in results.items():
        assert result.mean_block == block
        # The observed difference is a full-sample figure: it cannot move with
        # the block length, only the interval around it does.
        assert result.observed == observed
    assert results[5].result_hash != results[20].result_hash

    with pytest.raises(ValueError, match="at least one block length"):
        block_length_sensitivity(
            treatment,
            control,
            mean_blocks=(),
            repetitions=5,
            seed=1,
            metrics=("sharpe",),
        )
