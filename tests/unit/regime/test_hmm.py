"""Diagonal-Gaussian three-state HMM (design §8.1/§8.3; plan Stage 2 Task 3).

``hmmlearn`` is unavailable in this environment, so
:mod:`cvar_portfolio.regime.hmm` implements the same mathematical object
(full transition matrix, diagonal Gaussian emissions, Baum-Welch EM,
forward-only filtering) in NumPy. These tests pin the properties the design
depends on:

* EM recovers a well-separated three-state structure (>= 90% agreement with the
  generating labels);
* the training log-likelihood never decreases across EM iterations;
* filtered probabilities form a proper distribution on every row;
* forward filtering is causal -- withholding future observations leaves the
  last filtered probability unchanged -- and a frozen model can continue from a
  stored state;
* a rejected fit (too little state occupancy, or non-convergence) is flagged
  with a reason and the documented fallback chain is reported;
* the same fixed seed reproduces bit-identical parameters and probabilities.

The synthetic fixture is three Gaussian clusters with known means, so the
expected decoding is known by construction rather than by running the
estimator. Config values (states, seeds) come from ``configs/main.yaml``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cvar_portfolio.config import ExperimentConfig, load_config
from cvar_portfolio.regime.hmm import (
    FittedRegimeModel,
    filter_probabilities,
    fit_hmm,
    select_regime_model,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MAIN_CONFIG = REPO_ROOT / "configs" / "main.yaml"

FEATURE_COLUMNS = ("x0", "x1", "x2")
TRUE_MEANS = np.array([[0.0, 0.0, 0.0], [4.0, -3.0, 2.0], [8.0, 6.0, -5.0]])
TRUE_SCALES = np.array([0.7, 1.0, 0.6])
BLOCK = 60
DATA_SEED = 20260101


@pytest.fixture(scope="module")
def config() -> ExperimentConfig:
    return load_config(MAIN_CONFIG)


def _three_state_frame() -> tuple[pd.DataFrame, np.ndarray]:
    """180 rows: 60 from each of three well-separated Gaussian clusters."""
    rng = np.random.default_rng(DATA_SEED)
    labels = np.repeat(np.arange(3), BLOCK)
    values = TRUE_MEANS[labels] + rng.normal(scale=TRUE_SCALES, size=(labels.size, 3))
    return pd.DataFrame(values, columns=list(FEATURE_COLUMNS)), labels


def _majority_mapping(decoded: np.ndarray, labels: np.ndarray) -> dict[int, int]:
    """Map each true label to the decoded state that owns most of its rows."""
    mapping: dict[int, int] = {}
    for label in range(3):
        counts = np.bincount(decoded[labels == label], minlength=3)
        mapping[int(label)] = int(counts.argmax())
    return mapping


def test_em_recovers_the_three_state_structure(config: ExperimentConfig) -> None:
    frame, labels = _three_state_frame()
    model = fit_hmm(frame, config.hmm)

    assert model.accepted
    probabilities = filter_probabilities(model, frame.to_numpy())
    decoded = probabilities.argmax(axis=1)
    mapping = _majority_mapping(decoded, labels)

    assert sorted(mapping.values()) == [0, 1, 2], "decoded states must be distinct"
    accuracy = float(np.mean([mapping[int(label)] == int(state) for label, state in zip(labels, decoded)]))
    assert accuracy >= 0.90


def test_log_likelihood_never_decreases(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)

    history = np.asarray(model.audit.log_likelihood_history, dtype=float)
    assert history.size >= 2
    assert np.all(np.isfinite(history))
    assert np.all(np.diff(history) >= -1e-8), "EM log-likelihood must be non-decreasing"
    assert model.audit.log_likelihood == pytest.approx(history[-1])


def test_filtered_probabilities_are_a_distribution(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)

    probabilities = filter_probabilities(model, frame.to_numpy())

    assert probabilities.shape == (frame.shape[0], 3)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0.0)
    assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)


def test_withheld_future_observations_do_not_change_the_past(
    config: ExperimentConfig,
) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)
    observations = frame.to_numpy()

    full = filter_probabilities(model, observations)
    prefix = filter_probabilities(model, observations[:100])

    # Forward filtering only: the last row of the prefix is bit-for-bit the
    # same computation as the corresponding row of the full sequence.
    assert np.allclose(prefix[-1], full[99], rtol=0.0, atol=1e-12)
    assert np.allclose(prefix, full[:100], rtol=0.0, atol=1e-12)


def test_a_frozen_model_continues_from_a_stored_state(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)
    observations = frame.to_numpy()
    full = filter_probabilities(model, observations)

    continued = filter_probabilities(model, observations[100:], initial_state=full[99])

    assert np.allclose(continued, full[100:], rtol=0.0, atol=1e-12)


def test_non_finite_observations_are_rejected(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)

    broken = frame.to_numpy()
    broken[5, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        filter_probabilities(model, broken)

    frame.loc[frame.index[5], "x1"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_hmm(frame, config.hmm)


def test_low_occupancy_fit_is_rejected_with_a_reason(config: ExperimentConfig) -> None:
    """With a 50% occupancy floor even a clean three-state fit is 'degenerate'."""
    frame, _ = _three_state_frame()
    rejected = fit_hmm(frame, config.hmm, min_state_occupancy=0.50)

    assert not rejected.accepted
    assert isinstance(rejected, FittedRegimeModel)
    reason = rejected.audit.rejection_reason
    assert reason is not None and reason.startswith("state_occupancy_below_min")
    assert max(rejected.audit.occupancy) < 0.50


def test_non_converged_fit_is_rejected_with_a_reason(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    rejected = fit_hmm(frame, config.hmm, max_iterations=1)

    assert not rejected.accepted
    assert rejected.audit.rejection_reason == "not_converged"


def test_fallback_chain_uses_previous_model_then_rule_baseline(
    config: ExperimentConfig,
) -> None:
    frame, _ = _three_state_frame()
    valid = fit_hmm(frame, config.hmm)
    rejected = fit_hmm(frame, config.hmm, min_state_occupancy=0.50)

    without_history = select_regime_model(rejected, None)
    assert without_history.source == "rule_baseline"
    assert without_history.model is None
    assert without_history.reason == rejected.audit.rejection_reason

    with_history = select_regime_model(rejected, valid)
    assert with_history.source == "previous_model"
    assert with_history.model is valid
    assert with_history.reason == rejected.audit.rejection_reason

    accepted = select_regime_model(valid, None)
    assert accepted.source == "hmm"
    assert accepted.model is valid
    assert accepted.reason is None


def test_same_seed_is_bit_identical(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    first = fit_hmm(frame, config.hmm)
    second = fit_hmm(frame, config.hmm)

    assert np.array_equal(first.transition, second.transition)
    assert np.array_equal(first.means, second.means)
    assert np.array_equal(first.variances, second.variances)
    assert np.array_equal(first.start_probabilities, second.start_probabilities)
    assert np.array_equal(
        filter_probabilities(first, frame.to_numpy()),
        filter_probabilities(second, frame.to_numpy()),
    )


def test_audit_records_seeds_iterations_and_occupancy(config: ExperimentConfig) -> None:
    frame, _ = _three_state_frame()
    model = fit_hmm(frame, config.hmm)
    audit = model.audit

    assert audit.seeds == config.hmm.seeds
    assert audit.chosen_seed in config.hmm.seeds
    assert len(audit.seed_log_likelihoods) == len(config.hmm.seeds)
    assert len(audit.seed_iterations) == len(config.hmm.seeds)
    assert len(audit.seed_converged) == len(config.hmm.seeds)
    assert audit.n_observations == frame.shape[0]
    assert audit.iterations >= 1
    assert audit.converged
    assert audit.rejection_reason is None
    assert sum(audit.occupancy) == pytest.approx(1.0)
    assert model.n_states == config.hmm.n_states
    assert model.n_features == len(FEATURE_COLUMNS)
    assert model.feature_names == FEATURE_COLUMNS

    # Rows of the transition matrix are probabilities; the diagonal dominates
    # for block-structured data.
    assert np.allclose(model.transition.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(model.transition >= 0.0)
    assert np.all(np.diag(model.transition) == model.transition.max(axis=1))
    assert np.all(model.variances > 0.0)
