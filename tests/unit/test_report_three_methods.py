import numpy as np
import pytest

from cvar_portfolio.multiasset_ppo.report_baselines import (
    HMMJointEnvironment, full_q5_target, hmm_preference,
)
from cvar_portfolio.multiasset_ppo.joint_environment import JointEnvironment
from cvar_portfolio.multiasset_ppo.environment import proposal_from_latent


def test_hmm_preference_uses_last_60_rows_and_inverse_volatility():
    series = np.arange(60)*.001
    recent = np.column_stack((series*3, series, series*2))
    history = np.vstack((np.full((192, 3), 9999.), recent))
    np.testing.assert_allclose(hmm_preference(.7, history), [.7, .2, .1, 0.])
    # Earlier observations cannot change a 60-session defensive preference.
    history[:-60] = -1000.
    np.testing.assert_allclose(hmm_preference(.7, history), [.7, .2, .1, 0.])


def test_hmm_preference_does_not_silently_fill_invalid_defensive_risk():
    with pytest.raises(ValueError):
        hmm_preference(.7, np.zeros((252, 3)))
    with pytest.raises(ValueError):
        hmm_preference(1.1, np.ones((252, 3)))


def test_hmm_overrides_only_preference_and_ppo_action_mapping_is_unchanged():
    class Market:
        def context(self, day):
            assert day == 300
            t = np.arange(252)*.001
            return np.column_stack((t, t, 2*t)), None, .7, .05, .01
    env = object.__new__(HMMJointEnvironment)
    env.market, env.day = Market(), 300
    np.testing.assert_allclose(env.allocation_preference(None), [.7, .2, .1, 0.])
    original = object.__new__(JointEnvironment)
    z = np.array([.4, -.2, .1])
    np.testing.assert_array_equal(original.allocation_preference(z), proposal_from_latent(z))
    assert HMMJointEnvironment._target is JointEnvironment._target
    assert HMMJointEnvironment.step is JointEnvironment.step


def test_full_q5_first_deployment_and_second_deployment_share_cap():
    q = np.full(20, .05)
    first, fraction, requested = full_q5_target(q, np.r_[np.zeros(20), 1.], .1)
    np.testing.assert_allclose(first, np.r_[q*.5, .5])
    assert fraction == .5 and requested == 1.
    second, fraction, requested = full_q5_target(q, first, .1)
    np.testing.assert_allclose(second, np.r_[q, 0.])
    assert fraction == 1. and requested == pytest.approx(.5)


def test_full_q5_turnover_counts_sales_and_preserves_nonincrease_of_excluded():
    prior = np.r_[np.full(20, .05), np.zeros(20), 0.]
    q = np.r_[np.zeros(20), np.full(20, .05)]
    target, fraction, requested = full_q5_target(q, prior, .1)
    assert requested == pytest.approx(1.) and fraction == pytest.approx(.5)
    assert np.abs(target-prior).sum()/2 == pytest.approx(.5)
    np.testing.assert_allclose(target[:-1], .025)
    assert target[-1] == 0.


def test_full_q5_does_not_introduce_concentration_cap_exception():
    with pytest.raises(ValueError, match="single-stock cap"):
        full_q5_target([.6, .4], [0., 0., 1.], .1)
