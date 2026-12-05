import json

import numpy as np
import pytest
import torch

from cvar_portfolio.multiasset_ppo.policy import ActorCritic, ObservationNormalizer
from cvar_portfolio.multiasset_ppo.training import (
    PPOConfig, collect_rollout, evaluate_policy, generalized_advantage_estimate,
    load_checkpoint, seed_everything, train_ppo,
)


class ToyEnv:
    def __init__(self, offset=0.):
        self.offset = offset

    def reset(self):
        self.t = 0
        return np.array([self.offset, 0., 1., 0.])

    def step(self, z):
        assert z.shape == (3,)
        self.t += 1
        reward = .001 * (z[0] - .2 * z[1] ** 2)
        return np.array([self.offset, self.t / 8, 1., z[0]]), reward, self.t == 8, {"t": self.t}


def test_raw_logit_ratio_is_one_and_projection_not_used():
    seed_everything(42)
    policy = ActorCritic(4)
    rollout = collect_rollout(ToyEnv(), policy, ObservationNormalizer(4))
    obs = torch.as_tensor(rollout["inputs"])
    actions = torch.as_tensor(rollout["actions"])
    new_log = policy.evaluate_actions(obs, actions)[0].detach().numpy()
    np.testing.assert_allclose(np.exp(new_log-rollout["log_probs"]), 1., atol=2e-6)
    assert np.any(actions.numpy() < 0)  # stored unprojected z, not weights
    manual = torch.distributions.Normal(policy.actor(obs), policy.log_std.exp()).log_prob(actions).sum(-1)
    torch.testing.assert_close(torch.as_tensor(new_log), manual)


def test_gae_stops_at_each_terminal_and_ignores_terminal_bootstrap():
    advantages, returns = generalized_advantage_estimate(
        [1., 2., 3.], [.5, .4, .3], [False, True, True], gamma=.9, gae_lambda=.8, bootstrap=100.)
    expected = [.5 + .9*.4 + .9*.8*1.6, 1.6, 2.7]
    np.testing.assert_allclose(advantages, expected)
    np.testing.assert_allclose(returns, np.array(expected)+[.5, .4, .3])


def test_gae_nonterminal_bootstrap():
    adv, _ = generalized_advantage_estimate([1.], [.2], [False], gamma=.9, bootstrap=.5)
    np.testing.assert_allclose(adv, [1.25])


def test_normalizer_running_moments_and_rejects_missing():
    normalizer = ObservationNormalizer(2)
    x = np.array([[1., 3.], [2., 7.], [3., 11.]])
    normalizer.update(x[:1])
    normalizer.update(x[1:])
    np.testing.assert_allclose(normalizer.mean, x.mean(0))
    np.testing.assert_allclose(normalizer.m2/normalizer.count, x.var(0))
    with pytest.raises(ValueError):
        normalizer.transform([np.nan, 2.])


def test_training_finite_paired_initialization_and_frozen_validation(tmp_path):
    config = PPOConfig(episodes=2, epochs=2, batch_size=4)
    first = train_ppo(ToyEnv(), tmp_path / "a", config=config, validation_env=ToyEnv(offset=1e8))
    second = train_ppo(ToyEnv(), tmp_path / "b", config=config)
    for p, q in zip(first.policy.parameters(), second.policy.parameters()):
        assert torch.equal(p, q)
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert first.normalizer.count == 8  # first rollout incorporated before second
    assert first.normalizer.mean[0] == 0  # huge validation offset was never fitted
    assert first.validation["decisions"] == 8
    assert first.diagnostics[1]["initial_ratio_max_error"] < 2e-5
    for row in first.diagnostics:
        assert all(np.isfinite(v) for v in row.values())
        assert row["scaled_reward_sum"] == pytest.approx(100 * row["raw_reward_sum"])
    a = json.loads((tmp_path / "a" / "config.json").read_text())
    b = json.loads((tmp_path / "b" / "config.json").read_text())
    assert a["initial_parameter_sha256"] == b["initial_parameter_sha256"]
    # Exact saved inputs remain valid even when raw observations scale changes.
    with np.load(tmp_path / "a" / "rollout-02.npz") as rollout:
        np.testing.assert_array_equal(rollout["inputs"], first.normalizer.transform(rollout["observations"]))


def test_checkpoint_prediction_optimizer_and_rng_restore(tmp_path):
    result = train_ppo(ToyEnv(), tmp_path / "run", config=PPOConfig(episodes=1, epochs=1))
    checkpoint = tmp_path / "run" / "checkpoint-01.pt"
    original_prediction = evaluate_policy(ToyEnv(), result.policy, result.normalizer)
    policy, normalizer, optimizer, payload = load_checkpoint(checkpoint)
    restored_prediction = evaluate_policy(ToyEnv(), policy, normalizer)
    assert original_prediction == restored_prediction
    assert payload["completed_episodes"] == 1
    assert optimizer.state_dict()["param_groups"] == result.optimizer.state_dict()["param_groups"]
    sample1 = policy.act(torch.zeros(4))[0]
    policy2, _, _, _ = load_checkpoint(checkpoint)
    sample2 = policy2.act(torch.zeros(4))[0]
    assert torch.equal(sample1, sample2)


def test_training_refuses_existing_output_and_shared_validation(tmp_path):
    env = ToyEnv()
    with pytest.raises(ValueError, match="independent"):
        train_ppo(env, tmp_path / "new", validation_env=env)
    with pytest.raises(FileExistsError):
        train_ppo(env, tmp_path)


def test_resume_matches_uninterrupted_training(tmp_path):
    config = PPOConfig(episodes=3, epochs=2, batch_size=4)
    uninterrupted = tmp_path / "original"
    continued = tmp_path / "continued"
    expected = train_ppo(ToyEnv(), uninterrupted, config=config)
    actual = train_ppo(ToyEnv(), continued, config=config,
                       resume_checkpoint=uninterrupted / "checkpoint-01.pt")
    for lhs, rhs in zip(expected.policy.parameters(), actual.policy.parameters(), strict=True):
        assert torch.equal(lhs, rhs)
    assert actual.normalizer.count == expected.normalizer.count
    np.testing.assert_array_equal(actual.normalizer.mean, expected.normalizer.mean)
    assert (continued / "checkpoint-01.pt").read_bytes() == (
        uninterrupted / "checkpoint-01.pt").read_bytes()
    with np.load(continued / "rollout-03.npz") as resumed, np.load(
            uninterrupted / "rollout-03.npz") as full:
        np.testing.assert_array_equal(resumed["actions"], full["actions"])
        np.testing.assert_array_equal(resumed["inputs"], full["inputs"])


def test_widened_policy_restores_the_configured_width(tmp_path):
    config = PPOConfig(episodes=1, epochs=1, hidden_width_1=128)
    result = train_ppo(ToyEnv(), tmp_path / "wider", config=config)
    policy, normalizer, _, _ = load_checkpoint(tmp_path / "wider" / "checkpoint-01.pt")
    assert policy.actor[0].weight.shape == (128, 4)
    assert policy.critic[2].weight.shape == (64, 128)
    assert evaluate_policy(ToyEnv(), policy, normalizer) == evaluate_policy(
        ToyEnv(), result.policy, result.normalizer)
