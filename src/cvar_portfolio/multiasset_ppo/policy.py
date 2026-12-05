"""Small CPU Gaussian policy; probabilities always refer to original logits."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Independent, Normal


class ObservationNormalizer:
    """Training-only running moments, frozen throughout each rollout and update.

    The first rollout uses identity normalization. Subsequent rollouts incorporate
    completed training observations. Evaluation never calls update.
    """

    def __init__(self, dimension: int):
        self.count = 0
        self.mean = np.zeros(dimension, dtype=np.float64)
        self.m2 = np.zeros(dimension, dtype=np.float64)

    def update(self, observations):
        x = np.asarray(observations, dtype=np.float64)
        if x.ndim != 2 or x.shape[1:] != self.mean.shape or not np.isfinite(x).all() or len(x) == 0:
            raise ValueError("invalid training observations")
        n = len(x)
        delta = x.mean(axis=0) - self.mean
        total = self.count + n
        self.m2 += ((x - x.mean(axis=0)) ** 2).sum(axis=0) + delta ** 2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def transform(self, observation):
        x = np.asarray(observation, dtype=np.float64)
        if x.shape[-1:] != self.mean.shape or not np.isfinite(x).all():
            raise ValueError("invalid observation shape or nonfinite values")
        if self.count:
            x = (x - self.mean) / np.sqrt(np.maximum(self.m2 / self.count, 1e-8))
        return np.clip(x, -10, 10).astype(np.float32)

    def state_dict(self):
        return {"count": self.count, "mean": self.mean.copy(), "m2": self.m2.copy()}

    def load_state_dict(self, state):
        self.count = int(state["count"])
        self.mean = np.asarray(state["mean"], dtype=np.float64).copy()
        self.m2 = np.asarray(state["m2"], dtype=np.float64).copy()


class ActorCritic(nn.Module):
    def __init__(self, observation_dim: int, hidden_width_1: int = 64, hidden_width_2: int = 64):
        super().__init__()
        self.observation_dim = observation_dim

        def network(output):
            return nn.Sequential(nn.Linear(observation_dim, hidden_width_1), nn.Tanh(),
                                 nn.Linear(hidden_width_1, hidden_width_2), nn.Tanh(),
                                 nn.Linear(hidden_width_2, output))
        self.actor = network(3)
        self.critic = network(1)
        self.log_std = nn.Parameter(torch.zeros(3))
        for net, gain in ((self.actor, .01), (self.critic, 1.0)):
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[-1].weight, gain=gain)

    def distribution(self, observations):
        # Fixed numerical bounds, not selected by validation performance.
        return Independent(Normal(self.actor(observations), self.log_std.clamp(-5, 2).exp()), 1)

    def value(self, observations):
        return self.critic(observations).squeeze(-1)

    def evaluate_actions(self, observations, raw_actions):
        dist = self.distribution(observations)
        return dist.log_prob(raw_actions), dist.entropy(), self.value(observations)

    @torch.no_grad()
    def act(self, observations, deterministic=False):
        dist = self.distribution(observations)
        z = dist.mean if deterministic else dist.sample()
        return z, dist.log_prob(z), self.value(observations)
