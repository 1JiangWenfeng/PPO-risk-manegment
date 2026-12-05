"""Isolated two-logit gate; original three-logit policy remains unchanged."""
import numpy as np
import torch
from torch import nn
from .policy import ActorCritic


def mixing_weights(raw):
    z = np.asarray(raw, dtype=float)
    if z.shape != (2,) or not np.isfinite(z).all():
        raise ValueError('gate requires two finite raw logits')
    z = np.r_[z, 0.]
    p = np.exp(z-z.max())
    return p/p.sum()


class GatePolicy(ActorCritic):
    def __init__(self, observation_dim=77, hidden_width_1=32, hidden_width_2=16):
        nn.Module.__init__(self)
        self.observation_dim = observation_dim
        def network(n):
            return nn.Sequential(nn.Linear(observation_dim, hidden_width_1), nn.Tanh(),
                nn.Linear(hidden_width_1, hidden_width_2), nn.Tanh(), nn.Linear(hidden_width_2, n))
        self.actor, self.critic = network(2), network(1)
        self.log_std = nn.Parameter(torch.zeros(2))
        for net, gain in ((self.actor, .01), (self.critic, 1.)):
            for layer in net:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(net[-1].weight, gain=gain)
