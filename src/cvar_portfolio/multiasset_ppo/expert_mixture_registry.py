"""Frozen experts routed by execution year with explicit fit cutoffs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .training import load_checkpoint
from .environment import proposal_from_latent

NAMES = ('conservative', 'balanced', 'aggressive')
PENALTIES = dict(zip(NAMES, (2., .5, .1)))


def fingerprint(policy, normalizer):
    h = hashlib.sha256()
    for key, value in policy.state_dict().items():
        h.update(key.encode()); h.update(value.cpu().numpy().tobytes())
    h.update(str(normalizer.count).encode())
    h.update(normalizer.mean.tobytes()); h.update(normalizer.m2.tobytes())
    return h.hexdigest()


def validate_route(year, execution, cutoff, trained_until):
    if execution//10000 != year or not trained_until <= cutoff < execution:
        raise ValueError('noncausal expert route or execution-year mismatch')


class ExpertRegistry:
    def __init__(self, entries):
        self.entries = entries
        self.loaded = {}

    def _load(self, year, name):
        key = (year, name)
        if key not in self.loaded:
            entry = self.entries[str(year)][name]
            path = Path(entry['checkpoint'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('expert checkpoint digest mismatch')
            # Lazy loading a new annual expert must not consume gate action RNG.
            with torch.random.fork_rng(devices=[]):
                p, n, _, payload = load_checkpoint(path, restore_rng=False)
            if p.observation_dim != 62 or payload['completed_episodes'] != 20:
                raise ValueError('incomplete expert checkpoint')
            p.eval(); p.requires_grad_(False)
            self.loaded[key] = (p, n, fingerprint(p, n))
        return self.loaded[key]

    def proposals(self, raw_observation, *, execution, cutoff):
        obs = np.asarray(raw_observation, dtype=np.float32)
        if obs.shape != (62,) or not np.isfinite(obs).all():
            raise ValueError('experts require a common finite 62-vector')
        year = execution//10000
        result, evidence = [], []
        for name in NAMES:
            entry = self.entries[str(year)][name]
            validate_route(year, execution, cutoff, entry['trained_until'])
            policy, norm, sha = self._load(year, name)
            with torch.inference_mode():
                z = policy.act(torch.from_numpy(norm.transform(obs)), deterministic=True)[0].numpy()
            result.append(proposal_from_latent(z))
            evidence.append(dict(name=name, year=year, trained_until=entry['trained_until'],
                checkpoint_sha256=entry['sha256'], frozen_state_sha256=sha))
        return np.asarray(result), evidence

    def verify_frozen(self):
        for p, n, sha in self.loaded.values():
            if fingerprint(p, n) != sha:
                raise ValueError('expert weights or normalization changed during gate training')
