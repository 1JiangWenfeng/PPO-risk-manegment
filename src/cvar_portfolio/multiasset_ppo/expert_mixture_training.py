"""Gate checkpoints are explicitly typed; experts retain the existing format."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from .policy import ActorCritic, ObservationNormalizer
from .expert_mixture_policy import GatePolicy
from .training import (PPOConfig, TrainingResult, collect_rollout, update_ppo,
                       save_checkpoint, load_checkpoint, seed_everything)


def save_gate(path, policy, norm, optimizer, config, completed, diagnostics):
    torch.save(dict(schema='expert-mixture-gate-v1', observation_dim=77, action_dim=2,
        config=asdict(config), policy=policy.state_dict(), normalizer=norm.state_dict(),
        optimizer=optimizer.state_dict(), completed_episodes=completed, diagnostics=diagnostics,
        torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate()), path)


def load_gate(path, restore_rng=False):
    p = torch.load(path, map_location='cpu', weights_only=False)
    if (p.get('schema'), p.get('observation_dim'), p.get('action_dim')) != ('expert-mixture-gate-v1', 77, 2):
        raise ValueError('not a supported gate checkpoint')
    c = PPOConfig(**p['config'])
    policy = GatePolicy(77, c.hidden_width_1, c.hidden_width_2)
    policy.load_state_dict(p['policy'])
    norm = ObservationNormalizer(77); norm.load_state_dict(p['normalizer'])
    optimizer = torch.optim.Adam(policy.parameters(), lr=c.learning_rate)
    optimizer.load_state_dict(p['optimizer'])
    if restore_rng:
        torch.set_rng_state(p['torch_rng']); np.random.set_state(p['numpy_rng']); random.setstate(p['python_rng'])
    return policy, norm, optimizer, p


def train(env, output, config, *, gate=False, resume=None, identity=None):
    output = Path(output)
    seed_everything(config.seed, config.cpu_threads)
    obs = env.reset()
    dim = 77 if gate else 62
    if obs.shape != (dim,):
        raise ValueError('unexpected observation size')
    previous, diagnostics, start = None, [], 0
    if resume:
        source = Path(resume)
        policy, norm, optimizer, payload = (load_gate(source, True) if gate else load_checkpoint(source))
        if payload['config'] != asdict(config):
            raise ValueError('resume config differs')
        stored = json.loads((source.parent/'identity.json').read_text(encoding='utf-8'))
        if stored != identity:
            raise ValueError('resume experiment identity differs')
        start = payload['completed_episodes']; diagnostics = payload['diagnostics']
        with np.load(source.parent/f'rollout-{start:02d}.npz') as f:
            previous = f['observations'].copy()
        if previous.shape != (len(env.signals), dim):
            raise ValueError('resume calendar differs')
    else:
        cls = GatePolicy if gate else ActorCritic
        policy = cls(dim, config.hidden_width_1, config.hidden_width_2)
        norm = ObservationNormalizer(dim)
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    output.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    write('identity.json', identity)
    write('config.json', dict(**asdict(config), policy_type='gate' if gate else 'expert',
        initial_parameter_sha256=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in policy.parameters())).hexdigest(),
        resumed_from=str(resume) if resume else None, parameters=sum(p.numel() for p in policy.parameters())))
    for episode in range(start, config.episodes):
        begun = time.monotonic()
        if previous is not None:
            norm.update(previous)
        policy.train()
        rollout = collect_rollout(env, policy, norm)
        row = update_ppo(policy, optimizer, rollout, config)
        risk = np.array([[i['target_cvar'], i['budget'], i['turnover_relaxation']] for i in rollout['infos']])
        if np.any(risk[:, 0] > risk[:, 1]+2e-6) or np.any(risk[:, 2] > 2e-6):
            raise ArithmeticError('training path violated original risk/turnover constraints')
        if gate:
            env.registry.verify_frozen()
        row.update(episode=episode+1, decisions=len(rollout['raw_rewards']),
            raw_reward_sum=float(rollout['raw_rewards'].sum()), normalizer_count=norm.count,
            seconds=time.monotonic()-begun, max_target_excess=float(np.maximum(0, risk[:,0]-risk[:,1]).max()))
        diagnostics.append(row)
        np.savez_compressed(output/f'rollout-{episode+1:02d}.npz', target_risk_audit=risk,
            **{k:v for k,v in rollout.items() if k != 'infos'})
        with (output/'training.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, allow_nan=False)+'\n')
        path = output/f'checkpoint-{episode+1:02d}.pt'
        if gate:
            save_gate(path, policy, norm, optimizer, config, episode+1, diagnostics)
        else:
            save_checkpoint(path, policy, norm, optimizer, config=config,
                completed_episodes=episode+1, diagnostics=diagnostics)
        print(json.dumps(row), flush=True)
        previous = rollout['observations']
    return TrainingResult(policy, norm, optimizer, diagnostics, None)
