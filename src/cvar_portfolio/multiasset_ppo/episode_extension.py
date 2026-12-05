"""Extend a frozen schedule without changing optimizer, RNG or normalization."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import time
import numpy as np
from .training import PPOConfig, load_checkpoint, collect_rollout, update_ppo, save_checkpoint


def extend_episodes(env, checkpoint, output, total):
    checkpoint, output = Path(checkpoint), Path(output)
    observation = np.asarray(env.reset())
    policy, normalizer, optimizer, payload = load_checkpoint(checkpoint, restore_rng=True)
    old = PPOConfig(**payload['config'])
    first = payload['completed_episodes']
    if first != old.episodes or total <= first:
        raise ValueError('extend only a completed schedule to a larger count')
    if observation.shape != (policy.observation_dim,):
        raise ValueError('observation dimension changed')
    diagnostics = list(payload['diagnostics'])
    if [r['episode'] for r in diagnostics] != list(range(1, first+1)):
        raise ValueError('incomplete trajectory history')
    with np.load(checkpoint.parent/f'rollout-{first:02d}.npz', allow_pickle=False) as archive:
        previous = archive['observations'].copy()
    if previous.shape != (diagnostics[-1]['decisions'], policy.observation_dim):
        raise ValueError('previous trajectory shape changed')
    if hasattr(env, 'signals') and len(env.signals) != len(previous):
        raise ValueError('decision calendar changed')
    if not np.isfinite(previous).all():
        raise ValueError('nonfinite previous observations')
    config = replace(old, episodes=total)
    original = json.loads((checkpoint.parent/'config.json').read_text(encoding='utf-8'))
    assert all(original[k] == v for k,v in asdict(old).items())
    output.mkdir(parents=True, exist_ok=False)
    (output/'config.json').write_text(json.dumps({**original, 'episodes':total,
        'prefix_checkpoint':str(checkpoint), 'prefix_episodes':first}, indent=2), encoding='utf-8')
    for episode in range(first,total):
        started=time.monotonic()
        normalizer.update(previous)
        policy.train()
        rollout=collect_rollout(env,policy,normalizer)
        row=update_ppo(policy,optimizer,rollout,config)
        row.update(episode=episode+1, decisions=len(rollout['raw_rewards']),
            raw_reward_sum=float(rollout['raw_rewards'].sum()),
            scaled_reward_sum=float(rollout['raw_rewards'].sum()*config.reward_scale),
            normalizer_count=normalizer.count, seconds=time.monotonic()-started)
        diagnostics.append(row)
        np.savez_compressed(output/f'rollout-{episode+1:02d}.npz',
            **{k:v for k,v in rollout.items() if k!='infos'})
        with (output/'training.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
        save_checkpoint(output/f'checkpoint-{episode+1:02d}.pt',policy,normalizer,optimizer,
            config=config,completed_episodes=episode+1,diagnostics=diagnostics)
        print(json.dumps(row,allow_nan=False),flush=True)
        previous=rollout['observations']
    return policy,normalizer,optimizer
