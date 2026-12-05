"""Finite on-policy PPO training, with terminal episodes and auditable raw rewards."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from shutil import copyfile
import time

import numpy as np
import torch

from .policy import ActorCritic, ObservationNormalizer


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 42
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    value_coefficient: float = .5
    entropy_coefficient: float = 0.
    max_grad_norm: float = .5
    episodes: int = 20
    epochs: int = 4
    batch_size: int = 64
    reward_scale: float = 100.
    cpu_threads: int = 2
    hidden_width_1: int = 64
    hidden_width_2: int = 64


@dataclass
class TrainingResult:
    policy: ActorCritic
    normalizer: ObservationNormalizer
    optimizer: torch.optim.Optimizer
    diagnostics: list
    validation: dict | None


def seed_everything(seed, cpu_threads=2):
    torch.set_num_threads(cpu_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generalized_advantage_estimate(rewards, values, dones, *, gamma=.99, gae_lambda=.95, bootstrap=0.):
    rewards, values, dones = [np.asarray(x) for x in (rewards, values, dones)]
    if rewards.ndim != 1 or rewards.shape != values.shape or rewards.shape != dones.shape or not len(rewards):
        raise ValueError("GAE inputs must be matching nonempty vectors")
    if not np.isfinite(rewards).all() or not np.isfinite(values).all() or not np.isfinite(bootstrap):
        raise ValueError("nonfinite GAE inputs")
    advantages = np.zeros(len(rewards), dtype=np.float64)
    carry = 0.
    for t in reversed(range(len(rewards))):
        next_value = bootstrap if t == len(rewards) - 1 else values[t + 1]
        live = 1. - float(dones[t])
        delta = rewards[t] + gamma * live * next_value - values[t]
        carry = delta + gamma * gae_lambda * live * carry
        advantages[t] = carry
    return advantages, advantages + values


def collect_rollout(env, policy, normalizer, *, deterministic=False):
    observation = np.asarray(env.reset(), dtype=np.float64)
    records = {k: [] for k in ("observations", "inputs", "actions", "log_probs", "values", "raw_rewards", "dones", "infos")}
    done = False
    while not done:
        normalized = normalizer.transform(observation)
        z, log_prob, value = policy.act(torch.from_numpy(normalized), deterministic=deterministic)
        raw_action = z.numpy().copy()
        next_observation, reward, done, info = env.step(raw_action.copy())
        if not np.isfinite(reward):
            raise ValueError("nonfinite environment reward")
        for key, item in (("observations", observation.copy()), ("inputs", normalized),
                          ("actions", raw_action), ("log_probs", float(log_prob)),
                          ("values", float(value)), ("raw_rewards", float(reward)),
                          ("dones", bool(done)), ("infos", info)):
            records[key].append(item)
        observation = np.asarray(next_observation, dtype=np.float64)
    for key in records:
        if key != "infos":
            records[key] = np.asarray(records[key])
    return records


def update_ppo(policy, optimizer, rollout, config):
    adv, returns = generalized_advantage_estimate(
        rollout["raw_rewards"] * config.reward_scale, rollout["values"], rollout["dones"],
        gamma=config.gamma, gae_lambda=config.gae_lambda)
    adv = (adv - adv.mean()) / max(adv.std(), 1e-8)
    inputs, actions, old_log, adv, returns = [torch.as_tensor(x, dtype=torch.float32) for x in
        (rollout["inputs"], rollout["actions"], rollout["log_probs"], adv, returns)]
    metrics = []
    with torch.no_grad():
        before = (policy.evaluate_actions(inputs, actions)[0] - old_log).exp()
    # Batched vs scalar float32 evaluation may differ by a few ulps.
    if not torch.allclose(before, torch.ones_like(before), atol=2e-5, rtol=2e-5):
        raise RuntimeError("behavior policy ratio differs before update")
    for _ in range(config.epochs):
        order = torch.randperm(len(inputs))
        for batch in order.split(config.batch_size):
            log_prob, entropy, value = policy.evaluate_actions(inputs[batch], actions[batch])
            ratio = (log_prob - old_log[batch]).exp()
            policy_loss = -torch.minimum(ratio * adv[batch], ratio.clamp(1-config.clip, 1+config.clip) * adv[batch]).mean()
            value_loss = ((value - returns[batch]) ** 2).mean()
            loss = policy_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in policy.parameters()):
                raise FloatingPointError("nonfinite PPO parameters")
            with torch.no_grad():
                log_ratio = log_prob - old_log[batch]
                metrics.append([float(policy_loss), float(value_loss), float(entropy.mean()), float(grad_norm),
                                float(((ratio - 1) - log_ratio).mean()), float(((ratio-1).abs() > config.clip).float().mean())])
    names = ("policy_loss", "value_loss", "entropy", "gradient_norm", "approx_kl", "clip_fraction")
    result = dict(zip(names, np.mean(metrics, axis=0).tolist()))
    result["initial_ratio_max_error"] = float((before-1).abs().max())
    result["max_gradient_norm_before_clip"] = float(np.max(np.asarray(metrics)[:, 3]))
    return result


def evaluate_policy(env, policy, normalizer):
    policy.eval()
    rollout = collect_rollout(env, policy, normalizer, deterministic=True)
    return {"raw_rewards": rollout["raw_rewards"].tolist(), "actions": rollout["actions"].tolist(),
            "infos": rollout["infos"], "decisions": len(rollout["raw_rewards"]),
            "raw_reward_sum": float(rollout["raw_rewards"].sum()), "action_rule": "Gaussian mean z (not expected weights)"}


def save_checkpoint(path, policy, normalizer, optimizer, *, config, completed_episodes, diagnostics):
    payload = {"schema": 1, "observation_dim": policy.observation_dim,
               "policy": policy.state_dict(), "normalizer": normalizer.state_dict(),
               "optimizer": optimizer.state_dict(), "config": asdict(config),
               "completed_episodes": completed_episodes, "diagnostics": diagnostics,
               "torch_rng": torch.get_rng_state(), "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
    torch.save(payload, Path(path))


def load_checkpoint(path, *, restore_rng=True):
    """Load only locally trusted checkpoints (contains Python RNG/NumPy objects)."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = PPOConfig(**payload["config"])
    torch.set_num_threads(config.cpu_threads)
    policy = ActorCritic(payload["observation_dim"], config.hidden_width_1, config.hidden_width_2)
    policy.load_state_dict(payload["policy"])
    normalizer = ObservationNormalizer(payload["observation_dim"])
    normalizer.load_state_dict(payload["normalizer"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        torch.set_rng_state(payload["torch_rng"])
        np.random.set_state(payload["numpy_rng"])
        random.setstate(payload["python_rng"])
    return policy, normalizer, optimizer, payload


def train_ppo(env, output_dir, *, config=PPOConfig(), validation_env=None, resume_checkpoint=None):
    if min(config.episodes, config.epochs, config.batch_size, config.cpu_threads,
           config.hidden_width_1, config.hidden_width_2) < 1:
        raise ValueError("positive training counts and hidden widths required")
    if validation_env is env:
        raise ValueError("validation requires an independent environment")
    output_dir = Path(output_dir)
    seed_everything(config.seed, config.cpu_threads)
    observation = np.asarray(env.reset())
    if observation.ndim != 1:
        raise ValueError("environment observation must be 1D")
    first_episode = 0
    diagnostics, previous_observations = [], None
    if resume_checkpoint is None:
        policy = ActorCritic(len(observation), config.hidden_width_1, config.hidden_width_2)
        normalizer = ObservationNormalizer(len(observation))
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
        initial_hash = hashlib.sha256(b"".join(p.detach().numpy().tobytes()
                                               for p in policy.parameters())).hexdigest()
        run_config = {**asdict(config), "initial_parameter_sha256": initial_hash,
            "normalizer": "identity first rollout; previous training rollout moments thereafter; clip +/-10; variance floor 1e-8",
            "log_std_bounds": [-5, 2]}
    else:
        checkpoint = Path(resume_checkpoint)
        policy, normalizer, optimizer, payload = load_checkpoint(checkpoint)
        first_episode = payload["completed_episodes"]
        diagnostics = list(payload["diagnostics"])
        if (PPOConfig(**payload["config"]) != config or policy.observation_dim != len(observation)
                or not 1 <= first_episode <= config.episodes
                or [d["episode"] for d in diagnostics] != list(range(1, first_episode+1))
                or checkpoint.name != f"checkpoint-{first_episode:02d}.pt"):
            raise ValueError("resume checkpoint does not match the current training schedule")
        if hasattr(env, "signals") and len(env.signals) != diagnostics[-1]["decisions"]:
            raise ValueError("resume checkpoint decision calendar changed")
        source = checkpoint.parent
        with np.load(source / f"rollout-{first_episode:02d}.npz", allow_pickle=False) as prior:
            previous_observations = prior["observations"]
        if (previous_observations.shape != (diagnostics[-1]["decisions"], len(observation))
                or not np.isfinite(previous_observations).all()):
            raise ValueError("resume checkpoint does not match the previous rollout")
        run_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        legacy_widths = {"hidden_width_1": 64, "hidden_width_2": 64}
        if any(run_config.get(k, legacy_widths.get(k)) != v for k, v in asdict(config).items()):
            raise ValueError("resume run configuration changed")

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    if first_episode:
        for count in range(1, first_episode+1):
            for name in (f"checkpoint-{count:02d}.pt", f"rollout-{count:02d}.npz"):
                copyfile(source / name, output_dir / name)
        (output_dir / "training.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False)+"\n" for row in diagnostics), encoding="utf-8")
    for episode in range(first_episode, config.episodes):
        started = time.monotonic()
        if previous_observations is not None:
            normalizer.update(previous_observations)
        policy.train()
        rollout = collect_rollout(env, policy, normalizer)
        row = update_ppo(policy, optimizer, rollout, config)
        row.update(episode=episode+1, decisions=len(rollout["raw_rewards"]),
                   raw_reward_sum=float(rollout["raw_rewards"].sum()),
                   scaled_reward_sum=float(rollout["raw_rewards"].sum()*config.reward_scale),
                   normalizer_count=normalizer.count, seconds=time.monotonic()-started)
        diagnostics.append(row)
        # Numerical rollout evidence is compact and preserves original logits.
        np.savez_compressed(output_dir / f"rollout-{episode+1:02d}.npz",
                            **{k: v for k, v in rollout.items() if k != "infos"})
        with (output_dir / "training.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row,allow_nan=False),flush=True)
        save_checkpoint(output_dir / f"checkpoint-{episode+1:02d}.pt", policy, normalizer, optimizer,
                        config=config, completed_episodes=episode+1, diagnostics=diagnostics)
        previous_observations = rollout["observations"]
    validation = evaluate_policy(validation_env, policy, normalizer) if validation_env is not None else None
    return TrainingResult(policy, normalizer, optimizer, diagnostics, validation)
