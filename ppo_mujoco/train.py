"""PPO training loop.

Example::

    python -m ppo_mujoco.train --env-id Hopper-v4 --seed 0 \
        --run-dir results/runs/hopper_baseline/seed_0

Files written to ``run_dir``:

* ``config.json``     - the hyperparameters of the run
* ``progress.csv``    - one row per policy update (returns, losses, diagnostics)
* ``episodes.csv``    - every training episode (time step, return, length)
* ``eval.csv``        - periodic evaluations of the deterministic policy
* ``model.pt``        - final network weights and normalisation statistics
* ``final_eval.json`` - evaluation of the final policy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch

from .agent import ActorCritic, compute_gae, ppo_update
from .config import PPOConfig
from .envs import SyncVecEnv, make_env
from .evaluate import TrainedPolicy, run_episodes
from .normalize import Normalizer

PROGRESS_COLUMNS = [
    "update",
    "timesteps",
    "time_s",
    "steps_per_s",
    "train_return_100",
    "train_length_100",
    "episodes",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "learning_rate",
    "action_std",
]
EVAL_COLUMNS = ["timesteps", "return_mean", "return_std", "return_min", "return_max", "length_mean"]

# Evaluation episodes use seeds far away from the training seeds.
EVAL_SEED_OFFSET = 1_000_000
FINAL_EVAL_SEED_OFFSET = 2_000_000


def train(cfg: PPOConfig, verbose: bool = True) -> dict:
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    os.makedirs(cfg.run_dir, exist_ok=True)
    with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    envs = SyncVecEnv([make_env(cfg.env_id) for _ in range(cfg.n_envs)])
    eval_envs = [make_env(cfg.env_id) for _ in range(cfg.eval_episodes)]
    obs_dim, act_dim = envs.obs_dim, envs.act_dim
    act_low, act_high = envs.action_space.low, envs.action_space.high

    agent = ActorCritic(obs_dim, act_dim, cfg.hidden_size, cfg.n_hidden_layers)
    # fused=True runs the Adam update for all parameters in one native call
    # (about 4x cheaper than the default per-tensor Python loop on CPU).
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5, fused=True)
    normalizer = Normalizer(
        obs_dim, cfg.n_envs, cfg.gamma, cfg.normalize_obs, cfg.normalize_reward
    )
    eval_policy = TrainedPolicy(agent, normalizer, envs.action_space, deterministic=True)

    # Rollout storage, indexed [time step, environment].
    T, N = cfg.n_steps, cfg.n_envs
    buf_obs = np.zeros((T, N, obs_dim), dtype=np.float32)
    buf_actions = np.zeros((T, N, act_dim), dtype=np.float32)
    buf_log_probs = np.zeros((T, N), dtype=np.float32)
    buf_rewards = np.zeros((T, N), dtype=np.float32)
    buf_dones = np.zeros((T, N), dtype=np.float32)
    buf_values = np.zeros((T, N), dtype=np.float32)

    progress_file = open(os.path.join(cfg.run_dir, "progress.csv"), "w", newline="")
    progress = csv.DictWriter(progress_file, fieldnames=PROGRESS_COLUMNS)
    progress.writeheader()
    episodes_file = open(os.path.join(cfg.run_dir, "episodes.csv"), "w", newline="")
    episodes = csv.writer(episodes_file)
    episodes.writerow(["timesteps", "return", "length"])
    eval_file = open(os.path.join(cfg.run_dir, "eval.csv"), "w", newline="")
    evals = csv.DictWriter(eval_file, fieldnames=EVAL_COLUMNS)
    evals.writeheader()

    def run_eval(timesteps: int) -> float:
        returns, lengths = run_episodes(
            eval_policy, eval_envs, cfg.eval_episodes, cfg.seed + EVAL_SEED_OFFSET
        )
        evals.writerow(
            {
                "timesteps": timesteps,
                "return_mean": returns.mean(),
                "return_std": returns.std(),
                "return_min": returns.min(),
                "return_max": returns.max(),
                "length_mean": lengths.mean(),
            }
        )
        eval_file.flush()
        return float(returns.mean())

    recent_returns: deque[float] = deque(maxlen=100)
    recent_lengths: deque[int] = deque(maxlen=100)
    episode_count = 0
    global_step = 0
    start_time = time.time()

    obs = normalizer.obs(envs.reset(seed=cfg.seed * 1000), update=True)
    last_eval = run_eval(0)

    for update in range(1, cfg.num_updates + 1):
        if cfg.anneal_lr:
            lr = cfg.learning_rate * (1.0 - (update - 1) / cfg.num_updates)
            for group in optimizer.param_groups:
                group["lr"] = lr

        # ------------------------------------------------------------------
        # 1. Collect n_steps transitions from every environment.
        # ------------------------------------------------------------------
        for t in range(T):
            action, log_prob, value = agent.act(torch.as_tensor(obs))
            action = action.numpy()
            raw_obs, raw_reward, terminated, truncated, final_obs, finished = envs.step(
                np.clip(action, act_low, act_high)
            )
            done = terminated | truncated
            reward = normalizer.reward(raw_reward, done)

            # An episode cut off by the time limit did not really end: the
            # robot would have kept collecting reward. Add the discounted value
            # of the state it was in so the critic is not taught that running
            # for 1000 steps leads to zero future reward.
            timeout = truncated & ~terminated
            if timeout.any():
                with torch.no_grad():
                    final = normalizer.obs(final_obs[timeout], update=False)
                    reward[timeout] += cfg.gamma * agent.value(torch.as_tensor(final)).numpy()

            buf_obs[t] = obs
            buf_actions[t] = action
            buf_log_probs[t] = log_prob.numpy()
            buf_values[t] = value.numpy()
            buf_rewards[t] = reward
            buf_dones[t] = done

            obs = normalizer.obs(raw_obs, update=True)
            global_step += N
            for ep_return, ep_length in finished:
                recent_returns.append(ep_return)
                recent_lengths.append(ep_length)
                episodes.writerow([global_step, f"{ep_return:.3f}", ep_length])
                episode_count += 1

        # ------------------------------------------------------------------
        # 2. Advantages and value targets.
        # ------------------------------------------------------------------
        with torch.no_grad():
            last_value = agent.value(torch.as_tensor(obs)).numpy()
        advantages, returns = compute_gae(
            buf_rewards, buf_values, buf_dones, last_value, cfg.gamma, cfg.gae_lambda
        )

        # ------------------------------------------------------------------
        # 3. Optimise the clipped surrogate objective.
        # ------------------------------------------------------------------
        stats = ppo_update(
            agent,
            optimizer,
            torch.as_tensor(buf_obs.reshape(T * N, obs_dim)),
            torch.as_tensor(buf_actions.reshape(T * N, act_dim)),
            torch.as_tensor(buf_log_probs.reshape(T * N)),
            torch.as_tensor(advantages.reshape(T * N)),
            torch.as_tensor(returns.reshape(T * N)),
            cfg,
            rng,
        )

        # ------------------------------------------------------------------
        # 4. Logging and periodic evaluation.
        # ------------------------------------------------------------------
        values_flat, returns_flat = buf_values.reshape(-1), returns.reshape(-1)
        target_var = returns_flat.var()
        explained_var = (
            float("nan") if target_var == 0 else 1.0 - (returns_flat - values_flat).var() / target_var
        )
        elapsed = time.time() - start_time
        row = {
            "update": update,
            "timesteps": global_step,
            "time_s": round(elapsed, 1),
            "steps_per_s": round(global_step / elapsed, 1),
            "train_return_100": np.mean(recent_returns) if recent_returns else float("nan"),
            "train_length_100": np.mean(recent_lengths) if recent_lengths else float("nan"),
            "episodes": episode_count,
            "explained_variance": explained_var,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "action_std": agent.log_std.exp().mean().item(),
            **stats,
        }
        progress.writerow(row)
        progress_file.flush()

        if update % cfg.eval_interval_updates == 0 or update == cfg.num_updates:
            last_eval = run_eval(global_step)
            episodes_file.flush()
            if verbose:
                print(
                    f"[{cfg.env_id} seed {cfg.seed}] step {global_step:>8d} | "
                    f"train return {row['train_return_100']:8.1f} | eval return {last_eval:8.1f} | "
                    f"value loss {stats['value_loss']:.4f} | kl {stats['approx_kl']:.4f} | "
                    f"{row['steps_per_s']:.0f} steps/s",
                    flush=True,
                )

    train_time = time.time() - start_time

    torch.save(
        {
            "model": agent.state_dict(),
            "normalizer": normalizer.state_dict(),
            "config": cfg.to_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        os.path.join(cfg.run_dir, "model.pt"),
    )

    final_returns, final_lengths = run_episodes(
        eval_policy, eval_envs, cfg.final_eval_episodes, cfg.seed + FINAL_EVAL_SEED_OFFSET
    )
    summary = {
        "env_id": cfg.env_id,
        "seed": cfg.seed,
        "timesteps": global_step,
        "train_time_s": round(train_time, 1),
        "final_train_return_100": float(np.mean(recent_returns)) if recent_returns else None,
        "final_eval_return_mean": float(final_returns.mean()),
        "final_eval_return_std": float(final_returns.std()),
        "final_eval_length_mean": float(final_lengths.mean()),
        "final_eval_returns": final_returns.tolist(),
        "final_eval_lengths": final_lengths.tolist(),
    }
    with open(os.path.join(cfg.run_dir, "final_eval.json"), "w") as f:
        json.dump(summary, f, indent=2)

    for handle in (progress_file, episodes_file, eval_file):
        handle.close()
    envs.close()
    for env in eval_envs:
        env.close()
    if verbose:
        print(
            f"[{cfg.env_id} seed {cfg.seed}] finished in {train_time / 60:.1f} min | "
            f"final eval return {summary['final_eval_return_mean']:.1f} "
            f"+/- {summary['final_eval_return_std']:.1f}",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on a Gymnasium MuJoCo task.")
    PPOConfig.add_arguments(parser)
    train(PPOConfig.from_args(parser.parse_args()))


if __name__ == "__main__":
    main()
