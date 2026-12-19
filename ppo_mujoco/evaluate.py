"""Policy evaluation: trained agents, perturbed environments and the random baseline.

Examples
--------
Evaluate a trained agent for 30 episodes::

    python -m ppo_mujoco.evaluate --model results/runs/hopper_baseline/seed_0/model.pt

Evaluate it with 20 % weaker gravity, or evaluate uniformly random actions::

    python -m ppo_mujoco.evaluate --model <model.pt> --gravity-scale 0.8
    python -m ppo_mujoco.evaluate --random --env-id Hopper-v4 --episodes 100
"""

from __future__ import annotations

import argparse
import json
from typing import Callable

import gymnasium as gym
import numpy as np
import torch

from .agent import ActorCritic
from .config import PPOConfig
from .envs import make_env
from .normalize import Normalizer

PolicyFn = Callable[[np.ndarray], np.ndarray]


class TrainedPolicy:
    """Maps raw observations to clipped actions using a trained agent.

    ``obs_noise_std`` adds Gaussian sensor noise, expressed in units of each
    observation dimension's standard deviation during training (the noise is
    added after normalisation). ``action_noise_std`` adds Gaussian actuator
    noise to the torque command before it is clipped to the valid range.
    """

    def __init__(
        self,
        agent: ActorCritic,
        normalizer: Normalizer,
        action_space: gym.spaces.Box,
        deterministic: bool = True,
        obs_noise_std: float = 0.0,
        action_noise_std: float = 0.0,
        seed: int = 0,
    ):
        self.agent = agent
        self.normalizer = normalizer
        self.low, self.high = action_space.low, action_space.high
        self.deterministic = deterministic
        self.obs_noise_std = obs_noise_std
        self.action_noise_std = action_noise_std
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = self.normalizer.obs(obs, update=False)
        if self.obs_noise_std > 0:
            x = x + self.rng.normal(0.0, self.obs_noise_std, x.shape).astype(np.float32)
        action = self.agent.act(torch.as_tensor(x), self.deterministic)[0].numpy()
        if self.action_noise_std > 0:
            action = action + self.rng.normal(0.0, self.action_noise_std, action.shape)
        return np.clip(action, self.low, self.high)


class RandomPolicy:
    """Uniformly random actions: the trivial benchmark."""

    def __init__(self, action_space: gym.spaces.Box, seed: int = 0):
        self.low, self.high = action_space.low, action_space.high
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(self.low, self.high, (obs.shape[0], self.low.shape[0]))


def run_episodes(
    policy: PolicyFn, envs: list[gym.Env], n_episodes: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``n_episodes`` complete episodes and return their returns and lengths.

    Episodes are run in batches of ``len(envs)`` so that the policy network is
    queried once per step for all environments that are still running.
    Episode ``k`` is always reset with seed ``seed + k``.
    """
    returns: list[float] = []
    lengths: list[int] = []
    while len(returns) < n_episodes:
        batch = envs[: min(len(envs), n_episodes - len(returns))]
        obs = np.stack(
            [env.reset(seed=seed + len(returns) + i)[0] for i, env in enumerate(batch)]
        ).astype(np.float32)
        active = np.ones(len(batch), dtype=bool)
        ep_return = np.zeros(len(batch))
        ep_length = np.zeros(len(batch), dtype=np.int64)
        while active.any():
            idx = np.flatnonzero(active)
            actions = policy(obs[idx])
            for j, i in enumerate(idx):
                o, r, terminated, truncated, _ = batch[i].step(actions[j])
                obs[i] = o
                ep_return[i] += r
                ep_length[i] += 1
                if terminated or truncated:
                    active[i] = False
        returns.extend(ep_return.tolist())
        lengths.extend(ep_length.tolist())
    return np.array(returns), np.array(lengths)


def load_checkpoint(path: str) -> tuple[ActorCritic, Normalizer, PPOConfig]:
    """Rebuild the agent and its normalisation statistics from ``model.pt``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = PPOConfig.from_dict(checkpoint["config"])
    obs_dim, act_dim = checkpoint["obs_dim"], checkpoint["act_dim"]
    agent = ActorCritic(obs_dim, act_dim, cfg.hidden_size, cfg.n_hidden_layers)
    agent.load_state_dict(checkpoint["model"])
    agent.eval()
    normalizer = Normalizer(
        obs_dim, cfg.n_envs, cfg.gamma, cfg.normalize_obs, cfg.normalize_reward
    )
    normalizer.load_state_dict(checkpoint["normalizer"])
    return agent, normalizer, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=str, help="path to a model.pt checkpoint")
    parser.add_argument("--random", action="store_true", help="evaluate random actions")
    parser.add_argument("--env-id", type=str, help="defaults to the training environment")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=100_000)
    parser.add_argument("--stochastic", action="store_true", help="sample actions")
    parser.add_argument("--gravity-scale", type=float, default=1.0)
    parser.add_argument("--mass-scale", type=float, default=1.0)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--obs-noise-std", type=float, default=0.0)
    parser.add_argument("--action-noise-std", type=float, default=0.0)
    parser.add_argument("--output", type=str, help="optional JSON file for the results")
    args = parser.parse_args()
    if not args.random and not args.model:
        parser.error("give --model or --random")
    if args.random and not args.env_id:
        parser.error("--random needs --env-id")

    torch.set_num_threads(1)
    agent = normalizer = None
    env_id = args.env_id
    if not args.random:
        agent, normalizer, cfg = load_checkpoint(args.model)
        env_id = env_id or cfg.env_id

    envs = [
        make_env(env_id, args.gravity_scale, args.mass_scale, args.friction_scale)
        for _ in range(min(10, args.episodes))
    ]
    if args.random:
        policy: PolicyFn = RandomPolicy(envs[0].action_space, args.seed)
    else:
        policy = TrainedPolicy(
            agent,
            normalizer,
            envs[0].action_space,
            deterministic=not args.stochastic,
            obs_noise_std=args.obs_noise_std,
            action_noise_std=args.action_noise_std,
            seed=args.seed,
        )
    returns, lengths = run_episodes(policy, envs, args.episodes, args.seed)
    for env in envs:
        env.close()

    result = {
        "env_id": env_id,
        "policy": "random" if args.random else args.model,
        "episodes": args.episodes,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std()),
        "return_min": float(returns.min()),
        "return_max": float(returns.max()),
        "length_mean": float(lengths.mean()),
        "returns": returns.tolist(),
        "lengths": lengths.tolist(),
    }
    print(
        f"{env_id}: return {result['return_mean']:.1f} +/- {result['return_std']:.1f} "
        f"(min {result['return_min']:.1f}, max {result['return_max']:.1f}), "
        f"mean length {result['length_mean']:.1f} over {args.episodes} episodes"
    )
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
