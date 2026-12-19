"""Benchmark: return of uniformly random actions in every environment used.

Writes ``results/random_baseline.json``::

    python -m experiments.random_baseline
"""

from __future__ import annotations

import argparse
import json
import os

from ppo_mujoco.envs import make_env
from ppo_mujoco.evaluate import RandomPolicy, run_episodes

ENV_IDS = ["Hopper-v4", "Walker2d-v4", "HalfCheetah-v4"]
OUTPUT = "results/random_baseline.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    results = {}
    for env_id in ENV_IDS:
        envs = [make_env(env_id) for _ in range(10)]
        policy = RandomPolicy(envs[0].action_space, args.seed)
        returns, lengths = run_episodes(policy, envs, args.episodes, args.seed)
        for env in envs:
            env.close()
        results[env_id] = {
            "episodes": args.episodes,
            "return_mean": float(returns.mean()),
            "return_std": float(returns.std()),
            "return_min": float(returns.min()),
            "return_max": float(returns.max()),
            "length_mean": float(lengths.mean()),
        }
        print(
            f"{env_id}: random return {returns.mean():.1f} +/- {returns.std():.1f}, "
            f"mean episode length {lengths.mean():.1f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
