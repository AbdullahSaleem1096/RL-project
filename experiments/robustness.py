"""Robustness study: test the trained baseline agents in environments they never saw.

Each of the baseline policies (one per training seed) is evaluated, without
any further training, while one factor at a time is changed:

* physics:  gravity, body mass, ground friction (scale factors on the nominal value)
* sensing:  Gaussian observation noise (in units of each feature's training std)
* actuation: Gaussian noise added to the torque commands

Writes one row per (factor, value, model seed, episode) to
``results/robustness.csv``::

    python -m experiments.robustness
"""

from __future__ import annotations

import argparse
import csv
import os
from multiprocessing import Pool

import torch

from ppo_mujoco.envs import make_env
from ppo_mujoco.evaluate import TrainedPolicy, load_checkpoint, run_episodes

from .definitions import baseline

OUTPUT = "results/robustness.csv"
EVAL_SEED = 3_000_000

# factor -> (keyword understood by make_env / TrainedPolicy, values to test)
FACTORS: dict[str, list[float]] = {
    # The physics grids are dense near 1.0: the agents turned out to be
    # sensitive to changes of only 5-10 %.
    "gravity_scale": [0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5],
    "mass_scale": [0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0],
    "friction_scale": [0.5, 0.75, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0],
    "obs_noise_std": [0.0, 0.05, 0.1, 0.2, 0.4],
    "action_noise_std": [0.0, 0.1, 0.2, 0.4, 0.8],
}
PHYSICS_FACTORS = ("gravity_scale", "mass_scale", "friction_scale")


def evaluate_model(job: tuple[int, int]) -> list[list]:
    model_seed, episodes = job
    torch.set_num_threads(1)
    agent, normalizer, cfg = load_checkpoint(os.path.join(baseline.run_dir(model_seed), "model.pt"))
    rows = []
    for factor, values in FACTORS.items():
        for value in values:
            env_kwargs = {factor: value} if factor in PHYSICS_FACTORS else {}
            policy_kwargs = {factor: value} if factor not in PHYSICS_FACTORS else {}
            envs = [make_env(cfg.env_id, **env_kwargs) for _ in range(episodes)]
            policy = TrainedPolicy(
                agent, normalizer, envs[0].action_space, seed=EVAL_SEED + model_seed, **policy_kwargs
            )
            returns, lengths = run_episodes(policy, envs, episodes, EVAL_SEED)
            for env in envs:
                env.close()
            rows += [
                [factor, value, model_seed, episode, f"{ret:.3f}", int(length)]
                for episode, (ret, length) in enumerate(zip(returns, lengths))
            ]
            print(
                f"model seed {model_seed} | {factor} = {value:<5} | "
                f"return {returns.mean():8.1f} | length {lengths.mean():6.1f}",
                flush=True,
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--episodes", type=int, default=10, help="episodes per setting and model")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    jobs = [(seed, args.episodes) for seed in baseline.seeds]
    with Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(evaluate_model, jobs)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["factor", "value", "model_seed", "episode", "return", "length"])
        for rows in results:
            writer.writerows(rows)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
