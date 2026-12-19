"""Hyperparameters of a single PPO training run."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields


@dataclass
class PPOConfig:
    # Task
    env_id: str = "Hopper-v4"
    seed: int = 0
    total_timesteps: int = 1_000_000

    # Data collection: n_envs * n_steps transitions are gathered per update.
    n_envs: int = 8
    n_steps: int = 256

    # Optimisation
    n_epochs: int = 10  # passes over each batch of collected data
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    anneal_lr: bool = True  # linear decay of the learning rate to zero
    max_grad_norm: float = 0.5

    # PPO objective
    gamma: float = 0.99  # discount factor
    gae_lambda: float = 0.95  # bias/variance trade-off of the advantage estimator
    clip_range: float = 0.2  # epsilon of the clipped surrogate objective
    ent_coef: float = 0.0  # entropy bonus weight
    vf_coef: float = 0.5  # value loss weight

    # Model
    hidden_size: int = 64
    n_hidden_layers: int = 2

    # Input/target scaling
    normalize_obs: bool = True
    normalize_reward: bool = True

    # Evaluation (deterministic policy, frozen normalisation statistics)
    eval_interval_updates: int = 20
    eval_episodes: int = 10
    final_eval_episodes: int = 30

    # Bookkeeping
    run_dir: str = "results/runs/debug/seed_0"
    torch_threads: int = 1

    @property
    def batch_size(self) -> int:
        return self.n_envs * self.n_steps

    @property
    def num_updates(self) -> int:
        return self.total_timesteps // self.batch_size

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PPOConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Expose every field as a ``--field-name`` command line option."""
        for f in fields(cls):
            flag = "--" + f.name.replace("_", "-")
            if f.type in (bool, "bool"):
                parser.add_argument(flag, type=_str2bool, default=f.default, metavar="BOOL")
            else:
                caster = {"int": int, "float": float, "str": str}.get(str(f.type), f.type)
                parser.add_argument(flag, type=caster, default=f.default)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PPOConfig":
        return cls.from_dict(vars(args))


def _str2bool(value: str) -> bool:
    if value.lower() in ("1", "true", "yes", "y"):
        return True
    if value.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")
