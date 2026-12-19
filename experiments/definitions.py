"""All experiments of the project, in one place.

Every entry is a *variant*: a named set of hyperparameter overrides on top of
``PPOConfig`` defaults, trained with several random seeds. Results for a
variant are stored in ``results/runs/<variant name>/seed_<k>/``.

Variants are grouped into studies. The groups are listed in priority order:
``run_all.py`` trains them from top to bottom.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RUNS_DIR = "results/runs"
BASELINE = "hopper_baseline"
BASELINE_SEEDS = [0, 1, 2, 3, 4]
SWEEP_SEEDS = [0, 1, 2]


@dataclass
class Variant:
    name: str
    label: str  # how the variant is called in figures and tables
    overrides: dict = field(default_factory=dict)
    seeds: list[int] = field(default_factory=lambda: list(SWEEP_SEEDS))

    def run_dir(self, seed: int) -> str:
        return f"{RUNS_DIR}/{self.name}/seed_{seed}"


baseline = Variant(BASELINE, "PPO (default)", {}, BASELINE_SEEDS)

STUDIES: dict[str, list[Variant]] = {
    # Main result: default hyperparameters, five seeds.
    "baseline": [baseline],
    # Hyperparameter sensitivity 1: initial learning rate (default 3e-4).
    "learning_rate": [
        Variant("hopper_lr_3e-05", "3e-5", {"learning_rate": 3e-5}),
        Variant("hopper_lr_1e-04", "1e-4", {"learning_rate": 1e-4}),
        Variant("hopper_lr_1e-03", "1e-3", {"learning_rate": 1e-3}),
        Variant("hopper_lr_3e-03", "3e-3", {"learning_rate": 3e-3}),
    ],
    # Hyperparameter sensitivity 2: PPO clipping range epsilon (default 0.2).
    "clip_range": [
        Variant("hopper_clip_0.05", "0.05", {"clip_range": 0.05}),
        Variant("hopper_clip_0.5", "0.5", {"clip_range": 0.5}),
    ],
    # Ablation: observation and reward normalisation switched off.
    "normalization": [
        Variant(
            "hopper_no_norm",
            "no normalisation",
            {"normalize_obs": False, "normalize_reward": False},
        ),
    ],
    # Scalability: identical hyperparameters on two larger MuJoCo robots.
    "other_envs": [
        Variant("walker2d_baseline", "Walker2d-v4", {"env_id": "Walker2d-v4"}),
        Variant("halfcheetah_baseline", "HalfCheetah-v4", {"env_id": "HalfCheetah-v4"}),
    ],
}

# For sweep plots the default value is taken from the baseline runs.
SWEEP_DEFAULT_LABEL = {"learning_rate": "3e-4 (default)", "clip_range": "0.2 (default)"}


def all_variants(studies: list[str] | None = None) -> list[Variant]:
    names = studies or list(STUDIES)
    return [variant for name in names for variant in STUDIES[name]]
