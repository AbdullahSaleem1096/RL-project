"""Turn the raw training logs into the figures and tables of the report.

Reads ``results/runs``, ``results/random_baseline.json`` and
``results/robustness.csv``; writes ``results/figures/*.png``,
``results/tables/*.md`` and ``results/summary.json``::

    python -m experiments.make_figures

Conventions used everywhere:

* "eval return" is the mean undiscounted return of the deterministic policy
  (action = mean of the Gaussian) over complete evaluation episodes.
* "+/-" and shaded bands are one sample standard deviation across
  independently trained seeds, unless stated otherwise.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .definitions import STUDIES, SWEEP_DEFAULT_LABEL, SWEEP_SEEDS, Variant, baseline

FIG_DIR = "results/figures"
TABLE_DIR = "results/tables"
TRAIN_BIN = 20_480  # time steps per point of the training-return curves

# Scores reported by other implementations after 1M steps (see report for sources).
CLEANRL_PPO_V4 = {"Hopper-v4": 2382.86, "Walker2d-v4": 2287.95, "HalfCheetah-v4": 1442.64}
SB3_ZOO_PPO_V3 = {"Hopper-v4": 2410.4, "Walker2d-v4": 3478.8, "HalfCheetah-v4": 5819.1}

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@dataclass
class Run:
    seed: int
    progress: pd.DataFrame
    evals: pd.DataFrame
    episodes: pd.DataFrame
    final: dict


def load_runs(variant: Variant, seeds: list[int] | None = None) -> list[Run]:
    """Load every finished run of a variant (unfinished seeds are skipped)."""
    runs = []
    for seed in seeds or variant.seeds:
        run_dir = variant.run_dir(seed)
        final_path = os.path.join(run_dir, "final_eval.json")
        if not os.path.exists(final_path):
            continue
        with open(final_path) as f:
            final = json.load(f)
        runs.append(
            Run(
                seed,
                pd.read_csv(os.path.join(run_dir, "progress.csv")),
                pd.read_csv(os.path.join(run_dir, "eval.csv")),
                pd.read_csv(os.path.join(run_dir, "episodes.csv")),
                final,
            )
        )
    return runs


def eval_matrix(runs: list[Run], column: str = "return_mean") -> tuple[np.ndarray, np.ndarray]:
    """(time steps, array [seed, checkpoint]) of the periodic evaluations."""
    return runs[0].evals["timesteps"].to_numpy(), np.stack(
        [run.evals[column].to_numpy() for run in runs]
    )


def train_matrix(runs: list[Run]) -> tuple[np.ndarray, np.ndarray]:
    """Training returns averaged over bins of TRAIN_BIN time steps, per seed."""
    total = int(runs[0].progress["timesteps"].iloc[-1])
    edges = np.arange(0, total + TRAIN_BIN, TRAIN_BIN)
    curves = []
    for run in runs:
        bins = pd.cut(run.episodes["timesteps"], edges, labels=False)
        binned = run.episodes.groupby(bins)["return"].mean()
        curves.append(binned.reindex(range(len(edges) - 1)).interpolate().bfill().to_numpy())
    return edges[1:], np.stack(curves)


def spread(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Sample standard deviation across seeds (zero if there is one seed)."""
    return values.std(axis=axis, ddof=1) if values.shape[axis] > 1 else np.zeros_like(values.mean(axis=axis))


def steps_to_reach(run: Run, threshold: float) -> float:
    """First evaluation checkpoint with eval return >= threshold (NaN if never)."""
    reached = run.evals[run.evals["return_mean"] >= threshold]
    return float(reached["timesteps"].iloc[0]) if len(reached) else float("nan")


def full_length_episodes(run: Run) -> int:
    """Final-evaluation episodes that lasted until the 1000-step time limit."""
    return int(np.sum(np.array(run.final["final_eval_lengths"]) >= 1000))


def mean_speed(run: Run) -> float:
    """Average forward speed in the final evaluation, in m/s.

    For Hopper and Walker2d every step pays 1 + forward velocity (minus a
    control cost below 0.003), so speed = reward per step - 1.
    """
    returns = np.sum(run.final["final_eval_returns"])
    return float(returns / np.sum(run.final["final_eval_lengths"]) - 1.0)


def summarize(runs: list[Run], thresholds: tuple[float, ...] = (1000.0, 2000.0, 3000.0)) -> dict:
    finals = np.array([run.final["final_eval_return_mean"] for run in runs])
    lengths = np.array([run.final["final_eval_length_mean"] for run in runs])
    # Average of all periodic evaluations after step 0: rewards fast learners.
    training_avg = np.array([run.evals["return_mean"].iloc[1:].mean() for run in runs])
    best = np.array([run.evals["return_mean"].max() for run in runs])
    train_final = np.array([run.final["final_train_return_100"] for run in runs])
    summary = {
        # Return of the last 100 training episodes (stochastic policy): the
        # metric most other implementations report.
        "final_train_return_100_mean": float(train_final.mean()),
        "final_train_return_100_std": float(spread(train_final)),
        "final_full_length_episodes_per_seed": [full_length_episodes(run) for run in runs],
        "final_speed_per_seed": [
            round(mean_speed(run), 3) if run.final["env_id"] != "HalfCheetah-v4" else None
            for run in runs
        ],
        "n_seeds": len(runs),
        "seeds": [run.seed for run in runs],
        "final_return_per_seed": finals.tolist(),
        "final_return_mean": float(finals.mean()),
        "final_return_std": float(spread(finals)),
        "final_return_min": float(finals.min()),
        "final_return_max": float(finals.max()),
        "final_within_seed_std_mean": float(
            np.mean([run.final["final_eval_return_std"] for run in runs])
        ),
        "final_length_mean": float(lengths.mean()),
        "training_avg_return_mean": float(training_avg.mean()),
        "training_avg_return_std": float(spread(training_avg)),
        "best_checkpoint_return_per_seed": best.tolist(),
        "train_time_min_mean": float(np.mean([run.final["train_time_s"] for run in runs]) / 60),
        # Stability: std of the evaluation return between checkpoints of the
        # same run during the second half of training, averaged over seeds.
        "late_checkpoint_std": float(
            np.mean(
                [
                    run.evals[run.evals["timesteps"] >= 0.5 * run.evals["timesteps"].iloc[-1]][
                        "return_mean"
                    ].std(ddof=1)
                    for run in runs
                ]
            )
        ),
        # Diagnostics averaged over all updates and seeds.
        "mean_approx_kl": float(np.mean([run.progress["approx_kl"].mean() for run in runs])),
        "mean_clip_fraction": float(np.mean([run.progress["clip_fraction"].mean() for run in runs])),
        "mean_explained_variance": float(
            np.mean([run.progress["explained_variance"].mean() for run in runs])
        ),
        "median_value_loss": float(np.median([run.progress["value_loss"].median() for run in runs])),
        "final_action_std_per_seed": [
            round(float(run.progress["action_std"].iloc[-1]), 3) for run in runs
        ],
        "steps_to_reach": {},
    }
    for threshold in thresholds:
        steps = np.array([steps_to_reach(run, threshold) for run in runs])
        summary["steps_to_reach"][str(int(threshold))] = {
            "per_seed": [None if np.isnan(s) else int(s) for s in steps],
            "n_reached": int(np.sum(~np.isnan(steps))),
            "median_of_reached": None if np.all(np.isnan(steps)) else float(np.nanmedian(steps)),
        }
    return summary


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def plot_band(ax, x, matrix, color, label=None, seeds_alpha=0.0, lw=1.8, log=False, limits=None):
    """Mean line with a +/- one standard deviation band across seeds.

    ``log=True`` averages in log space (geometric mean), which is the right
    summary for a quantity shown on a logarithmic axis. ``limits`` clips the
    band to the range the quantity can actually take.
    """
    if seeds_alpha:
        for row in matrix:
            ax.plot(x, row, color=color, alpha=seeds_alpha, lw=0.8)
    if log:
        logs = np.log10(matrix)
        mean, low, high = (10 ** v for v in (logs.mean(axis=0), logs.mean(axis=0) - spread(logs),
                                             logs.mean(axis=0) + spread(logs)))
    else:
        mean, std = matrix.mean(axis=0), spread(matrix)
        low, high = mean - std, mean + std
    if limits is not None:
        low, high = np.clip(low, *limits), np.clip(high, *limits)
    ax.plot(x, mean, color=color, lw=lw, label=label)
    ax.fill_between(x, low, high, color=color, alpha=0.18, lw=0)


def millions(ax):
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    ax.set_xlabel("environment time steps")


def save(fig, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)
    print("wrote", os.path.join(FIG_DIR, name))


def write_table(name: str, header: list[str], rows: list[list[str]]) -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    with open(os.path.join(TABLE_DIR, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote", os.path.join(TABLE_DIR, name))


def pm(mean: float, std: float) -> str:
    return f"{mean:.0f} ± {std:.0f}"


def fmt_steps(entry: dict, n: int) -> str:
    """'median steps (seeds that got there / seeds)', e.g. '205k (3/3)'."""
    if entry["n_reached"] == 0:
        return f"never (0/{n})"
    return f"{entry['median_of_reached'] / 1e3:.0f}k ({entry['n_reached']}/{n})"


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def fig_learning_curve(runs: list[Run], random: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    x_train, train = train_matrix(runs)
    x_eval, evals = eval_matrix(runs)
    _, lengths = eval_matrix(runs, "length_mean")
    n = len(runs)

    plot_band(axes[0], x_train, train, COLORS[0], f"PPO, mean of {n} seeds", seeds_alpha=0.35)
    axes[0].set_title("(a) Training return (stochastic policy)")
    plot_band(axes[1], x_eval, evals, COLORS[0], f"PPO, mean of {n} seeds", seeds_alpha=0.35)
    axes[1].set_title("(b) Evaluation return (deterministic policy)")
    for ax in axes[:2]:
        ax.axhline(random["return_mean"], color=COLORS[1], ls="--", lw=1.3, label="random actions")
        ax.set_ylabel("episodic return")
        ax.legend(loc="upper left")
    plot_band(axes[2], x_eval, lengths, COLORS[2], f"PPO, mean of {n} seeds", seeds_alpha=0.35,
              limits=(0, 1000))
    axes[2].axhline(random["length_mean"], color=COLORS[1], ls="--", lw=1.3, label="random actions")
    axes[2].axhline(1000, color="grey", ls=":", lw=1.0, label="time limit (1000 steps)")
    axes[2].set_title("(c) Evaluation episode length")
    axes[2].set_ylabel("steps before falling")
    axes[2].set_ylim(0, 1300)
    axes[2].legend(loc="upper left", ncols=2, fontsize=8.5)
    for ax in axes:
        millions(ax)
    save(fig, "learning_curve.png")


def fig_diagnostics(runs: list[Run]) -> None:
    panels = [
        ("value_loss", "Value loss (normalised returns)", True),
        ("policy_loss", "Policy (clipped surrogate) loss", False),
        ("entropy", "Policy entropy (nats)", False),
        ("approx_kl", "Approximate KL(old || new)", False),
        ("clip_fraction", "Fraction of clipped samples", False),
        ("explained_variance", "Explained variance of the critic", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6))
    x = runs[0].progress["timesteps"].to_numpy()
    for ax, (column, title, log) in zip(axes.ravel(), panels):
        matrix = np.stack(
            [run.progress[column].rolling(5, min_periods=1).mean().to_numpy() for run in runs]
        )
        plot_band(ax, x, matrix, COLORS[0], seeds_alpha=0.3, log=log)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        if column == "explained_variance":
            ax.set_ylim(-0.1, 1.05)
        millions(ax)
    fig.tight_layout()
    save(fig, "training_diagnostics.png")


def fig_sweep(study: str, values: list[float], variants: list[tuple[str, list[Run]]], xlabel: str,
              random: dict, filename: str, log_x: bool = True) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.45, 1]})
    for i, (label, runs) in enumerate(variants):
        x, matrix = eval_matrix(runs)
        plot_band(axes[0], x, matrix, COLORS[i], label)
    axes[0].axhline(random["return_mean"], color="grey", ls="--", lw=1.0, label="random actions")
    axes[0].set_ylabel("evaluation return")
    axes[0].set_title(f"(a) Learning curves (mean ± std of {len(variants[0][1])} seeds)")
    axes[0].legend(title=xlabel, loc="upper left", fontsize=8.5)
    millions(axes[0])

    finals = [np.array([r.final["final_eval_return_mean"] for r in runs]) for _, runs in variants]
    means = np.array([f.mean() for f in finals])
    stds = np.array([spread(f) for f in finals])
    axes[1].errorbar(values, means, yerr=stds, color="black", marker="o", capsize=4, lw=1.5, zorder=3)
    for i, (value, f) in enumerate(zip(values, finals)):
        axes[1].scatter([value] * len(f), f, color=COLORS[i], s=28, alpha=0.8, zorder=4)
    if log_x:
        axes[1].set_xscale("log")
    axes[1].set_xticks(values)
    axes[1].set_xticklabels([f"{v:g}" for v in values])
    axes[1].minorticks_off()
    axes[1].set_xlabel(xlabel)
    axes[1].set_ylabel("final evaluation return")
    axes[1].set_title("(b) Return after training (dots: seeds)")
    axes[1].set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, filename)


def fig_ablation(base: list[Run], ablated: list[Run], random: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x, matrix = eval_matrix(base)
    plot_band(ax, x, matrix, COLORS[0], "with observation + reward normalisation", seeds_alpha=0.3)
    x, matrix = eval_matrix(ablated)
    plot_band(ax, x, matrix, COLORS[1], "without normalisation", seeds_alpha=0.3)
    ax.axhline(random["return_mean"], color="grey", ls="--", lw=1.0, label="random actions")
    ax.set_ylabel("evaluation return")
    ax.legend(loc="upper left", fontsize=8.5)
    millions(ax)
    save(fig, "normalization_ablation.png")


FACTOR_LABELS = {
    "gravity_scale": ("Gravity (x nominal 9.81 m/s²)", 1.0),
    "mass_scale": ("Body mass (x nominal)", 1.0),
    "friction_scale": ("Ground friction (x nominal)", 1.0),
    "obs_noise_std": ("Observation noise std (x feature std)", 0.0),
    "action_noise_std": ("Action noise std (torque range is [-1, 1])", 0.0),
}


def robustness_stats(data: pd.DataFrame) -> pd.DataFrame:
    """Mean over episodes per model, then mean and std across models."""
    per_model = data.groupby(["factor", "value", "model_seed"])[["return", "length"]].mean()
    grouped = per_model.groupby(["factor", "value"])
    stats = grouped.mean()
    stats["return_std"] = grouped["return"].std(ddof=1)
    stats["return_min_model"] = grouped["return"].min()
    return stats.reset_index()


def fig_robustness(data: pd.DataFrame, random: dict) -> None:
    per_model = data.groupby(["factor", "value", "model_seed"])["return"].mean().reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    for ax, (factor, (label, nominal)) in zip(axes.ravel(), FACTOR_LABELS.items()):
        sub = per_model[per_model["factor"] == factor]
        pivot = sub.pivot(index="model_seed", columns="value", values="return")
        x = pivot.columns.to_numpy()
        plot_band(ax, x, pivot.to_numpy(), COLORS[0], "mean of trained agents", seeds_alpha=0.35)
        ax.plot(x, pivot.to_numpy().mean(axis=0), "o", color=COLORS[0], ms=4)
        ax.axvline(nominal, color="grey", ls=":", lw=1.0, label="training condition")
        ax.axhline(random["return_mean"], color=COLORS[1], ls="--", lw=1.2, label="random actions")
        ax.set_xlabel(label)
        ax.set_ylabel("evaluation return")
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    axes[1, 2].legend(
        handles + [plt.Line2D([], [], color=COLORS[0], alpha=0.35, lw=0.8)],
        labels + ["individual agents (training seeds)"],
        loc="center",
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, "robustness.png")


def fig_other_envs(env_runs: dict[str, list[Run]], random_all: dict) -> None:
    fig, axes = plt.subplots(1, len(env_runs), figsize=(4.7 * len(env_runs), 3.9))
    for ax, (env_id, runs) in zip(np.atleast_1d(axes), env_runs.items()):
        x, matrix = eval_matrix(runs)
        plot_band(ax, x, matrix, COLORS[0], f"our PPO ({len(runs)} seeds)", seeds_alpha=0.35)
        ax.axhline(random_all[env_id]["return_mean"], color=COLORS[1], ls="--", lw=1.2,
                   label="random actions")
        ax.axhline(CLEANRL_PPO_V4[env_id], color=COLORS[2], ls=":", lw=1.4,
                   label="CleanRL PPO at 1M steps (reported)")
        ax.set_title(env_id)
        ax.set_ylabel("evaluation return")
        millions(ax)
    np.atleast_1d(axes)[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "other_envs.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    with open("results/random_baseline.json") as f:
        random_all = json.load(f)
    random = random_all["Hopper-v4"]
    summary: dict = {"random_baseline": random_all, "variants": {}}

    # --- Baseline -------------------------------------------------------------
    base_runs = load_runs(baseline)
    if not base_runs:
        raise SystemExit("no finished baseline runs found in results/runs")
    base = summarize(base_runs)
    summary["variants"][baseline.name] = base
    fig_learning_curve(base_runs, random)
    fig_diagnostics(base_runs)

    # Stability of the evaluation return over the last 20 % of training.
    x_eval, evals = eval_matrix(base_runs)
    tail = evals[:, x_eval >= 0.8 * x_eval[-1]]
    summary["baseline_last_20pct"] = {
        "mean": float(tail.mean()),
        "std_over_checkpoints_per_seed": tail.std(axis=1).tolist(),
        "min_per_seed": tail.min(axis=1).tolist(),
    }
    checkpoints = {int(t): (float(evals[:, i].mean()), float(spread(evals[:, i])))
                   for i, t in enumerate(x_eval)}
    summary["baseline_eval_curve"] = {str(t): v for t, v in checkpoints.items()}

    n_final = len(base_runs[0].final["final_eval_returns"])
    rows = [["Random actions (100 episodes)", f"{random['return_mean']:.1f} ± {random['return_std']:.1f}",
             f"{random['length_mean']:.0f}", "0", "-"]]
    for run in base_runs:
        rows.append([f"PPO, seed {run.seed}",
                     f"{run.final['final_eval_return_mean']:.0f} ± {run.final['final_eval_return_std']:.0f}",
                     f"{run.final['final_eval_length_mean']:.0f}",
                     f"{full_length_episodes(run)} / {n_final}",
                     f"{mean_speed(run):.2f}"])
    rows.append([f"**PPO, mean of {base['n_seeds']} seeds**",
                 f"**{pm(base['final_return_mean'], base['final_return_std'])}**",
                 f"**{base['final_length_mean']:.0f}**",
                 f"**{sum(base['final_full_length_episodes_per_seed'])} / {n_final * base['n_seeds']}**",
                 f"**{np.mean(base['final_speed_per_seed']):.2f}**"])
    write_table("main_results.md",
                ["Policy", "Return", "Episode length (steps)", "Episodes reaching the time limit",
                 "Forward speed (m/s)"], rows)

    picks = [t for t in x_eval if t in (0, 102400, 204800, 307200, 409600, 512000, 614400, 716800, 819200, 921600)]
    picks.append(x_eval[-1])
    write_table("convergence.md", ["Time steps", "Evaluation return (mean ± std over seeds)", "% of final"],
                [[f"{int(t):,}", pm(*checkpoints[int(t)]),
                  f"{100 * checkpoints[int(t)][0] / checkpoints[int(x_eval[-1])][0]:.0f} %"] for t in picks])

    # --- Hyperparameter sweeps --------------------------------------------------
    base_sweep_runs = load_runs(baseline, SWEEP_SEEDS)
    sweep_specs = {
        "learning_rate": ("learning_rate", 3e-4, "initial learning rate", "lr_sensitivity.png", True),
        "clip_range": ("clip_range", 0.2, "clip range ε", "clip_sensitivity.png", True),
    }
    for study, (param, default, xlabel, filename, log_x) in sweep_specs.items():
        entries = [(default, SWEEP_DEFAULT_LABEL[study], base_sweep_runs)]
        for variant in STUDIES[study]:
            runs = load_runs(variant)
            if runs:
                entries.append((variant.overrides[param], variant.label, runs))
                summary["variants"][variant.name] = summarize(runs)
        if len(entries) == 1:
            continue
        entries.sort(key=lambda e: e[0])
        fig_sweep(study, [e[0] for e in entries], [(e[1], e[2]) for e in entries], xlabel,
                  random, filename, log_x)
        rows = []
        for value, label, runs in entries:
            s = summarize(runs)
            rows.append([label, pm(s["final_return_mean"], s["final_return_std"]),
                         ", ".join(f"{v:.0f}" for v in s["final_return_per_seed"]),
                         pm(s["training_avg_return_mean"], s["training_avg_return_std"]),
                         fmt_steps(s["steps_to_reach"]["1000"], s["n_seeds"]),
                         fmt_steps(s["steps_to_reach"]["2000"], s["n_seeds"]),
                         f"{s['mean_approx_kl']:.4f}", f"{100 * s['mean_clip_fraction']:.0f} %"])
        write_table(f"{study}.md",
                    [xlabel.capitalize(), "Final return", "Per seed", "Average return during training",
                     "Steps to reach 1000 (seeds)", "Steps to reach 2000 (seeds)",
                     "Mean KL per update", "Samples clipped"], rows)
    summary["variants"][baseline.name + "_seeds_0_2"] = summarize(base_sweep_runs)

    # --- Normalisation ablation -------------------------------------------------
    ablated = load_runs(STUDIES["normalization"][0])
    if ablated:
        s = summarize(ablated)
        summary["variants"][STUDIES["normalization"][0].name] = s
        fig_ablation(base_sweep_runs, ablated, random)
        b = summarize(base_sweep_runs)
        write_table("normalization.md",
                    ["Variant", "Final return", "Per seed", "Average return during training",
                     "Steps to reach 2000 (seeds)", "Late fluctuation", "Median value loss",
                     "Explained variance"],
                    [[name, pm(v["final_return_mean"], v["final_return_std"]),
                      ", ".join(f"{x:.0f}" for x in v["final_return_per_seed"]),
                      pm(v["training_avg_return_mean"], v["training_avg_return_std"]),
                      fmt_steps(v["steps_to_reach"]["2000"], v["n_seeds"]),
                      f"{v['late_checkpoint_std']:.0f}",
                      f"{v['median_value_loss']:.2g}", f"{v['mean_explained_variance']:.2f}"]
                     for name, v in (("With normalisation (default)", b), ("Without normalisation", s))])

    # --- Robustness -------------------------------------------------------------
    if os.path.exists("results/robustness.csv"):
        data = pd.read_csv("results/robustness.csv")
        fig_robustness(data, random)
        stats = robustness_stats(data)
        rows, robustness_summary = [], {}
        for factor, (label, nominal) in FACTOR_LABELS.items():
            sub = stats[stats["factor"] == factor]
            reference = float(sub[sub["value"] == nominal]["return"].iloc[0])
            for _, r in sub.iterrows():
                rows.append([label if r["value"] == sub["value"].iloc[0] else "",
                             f"{r['value']:g}" + (" (training)" if r["value"] == nominal else ""),
                             pm(r["return"], r["return_std"]),
                             f"{100 * r['return'] / reference:.0f} %", f"{r['length']:.0f}"])
                robustness_summary[f"{factor}={r['value']:g}"] = {
                    "return_mean": float(r["return"]), "return_std": float(r["return_std"]),
                    "pct_of_nominal": float(100 * r["return"] / reference), "length_mean": float(r["length"])}
        summary["robustness"] = robustness_summary
        write_table("robustness.md",
                    ["Perturbation", "Value", "Return (mean ± std over agents)", "% of nominal",
                     "Episode length"], rows)

    # --- Other environments -----------------------------------------------------
    env_runs = {"Hopper-v4": base_sweep_runs}
    for variant in STUDIES["other_envs"]:
        runs = load_runs(variant)
        if runs:
            env_runs[variant.overrides["env_id"]] = runs
            summary["variants"][variant.name] = summarize(runs)
    if len(env_runs) > 1:
        fig_other_envs(env_runs, random_all)
        rows = []
        for env_id, runs in env_runs.items():
            s = summarize(runs)
            rows.append([env_id, f"{random_all[env_id]['return_mean']:.0f}",
                         pm(s["final_return_mean"], s["final_return_std"]),
                         ", ".join(f"{v:.0f}" for v in s["final_return_per_seed"]),
                         f"{CLEANRL_PPO_V4[env_id]:.0f}", f"{SB3_ZOO_PPO_V3[env_id]:.0f}"])
        write_table("other_envs.md",
                    ["Environment", "Random", "Our PPO (3 seeds)", "Per seed",
                     "CleanRL PPO (v4, reported)", "SB3 Zoo PPO (v3, tuned, reported)"], rows)

    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote results/summary.json")


if __name__ == "__main__":
    main()
