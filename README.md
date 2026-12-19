# Solving MuJoCo Hopper-v4 with Proximal Policy Optimization

Reinforcement Learning semester project. A PPO agent, implemented from scratch
in PyTorch, learns to make the one-legged `Hopper-v4` robot from Gymnasium hop
forward. The repository contains the algorithm, every experiment behind the
report (convergence, random baseline, hyperparameter sensitivity, robustness,
scalability to other robots) and the scripts that turn the logs into the
figures, tables and PDF.

## Repository layout

```
ppo_mujoco/              the algorithm (under 800 lines)
  config.py              all hyperparameters (PPOConfig)
  agent.py               actor-critic network, GAE, clipped-surrogate update
  normalize.py           running observation / reward normalisation
  envs.py                environment factory, physics perturbations, vector env
  train.py               training loop and logging
  evaluate.py            evaluation of trained agents and of random actions
experiments/
  definitions.py         list of every experiment (variants, seeds)
  run_all.py             trains all variants in parallel (resumable)
  random_baseline.py     benchmark: uniformly random actions
  robustness.py          trained agents under changed gravity/mass/friction/noise
  make_figures.py        figures, tables and results/summary.json
  render_agent.py        GIF and film strip of a trained agent
report/
  report.md              report source
  build_report.py        report.md -> report.pdf
  report.pdf             the submitted report
results/
  runs/<variant>/seed_<k>/   raw logs and model of every training run
  figures/, tables/          generated figures and tables
  summary.json               aggregated statistics quoted in the report
```

## Setup

Python 3.10 or newer. No GPU is needed (the networks are small; everything in
the report was trained on a 4-core laptop CPU).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Quick start

Train one agent (1M steps; about 15 minutes alone on a laptop core, 27 minutes
when seven runs share the CPU):

```bash
python -m ppo_mujoco.train --env-id Hopper-v4 --seed 0 --run-dir results/runs/my_run/seed_0
```

Every hyperparameter in `ppo_mujoco/config.py` is a command line flag, e.g.
`--learning-rate 1e-3 --clip-range 0.1 --total-timesteps 300000`.

Evaluate it, compare with random actions, and watch it:

```bash
python -m ppo_mujoco.evaluate --model results/runs/my_run/seed_0/model.pt --episodes 30
python -m ppo_mujoco.evaluate --random --env-id Hopper-v4 --episodes 100
python -m experiments.render_agent --model results/runs/my_run/seed_0/model.pt
```

Test the same agent in a changed environment (no retraining):

```bash
python -m ppo_mujoco.evaluate --model <model.pt> --gravity-scale 1.25
python -m ppo_mujoco.evaluate --model <model.pt> --mass-scale 1.5 --action-noise-std 0.2
```

## Reproducing the report

Run the four steps below from the repository root. The trained models and logs
are already in `results/runs`, so steps 2-4 can be run without step 1.

```bash
# 1. Train all 32 runs (2 h 13 min with 7 workers on a 4-core/8-thread laptop).
#    Finished runs are skipped, so the command can be interrupted and restarted.
python -m experiments.run_all --workers 7

# 2. Benchmarks and robustness evaluation (a few minutes each)
python -m experiments.random_baseline
python -m experiments.robustness

# 3. Figures, tables, summary.json, film strip
python -m experiments.make_figures
python -m experiments.render_agent --model results/runs/hopper_baseline/seed_0/model.pt

# 4. PDF report (needs Microsoft Edge or Google Chrome for the HTML -> PDF step)
python report/build_report.py
```

| Study (`--studies` name) | Variants | Seeds | Purpose |
|---|---|---|---|
| `baseline` | default hyperparameters | 0-4 | convergence, reward maximisation |
| `learning_rate` | 3e-5, 1e-4, (3e-4), 1e-3, 3e-3 | 0-2 | hyperparameter sensitivity |
| `clip_range` | 0.05, (0.2), 0.5 | 0-2 | hyperparameter sensitivity |
| `normalization` | observation + reward normalisation off | 0-2 | ablation |
| `other_envs` | Walker2d-v4, HalfCheetah-v4 | 0-2 | scalability |

A single study can be trained with, for example,
`python -m experiments.run_all --studies baseline learning_rate`.

Seeds make runs repeatable on one machine with the same library versions;
across machines or versions small floating-point differences grow over a
million steps, so expect the same conclusions but not bit-identical curves.

## Output of a training run

| File | Content |
|---|---|
| `config.json` | hyperparameters of the run |
| `progress.csv` | one row per policy update: training return, losses, entropy, KL, clip fraction, explained variance |
| `episodes.csv` | every training episode: time step, return, length |
| `eval.csv` | evaluation of the deterministic policy every 40,960 steps (10 episodes) |
| `model.pt` | network weights and normalisation statistics |
| `final_eval.json` | 30-episode evaluation of the final policy |
