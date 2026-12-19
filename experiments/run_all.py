"""Train every variant defined in ``definitions.py``.

Runs are independent single-threaded processes, executed ``--workers`` at a
time. A run that already has a ``final_eval.json`` is skipped, so the script
can be interrupted and restarted without losing finished work.

Examples::

    python -m experiments.run_all                      # everything
    python -m experiments.run_all --studies baseline   # only the main result
    python -m experiments.run_all --workers 2 --total-timesteps 200000
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from .definitions import STUDIES, all_variants


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def run_one(job: tuple[str, int, dict, str]) -> tuple[str, int, int, float]:
    name, seed, overrides, run_dir = job
    os.makedirs(run_dir, exist_ok=True)
    command = [sys.executable, "-W", "ignore", "-m", "ppo_mujoco.train"]
    command += ["--seed", str(seed), "--run-dir", run_dir]
    for key, value in overrides.items():
        command += [_flag(key), str(value)]
    start = time.time()
    with open(os.path.join(run_dir, "log.txt"), "w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    return name, seed, code, time.time() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--studies", nargs="+", choices=list(STUDIES), help="default: all")
    parser.add_argument("--workers", type=int, default=4, help="parallel training processes")
    parser.add_argument("--total-timesteps", type=int, help="override the training length")
    args = parser.parse_args()

    jobs = []
    for variant in all_variants(args.studies):
        for seed in variant.seeds:
            run_dir = variant.run_dir(seed)
            if os.path.exists(os.path.join(run_dir, "final_eval.json")):
                continue
            overrides = dict(variant.overrides)
            if args.total_timesteps:
                overrides["total_timesteps"] = args.total_timesteps
            jobs.append((variant.name, seed, overrides, run_dir))

    print(f"{len(jobs)} runs to train with {args.workers} workers", flush=True)
    start = time.time()
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for done, (name, seed, code, seconds) in enumerate(pool.map(run_one, jobs), start=1):
            status = "ok" if code == 0 else f"FAILED (exit code {code})"
            failed += code != 0
            print(
                f"[{done}/{len(jobs)}] {name} seed {seed}: {status} in {seconds / 60:.1f} min "
                f"(elapsed {(time.time() - start) / 60:.1f} min)",
                flush=True,
            )
    print(f"all done in {(time.time() - start) / 60:.1f} min, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
