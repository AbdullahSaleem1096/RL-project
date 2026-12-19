"""Record a trained agent: an animated GIF and a film strip for the report.

    python -m experiments.render_agent --model results/runs/hopper_baseline/seed_0/model.pt

Writes ``results/figures/agent.gif`` and ``results/figures/agent_filmstrip.png``.
"""

from __future__ import annotations

import argparse
import os

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ppo_mujoco.envs import make_env
from ppo_mujoco.evaluate import TrainedPolicy, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=400, help="steps to record")
    parser.add_argument("--strip-frames", type=int, default=8)
    parser.add_argument("--strip-steps", type=int, default=120, help="steps covered by the strip")
    parser.add_argument("--out-dir", default="results/figures")
    parser.add_argument("--name", default="agent")
    args = parser.parse_args()

    torch.set_num_threads(1)
    agent, normalizer, cfg = load_checkpoint(args.model)
    # The "track" camera follows the robot, so it stays in frame while it moves.
    env = make_env(
        cfg.env_id, render_mode="rgb_array", width=480, height=360, camera_name="track"
    )
    policy = TrainedPolicy(agent, normalizer, env.action_space)

    obs, _ = env.reset(seed=args.seed)
    frames, total, steps = [env.render()], 0.0, 0
    for _ in range(args.max_steps):
        action = policy(obs[None].astype(np.float32))[0]
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        frames.append(env.render())
        if terminated or truncated:
            break
    x_position = float(env.unwrapped.data.qpos[0])
    dt = env.unwrapped.dt
    env.close()
    print(f"recorded {steps} steps ({steps * dt:.1f} s simulated), return {total:.1f}, "
          f"distance {x_position:.2f} m")

    os.makedirs(args.out_dir, exist_ok=True)
    gif_path = os.path.join(args.out_dir, f"{args.name}.gif")
    # Every second frame at 62.5 fps simulated -> about real time.
    imageio.mimsave(gif_path, frames[::2], duration=2 * dt, loop=0)
    print("wrote", gif_path)

    picks = np.linspace(0, min(args.strip_steps, len(frames) - 1), args.strip_frames).astype(int)
    fig, axes = plt.subplots(1, len(picks), figsize=(2.0 * len(picks), 2.0))
    for ax, i in zip(axes, picks):
        ax.imshow(frames[i][:, 90:390])
        ax.set_title(f"t = {i * dt:.2f} s", fontsize=9)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02)
    strip_path = os.path.join(args.out_dir, f"{args.name}_filmstrip.png")
    fig.savefig(strip_path, dpi=200, bbox_inches="tight")
    print("wrote", strip_path)


if __name__ == "__main__":
    main()
