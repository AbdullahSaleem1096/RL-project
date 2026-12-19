"""Environment construction, physics perturbations and a minimal vector env."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def make_env(
    env_id: str,
    gravity_scale: float = 1.0,
    mass_scale: float = 1.0,
    friction_scale: float = 1.0,
    render_mode: str | None = None,
    **env_kwargs,
) -> gym.Env:
    """Create a MuJoCo environment, optionally with modified physics.

    The three scale factors multiply the nominal simulator parameters and are
    used by the robustness study to test a trained policy on dynamics it has
    never seen:

    * ``gravity_scale``  - gravitational acceleration
    * ``mass_scale``     - mass (and inertia) of every body of the robot
    * ``friction_scale`` - sliding friction coefficient of every geom
    """
    env = gym.make(env_id, disable_env_checker=True, render_mode=render_mode, **env_kwargs)
    model = env.unwrapped.model
    if gravity_scale != 1.0:
        model.opt.gravity[:] = model.opt.gravity * gravity_scale
    if mass_scale != 1.0:
        model.body_mass[:] = model.body_mass * mass_scale
        model.body_inertia[:] = model.body_inertia * mass_scale
    if friction_scale != 1.0:
        model.geom_friction[:, 0] = model.geom_friction[:, 0] * friction_scale
    return env


class SyncVecEnv:
    """Steps several environments one after another in the current process.

    Finished episodes are reset automatically. For every finished episode the
    last observation *before* the reset is kept in ``final_obs`` so that the
    learner can bootstrap from it when the episode ended because of the time
    limit rather than because the robot fell.
    """

    def __init__(self, envs: list[gym.Env]):
        self.envs = envs
        self.num_envs = len(envs)
        self.observation_space = envs[0].observation_space
        self.action_space = envs[0].action_space
        self.obs_dim = int(np.prod(self.observation_space.shape))
        self.act_dim = int(np.prod(self.action_space.shape))
        self._ep_return = np.zeros(self.num_envs)
        self._ep_length = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self, seed: int) -> np.ndarray:
        obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            obs[i], _ = env.reset(seed=seed + i)
        self._ep_return[:] = 0.0
        self._ep_length[:] = 0
        return obs

    def step(self, actions: np.ndarray):
        """Returns (obs, reward, terminated, truncated, final_obs, episodes).

        ``episodes`` is a list of ``(return, length)`` for episodes that ended
        during this call.
        """
        obs = np.zeros((self.num_envs, self.obs_dim), dtype=np.float32)
        final_obs = np.zeros_like(obs)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminated = np.zeros(self.num_envs, dtype=bool)
        truncated = np.zeros(self.num_envs, dtype=bool)
        episodes: list[tuple[float, int]] = []

        for i, env in enumerate(self.envs):
            o, r, term, trunc, _ = env.step(actions[i])
            self._ep_return[i] += r
            self._ep_length[i] += 1
            rewards[i], terminated[i], truncated[i] = r, term, trunc
            if term or trunc:
                final_obs[i] = o
                episodes.append((float(self._ep_return[i]), int(self._ep_length[i])))
                self._ep_return[i] = 0.0
                self._ep_length[i] = 0
                o, _ = env.reset()
            obs[i] = o
        return obs, rewards, terminated, truncated, final_obs, episodes

    def close(self) -> None:
        for env in self.envs:
            env.close()
