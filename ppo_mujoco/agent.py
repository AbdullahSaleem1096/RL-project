"""Actor-critic network and the PPO update rule."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .config import PPOConfig

LOG_2PI = math.log(2.0 * math.pi)


def _init_layer(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _mlp(in_dim: int, hidden: int, n_layers: int, out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for _ in range(n_layers):
        layers += [_init_layer(nn.Linear(dim, hidden), np.sqrt(2)), nn.Tanh()]
        dim = hidden
    layers.append(_init_layer(nn.Linear(dim, out_dim), out_gain))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy and state-value function with separate MLP bodies.

    The actor outputs the mean of a diagonal Gaussian; the log standard
    deviation is a learned, state-independent parameter vector. The small gain
    on the last actor layer makes the initial policy close to zero-mean, which
    keeps early exploration symmetric.

    The Gaussian log-density and entropy are written out by hand instead of
    going through ``torch.distributions``: it is the same mathematics but about
    a third cheaper per call, which matters when training on a laptop CPU.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64, n_layers: int = 2):
        super().__init__()
        self.act_dim = act_dim
        self.actor = _mlp(obs_dim, hidden, n_layers, act_dim, out_gain=0.01)
        self.critic = _mlp(obs_dim, hidden, n_layers, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def log_prob(self, mean: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log N(actions | mean, diag(std^2)), summed over action dimensions."""
        z = (actions - mean) * torch.exp(-self.log_std)
        return (-0.5 * z.pow(2) - self.log_std).sum(-1) - 0.5 * self.act_dim * LOG_2PI

    def entropy(self) -> torch.Tensor:
        """Entropy of the policy; identical in every state because std is."""
        return self.log_std.sum() + 0.5 * self.act_dim * (1.0 + LOG_2PI)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        """Choose an action. Returns (action, log_prob, value)."""
        mean = self.actor(obs)
        if deterministic:
            action = mean
        else:
            action = mean + torch.exp(self.log_std) * torch.randn_like(mean)
        return action, self.log_prob(mean, action), self.value(obs)

    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """Log-probability, entropy and value for stored transitions."""
        return self.log_prob(self.actor(obs), actions), self.entropy(), self.value(obs)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised Advantage Estimation over a (T, N) rollout.

    ``dones[t]`` is 1 if the episode ended after the action taken at step t, in
    which case nothing is bootstrapped across the boundary. Returns the
    advantages and the value targets (advantages + values).
    """
    advantages = np.zeros_like(rewards)
    gae = np.zeros(rewards.shape[1], dtype=np.float32)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values


def ppo_update(
    agent: ActorCritic,
    optimizer: torch.optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Several epochs of minibatch SGD on the clipped surrogate objective."""
    batch_size = obs.shape[0]
    params = list(agent.parameters())
    stats: dict[str, list[torch.Tensor]] = {
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_fraction": [],
    }

    for _ in range(cfg.n_epochs):
        # Shuffle the whole batch once, then walk through it in slices.
        perm = torch.as_tensor(rng.permutation(batch_size))
        e_obs, e_actions, e_old_log_probs = obs[perm], actions[perm], old_log_probs[perm]
        e_advantages, e_returns = advantages[perm], returns[perm]

        for start in range(0, batch_size, cfg.minibatch_size):
            mb = slice(start, start + cfg.minibatch_size)
            log_probs, entropy, values = agent.evaluate(e_obs[mb], e_actions[mb])

            adv = e_advantages[mb]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            log_ratio = log_probs - e_old_log_probs[mb]
            ratio = log_ratio.exp()
            surrogate = torch.min(
                ratio * adv,
                torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range) * adv,
            )
            policy_loss = -surrogate.mean()
            value_loss = 0.5 * (e_returns[mb] - values).pow(2).mean()
            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["policy_loss"].append(policy_loss.detach())
                stats["value_loss"].append(value_loss.detach())
                stats["entropy"].append(entropy.detach())
                stats["approx_kl"].append(((ratio - 1.0) - log_ratio).mean())
                stats["clip_fraction"].append(
                    ((ratio - 1.0).abs() > cfg.clip_range).float().mean()
                )

    return {key: torch.stack(vals).mean().item() for key, vals in stats.items()}
