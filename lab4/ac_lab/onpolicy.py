"""Rollout collection and advantage estimation shared by the two on-policy methods (A2C, PPO)."""
from __future__ import annotations

import numpy as np
import torch

from .common import Actor, Logger, Trainer, mlp, seed_everything
from .envs import EnvList


class OnPolicyAgent:
    """Separate actor pi(a|s) and critic V(s) networks (lecture slide 51)."""

    def __init__(self, obs_dim: int, n_actions: int, cfg: dict):
        self.cfg = cfg
        self.actor = Actor(obs_dim, n_actions, cfg["hidden"])
        self.critic = mlp(obs_dim, 1, cfg["hidden"])
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr"])

    def value(self, obs) -> torch.Tensor:
        return self.critic(torch.as_tensor(obs, dtype=torch.float32)).squeeze(-1)

    def step_optimizers(self, loss: torch.Tensor) -> None:
        self.actor_opt.zero_grad()
        self.critic_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg["max_grad_norm"])
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg["max_grad_norm"])
        self.actor_opt.step()
        self.critic_opt.step()


@torch.no_grad()
def collect_rollout(agent: OnPolicyAgent, envs: EnvList, n_steps: int, gamma: float, lam: float):
    """Run n_steps in every env with the current (stochastic) policy and return a flat batch with
    GAE(lambda) advantages. lambda = 1 gives the plain n-step advantage R_t - V(s_t) used by A2C."""
    obs_b, act_b, logp_b, val_b, rew_b, done_b, episodes = [], [], [], [], [], [], []
    for _ in range(n_steps):
        obs = torch.as_tensor(envs.obs, dtype=torch.float32)
        dist = agent.actor.dist(obs)
        action = dist.sample()
        next_obs, rew, term, trunc, final_obs, eps = envs.step(action.numpy())
        # time-limit cut: the episode did not really end, so bootstrap its tail value into the reward
        if trunc.any():
            cut = trunc & ~term
            rew = rew + gamma * cut * agent.value(final_obs).numpy()
        obs_b.append(obs); act_b.append(action); logp_b.append(dist.log_prob(action))
        val_b.append(agent.value(obs)); rew_b.append(torch.as_tensor(rew))
        done_b.append(torch.as_tensor(term | trunc, dtype=torch.float32))
        episodes += eps
    values, rewards, dones = torch.stack(val_b), torch.stack(rew_b), torch.stack(done_b)
    next_value = agent.value(envs.obs)
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(n_steps)):                 # GAE, backwards in time
        v_next = next_value if t == n_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * v_next * (1 - dones[t]) - values[t]   # TD error r + gV(s') - V(s)
        last = delta + gamma * lam * (1 - dones[t]) * last
        adv[t] = last
    batch = dict(obs=torch.cat(obs_b), actions=torch.cat(act_b), logp=torch.cat(logp_b),
                 adv=adv.flatten(), returns=(adv + values).flatten())
    return batch, episodes


def train_on_policy(cfg: dict, update_fn, logger: Logger):
    """Generic loop: collect a rollout, call the algorithm's update, log, validate."""
    seed_everything(cfg["seed"])
    envs = EnvList(cfg, cfg["n_envs"], seed=cfg["seed"] * 1000)
    agent = OnPolicyAgent(envs.obs_dim, envs.n_actions, cfg)
    trainer = Trainer(cfg, agent.actor, logger)
    step, per_rollout = 0, cfg["n_envs"] * cfg["n_steps"]
    n_updates = 0
    while step < cfg["total_steps"]:
        batch, episodes = collect_rollout(agent, envs, cfg["n_steps"], cfg["gamma"], cfg["gae_lambda"])
        step += per_rollout
        trainer.episodes_done(step, episodes)
        stats = update_fn(agent, batch, cfg)
        n_updates += 1
        if n_updates % 10 == 0:
            logger.log(step, **stats)
        trainer.maybe_eval(step)
    if not trainer.evals or trainer.evals[-1][0] != step:
        trainer.maybe_eval(step, force=True)
    return trainer
