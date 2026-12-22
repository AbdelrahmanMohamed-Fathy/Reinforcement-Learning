"""Soft Actor-Critic for DISCRETE actions (Haarnoja et al. 2018; discrete form: Christodoulou 2019).

Standard SAC (Spinning Up) is defined for continuous actions: a squashed-Gaussian actor and Q(s, a)
critics that take the action as input. All three classic-control tasks here have discrete actions, so
the discrete variant is used:
  * the actor outputs pi(.|s) over all actions (softmax), the critics output Q(s, .) for all actions;
  * expectations over actions are computed exactly instead of with the reparameterisation trick:
        V(s')       = sum_a pi(a|s') [ min(Q1', Q2')(s', a) - alpha log pi(a|s') ]
        y           = r + gamma (1 - terminated) V(s')
        critic_loss = (Q1(s,a) - y)^2 + (Q2(s,a) - y)^2
        actor_loss  = sum_a pi(a|s) [ alpha log pi(a|s) - min(Q1, Q2)(s, a) ]
        alpha_loss  = log(alpha) * (H(pi(.|s)) - H_target)        (automatic temperature)
  * the entropy target is a fraction of the maximum entropy log|A|. The value often quoted from the
    paper (0.98 log|A|) keeps the policy almost uniform on 2-3 action tasks and stops learning; a
    lower ratio is used (config `target_entropy_ratio`).
Twin critics + Polyak-averaged target critics + a replay memory, as in the lecture's Q actor-critic.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from .common import Actor, Logger, Trainer, mlp, seed_everything
from .envs import EnvList


class Replay:
    def __init__(self, size: int, obs_dim: int):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros(size, np.int64)
        self.rew = np.zeros(size, np.float32)
        self.term = np.zeros(size, np.float32)
        self.size, self.ptr, self.full = size, 0, False

    def add(self, o, a, r, o2, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, term
        self.ptr = (i + 1) % self.size
        self.full |= self.ptr == 0

    def sample(self, n: int):
        idx = np.random.randint(0, self.size if self.full else self.ptr, n)
        t = lambda x: torch.as_tensor(x[idx])
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.term)


class SAC:
    def __init__(self, obs_dim: int, n_actions: int, cfg: dict):
        h, lr = cfg["hidden"], cfg["lr"]
        self.cfg = cfg
        self.actor = Actor(obs_dim, n_actions, h)
        self.q1, self.q2 = mlp(obs_dim, n_actions, h), mlp(obs_dim, n_actions, h)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.log_alpha = torch.tensor([math.log(cfg["init_alpha"])], requires_grad=True)
        self.target_entropy = cfg["target_entropy_ratio"] * math.log(n_actions)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam([*self.q1.parameters(), *self.q2.parameters()], lr=lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    def update(self, batch) -> dict:
        obs, act, rew, next_obs, term = batch
        gamma, alpha = self.cfg["gamma"], self.log_alpha.exp().detach()
        with torch.no_grad():
            nd = self.actor.dist(next_obs)
            q_next = torch.min(self.q1_t(next_obs), self.q2_t(next_obs))
            v_next = (nd.probs * (q_next - alpha * torch.log(nd.probs + 1e-8))).sum(-1)
            y = rew + gamma * (1 - term) * v_next
        q1 = self.q1(obs).gather(1, act[:, None]).squeeze(1)
        q2 = self.q2(obs).gather(1, act[:, None]).squeeze(1)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        d = self.actor.dist(obs)
        logp = torch.log(d.probs + 1e-8)
        with torch.no_grad():
            q = torch.min(self.q1(obs), self.q2(obs))
        actor_loss = (d.probs * (alpha * logp - q)).sum(-1).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        entropy = -(d.probs * logp).sum(-1).mean().detach()
        alpha_loss = self.log_alpha * (entropy - self.target_entropy)
        self.alpha_opt.zero_grad(); alpha_loss.sum().backward(); self.alpha_opt.step()

        with torch.no_grad():                       # Polyak averaging of the target critics
            tau = self.cfg["tau"]
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - tau).add_(tau * p)
        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss.item(),
                    entropy=entropy.item(), alpha=alpha.item(), q_mean=q1.mean().item())


def train(cfg: dict, logger: Logger):
    seed_everything(cfg["seed"])
    env = EnvList(cfg, 1, seed=cfg["seed"] * 1000)
    agent = SAC(env.obs_dim, env.n_actions, cfg)
    memory = Replay(cfg["buffer_size"], env.obs_dim)
    trainer = Trainer(cfg, agent.actor, logger)
    for step in range(1, cfg["total_steps"] + 1):
        obs = env.obs[0].copy()
        if step <= cfg["learning_starts"]:
            action = np.random.randint(env.n_actions)                 # warm-up: uniform random
        else:
            action = int(agent.actor.act(obs[None], deterministic=False)[0])
        _, rew, term, trunc, final_obs, episodes = env.step([action])
        memory.add(obs, action, rew[0], final_obs[0], float(term[0]))   # bootstrap on time-limit cuts
        trainer.episodes_done(step, episodes)
        if step > cfg["learning_starts"]:
            stats = agent.update(memory.sample(cfg["batch_size"]))
            if step % 500 == 0:
                logger.log(step, **stats)
        trainer.maybe_eval(step)
    return trainer
