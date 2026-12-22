"""Proximal Policy Optimization, clipped objective (Schulman et al. 2017; Spinning Up "PPO-Clip").

    ratio       = pi_new(a|s) / pi_old(a|s)
    actor_loss  = -min(ratio * A, clip(ratio, 1-eps, 1+eps) * A) - ent_coef * entropy
    critic_loss = 0.5 * (V(s) - R)^2
with GAE(lambda) advantages, several epochs of minibatch updates on every rollout.
"""
from __future__ import annotations

import torch

from .onpolicy import OnPolicyAgent, train_on_policy


def ppo_update(agent: OnPolicyAgent, batch: dict, cfg: dict) -> dict:
    n = batch["obs"].shape[0]
    stats = dict(actor_loss=0.0, critic_loss=0.0, entropy=0.0, clip_frac=0.0)
    count = 0
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(n).split(cfg["minibatch"]):
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            dist = agent.actor.dist(batch["obs"][idx])
            ratio = torch.exp(dist.log_prob(batch["actions"][idx]) - batch["logp"][idx])
            clipped = torch.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"])
            actor_loss = -torch.min(ratio * adv, clipped * adv).mean()
            critic_loss = 0.5 * (agent.value(batch["obs"][idx]) - batch["returns"][idx]).pow(2).mean()
            entropy = dist.entropy().mean()
            agent.step_optimizers(actor_loss + critic_loss - cfg["ent_coef"] * entropy)
            stats["actor_loss"] += actor_loss.item()
            stats["critic_loss"] += critic_loss.item()
            stats["entropy"] += entropy.item()
            stats["clip_frac"] += ((ratio - 1).abs() > cfg["clip"]).float().mean().item()
            count += 1
    return {k: v / count for k, v in stats.items()}


def train(cfg: dict, logger):
    return train_on_policy(cfg, ppo_update, logger)
