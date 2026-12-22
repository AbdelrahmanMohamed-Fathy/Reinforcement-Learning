"""Advantage Actor-Critic (A2C), synchronous version of A3C (lecture slides 50-53, 57).

    advantage   A = R_t - V(s_t)      (n-step bootstrapped return R_t; with n = 1: r + gamma V(s') - V(s))
    critic_loss = 0.5 * A^2
    actor_loss  = -log pi(a|s) * A   - ent_coef * entropy

The actor uses the advantage normalised over the batch (as PPO does). Without it, while the critic is
still far from V(s) ~ -1/(1-gamma) on the -1-per-step tasks (Acrobot, MountainCar), every advantage is
a large negative number, the policy update is mostly noise and A2C never leaves the random policy.
"""
from __future__ import annotations

from .onpolicy import OnPolicyAgent, train_on_policy


def a2c_update(agent: OnPolicyAgent, batch: dict, cfg: dict) -> dict:
    dist = agent.actor.dist(batch["obs"])
    values = agent.value(batch["obs"])
    advantage = batch["returns"] - values                       # gradient flows into the critic only
    critic_loss = 0.5 * advantage.pow(2).mean()
    adv = advantage.detach()
    if cfg["norm_adv"]:            # zero-mean / unit-std per batch (see module docstring)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    actor_loss = -(dist.log_prob(batch["actions"]) * adv).mean()
    entropy = dist.entropy().mean()
    agent.step_optimizers(actor_loss + critic_loss - cfg["ent_coef"] * entropy)
    return dict(actor_loss=actor_loss.item(), critic_loss=critic_loss.item(), entropy=entropy.item())


def train(cfg: dict, logger):
    return train_on_policy(cfg, a2c_update, logger)
