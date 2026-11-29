"""Greedy evaluation (ε = 0). Network is in eval mode under ``torch.inference_mode`` and no
optimizer is touched, so evaluation can never change the weights."""
from __future__ import annotations

import time

import numpy as np
import torch

from .agents import BaseAgent
from .envs import make_env, run_episode


def evaluate_agent(agent: BaseAgent, env_id: str, n_episodes: int, seed_base: int, env=None) -> dict:
    own_env = env is None
    env = env or make_env(env_id)
    was_training = agent.q.training
    agent.q.eval()
    rewards, lengths = [], []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(n_episodes):
            r, n = run_episode(env, agent.greedy_action, seed=seed_base + i)
            rewards.append(r)
            lengths.append(n)
    dt = time.perf_counter() - t0
    agent.q.train(was_training)
    if own_env:
        env.close()
    return summarize(rewards, lengths, dt, seed_base)


def evaluate_random(env_id: str, n_episodes: int, seed_base: int) -> dict:
    env = make_env(env_id)
    env.action_space.seed(seed_base)
    rewards, lengths = [], []
    t0 = time.perf_counter()
    for i in range(n_episodes):
        r, n = run_episode(env, lambda _obs: env.action_space.sample(), seed=seed_base + i)
        rewards.append(r)
        lengths.append(n)
    env.close()
    return summarize(rewards, lengths, time.perf_counter() - t0, seed_base)


def summarize(rewards, lengths, duration_s: float, seed_base: int) -> dict:
    r = np.asarray(rewards, dtype=float)
    n = np.asarray(lengths, dtype=float)
    return {
        "episodes": len(r),
        "seed_base": seed_base,
        "rewards": [float(x) for x in r],
        "lengths": [int(x) for x in n],
        "reward_mean": float(r.mean()),
        "reward_std": float(r.std()),
        "reward_min": float(r.min()),
        "reward_max": float(r.max()),
        "length_mean": float(n.mean()),
        "length_std": float(n.std()),
        "length_min": int(n.min()),
        "length_max": int(n.max()),
        "duration_s": float(duration_s),
    }
