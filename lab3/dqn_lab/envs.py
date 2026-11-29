"""Gymnasium environment management: creation, seeding, video recording, episode rollout."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np


def make_env(env_id: str, render_mode: str | None = None) -> gym.Env:
    return gym.make(env_id, render_mode=render_mode)


def make_video_env(env_id: str, video_folder: str | Path, name_prefix: str, episodes: int = 1) -> gym.Env:
    """Wrap an env with Gymnasium's ``RecordVideo`` (records the first ``episodes`` episodes)."""
    env = gym.make(env_id, render_mode="rgb_array")
    return gym.wrappers.RecordVideo(
        env,
        video_folder=str(video_folder),
        name_prefix=name_prefix,
        episode_trigger=lambda ep: ep < episodes,
        disable_logger=True,
    )


def env_dims(env: gym.Env) -> tuple[int, int]:
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = int(env.action_space.n)
    return obs_dim, n_actions


def run_episode(env: gym.Env, policy: Callable[[np.ndarray], int], seed: int | None = None) -> tuple[float, int]:
    """Run one episode with ``policy(obs) -> action``. Returns (return, length in steps)."""
    obs, _ = env.reset(seed=seed)
    total, steps = 0.0, 0
    while True:
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total += float(reward)
        steps += 1
        if terminated or truncated:
            return total, steps
