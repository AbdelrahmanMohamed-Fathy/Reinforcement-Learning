"""Gymnasium environment construction: observation scaling, MountainCar reward shaping, a tiny
list-of-envs "vector env", and the RecordVideo helper."""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np


class ScaleObs(gym.ObservationWrapper):
    """Linearly map a bounded Box observation to [-1, 1]. MountainCar's velocity lives in
    [-0.07, 0.07] while its position spans [-1.2, 0.6]; without rescaling the network barely sees
    the velocity. Unbounded dimensions (CartPole velocities) are left unchanged."""

    def __init__(self, env):
        super().__init__(env)
        low, high = env.observation_space.low, env.observation_space.high
        finite = np.isfinite(low) & np.isfinite(high)
        low, high = np.where(finite, low, -1.0), np.where(finite, high, 1.0)   # unbounded -> identity
        self.mid = ((high + low) / 2).astype(np.float32)
        self.half = ((high - low) / 2).astype(np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, low.shape, np.float32)

    def observation(self, obs):
        return ((obs - self.mid) / self.half).astype(np.float32)


class MountainCarShaping(gym.Wrapper):
    """Potential-based reward shaping (Ng, Harada & Russell 1999), used for TRAINING only:

        r' = r + gamma * phi(s') - phi(s),   phi(s) = scale * normalised mechanical energy of the car

    MountainCar gives -1 every step and nothing else until the flag is reached, which a random
    (or near-random, freshly initialised) policy practically never does in 200 steps. A policy
    gradient then has no signal at all. Adding a potential difference keeps the optimal policy of
    the original task unchanged but rewards pumping energy into the car. Test episodes and every
    number reported use the original reward (the episode statistics are recorded below this wrapper).
    """

    E_MIN = -0.0025 / 3                          # car resting at the bottom of the valley
    E_GOAL = 0.0025 / 3 * math.sin(3 * 0.5)      # car resting at the flag (x = 0.5)

    def __init__(self, env, gamma: float, scale: float = 10.0):
        super().__init__(env)
        self.gamma, self.scale = gamma, scale

    def phi(self) -> float:
        x, v = self.env.unwrapped.state
        energy = 0.5 * v * v + 0.0025 / 3 * math.sin(3 * x)   # kinetic + potential (env physics)
        return self.scale * (energy - self.E_MIN) / (self.E_GOAL - self.E_MIN)

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self._phi = self.phi()
        return out

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        new_phi = self.phi()
        r = r + self.gamma * new_phi - self._phi
        self._phi = new_phi
        return obs, r, term, trunc, info


def make_env(env_id: str, *, gamma: float = 0.99, shaping: bool = False, shaping_scale: float = 10.0,
             render_mode: str | None = None, video_folder: str | None = None, video_prefix: str = "agent"):
    """Training env: shaping=True (MountainCar). Test env: shaping=False -> original reward."""
    env = gym.make(env_id, render_mode=render_mode)
    if video_folder is not None:
        env = gym.wrappers.RecordVideo(env, video_folder, name_prefix=video_prefix,
                                       episode_trigger=lambda ep: ep == 0, disable_logger=True)
    env = gym.wrappers.RecordEpisodeStatistics(env)        # original (unshaped) return / length
    if shaping:
        env = MountainCarShaping(env, gamma, shaping_scale)
    return ScaleObs(env)


class EnvList:
    """N independent copies of an env stepped in lock-step, with automatic reset.
    `step` also returns the true last observation of finished episodes so the learner can
    bootstrap V(s_T) when an episode is cut by the time limit (truncated, not terminated)."""

    def __init__(self, cfg: dict, n: int, seed: int):
        self.envs = [make_env(cfg["env"], gamma=cfg["gamma"], shaping=cfg["shaping"],
                              shaping_scale=cfg["shaping_scale"]) for _ in range(n)]
        self.obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])
        for i, e in enumerate(self.envs):
            e.action_space.seed(seed + i)
        self.n_actions = self.envs[0].action_space.n
        self.obs_dim = self.obs.shape[1]

    def step(self, actions):
        obs, rew, term, trunc, final_obs, episodes = [], [], [], [], [], []
        for e, a in zip(self.envs, actions):
            o, r, te, tr, info = e.step(int(a))
            final_obs.append(o)
            if te or tr:
                episodes.append((float(info["episode"]["r"]), int(info["episode"]["l"])))
                o, _ = e.reset()
            obs.append(o)
            rew.append(r)
            term.append(te)
            trunc.append(tr)
        self.obs = np.stack(obs)
        return (self.obs, np.array(rew, np.float32), np.array(term), np.array(trunc),
                np.stack(final_obs), episodes)
