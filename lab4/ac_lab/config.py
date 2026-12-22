"""Every setting of an experiment lives here: one plain dict per run (logged to W&B as its config)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGOS = ["a2c", "ppo", "sac"]

# Hyper-parameter grid. The assignment lists gamma [0.5, 0.7, 0.9] and lr [1e-3, 1e-4, 1e-5] as
# examples ("i.e."). 0.99 is added because (a) it was the best gamma in Assignment 3, which question 3
# asks us to compare with, and (b) gamma <= 0.9 cannot see far enough ahead for Acrobot/MountainCar
# (an effective horizon of 1/(1-gamma) = 10 steps versus episodes of 100-200 steps).
GAMMAS = [0.5, 0.7, 0.9, 0.99]
LRS = [1e-3, 1e-4, 1e-5]

# Seeds: training seeds are chosen per stage (tune: 0, 1; final: 100, 101, 102).
# Validation (checkpoint selection) and test episodes use their own, never-overlapping env seeds.
VAL_SEED = 10_000
TEST_SEED = 1_000_000
TEST_EPISODES = 100

# Gymnasium "solved" thresholds, used to measure how fast each agent learns.
SOLVED = {"CartPole-v1": 475.0, "Acrobot-v1": -100.0, "MountainCar-v0": -110.0}

COMMON = dict(
    gamma=0.99,
    lr=3e-4,
    hidden=64,               # two hidden layers of this width, for every network
    eval_every=10_000,       # env steps between validation passes
    eval_episodes=10,
    shaping=None,            # None = automatic: on for MountainCar only (see envs.py)
    shaping_scale=10.0,
)

# Per-algorithm settings that are not tuned (common published defaults).
ALGO_DEFAULTS = {
    # A2C makes one small gradient step per 64 transitions, so it needs far more env steps than PPO
    # (on Acrobot it is still near the random policy after 300k steps); its steps are cheap, though.
    "a2c": dict(total_steps=1_000_000, eval_every=25_000, n_envs=8, n_steps=8, gae_lambda=1.0,
                ent_coef=0.01, norm_adv=True, max_grad_norm=0.5),
    "ppo": dict(total_steps=300_000, n_envs=8, n_steps=128, gae_lambda=0.95, ent_coef=0.01,
                max_grad_norm=0.5, epochs=10, minibatch=256, clip=0.2),
    "sac": dict(total_steps=60_000, buffer_size=100_000, batch_size=128, learning_starts=1_000,
                tau=0.005, target_entropy_ratio=0.3, init_alpha=0.1),
}


def make_config(env: str, algo: str, seed: int = 0, **overrides) -> dict:
    if env not in ENVS or algo not in ALGOS:
        raise ValueError(f"env must be one of {ENVS}, algo one of {ALGOS}")
    cfg = {"env": env, "algo": algo, "seed": seed, **COMMON, **ALGO_DEFAULTS[algo]}
    unknown = set(overrides) - set(cfg)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg["shaping"] is None:
        cfg["shaping"] = env == "MountainCar-v0"
    return cfg


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
