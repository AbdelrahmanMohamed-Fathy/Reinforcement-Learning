"""Run configuration, per-environment defaults, seeds and hyper-parameter search spaces.

Everything that defines an experiment lives here so a run is fully described by one
``TrainConfig`` (logged to MLflow as params) plus its seed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

ENV_IDS = ("CartPole-v1", "Acrobot-v1", "MountainCar-v0")
ALGOS = ("dqn", "ddqn")

# The five hyper-parameters the assignment asks us to study.
STUDIED_HPARAMS = ("gamma", "eps_decay", "lr", "memory_size", "batch_size")

# Seed policy (documented in REPORT.md):
#   training seeds          : given per run (OFAT/Optuna use 0,1,2 ...; final runs use 100,101,102)
#   in-training validation  : env seeds 10_000 .. 10_000+eval_episodes-1  (checkpoint selection)
#   HPO objective           : env seeds 20_000 .. 20_019                   (config selection)
#   final test (100 eps)    : env seeds 1_000_000 .. 1_000_099             (reported numbers only)
VALIDATION_SEED_BASE = 10_000
HPO_SEED_BASE = 20_000
HPO_EPISODES = 20
TEST_SEED_BASE = 1_000_000
TEST_EPISODES = 100

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TrainConfig:
    env_id: str = "CartPole-v1"
    algo: str = "dqn"  # "dqn" | "ddqn"
    seed: int = 0
    device: str = "cpu"

    # budget
    total_steps: int = 60_000

    # --- the five studied hyper-parameters ---
    gamma: float = 0.99  # discount factor
    eps_decay: float = 5_000.0  # epsilon time-constant in env steps (larger = slower decay)
    lr: float = 1e-3  # AdamW learning rate
    memory_size: int = 50_000  # replay capacity (transitions)
    batch_size: int = 128

    # --- fixed (not studied) settings, lecture / PyTorch-tutorial defaults ---
    eps_start: float = 1.0
    eps_end: float = 0.05
    hidden_sizes: tuple[int, ...] = (128, 128)
    tau: float = 0.005  # Polyak factor for the target network ("soft update")
    target_update_interval: int = 1  # apply the Polyak update every N gradient steps
    learning_starts: int = 1_000  # env steps collected before the first update
    train_freq: int = 1  # env steps between gradient updates
    grad_clip_value: float = 100.0  # clip_grad_value_ as in the lecture
    eval_interval: int = 5_000  # env steps between greedy validation passes
    eval_episodes: int = 10

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        if "hidden_sizes" in d:
            d["hidden_sizes"] = tuple(int(x) for x in d["hidden_sizes"])
        return cls(**d)

    def with_overrides(self, **kw: Any) -> "TrainConfig":
        return replace(self, **kw)


# Base configuration per environment (starting point of the one-factor-at-a-time study and
# centre of the Optuna search). Values follow the lecture/PyTorch tutorial where they apply and
# common published DQN settings for Acrobot/MountainCar; budgets are in environment steps.
ENV_DEFAULTS: dict[str, dict[str, Any]] = {
    "CartPole-v1": dict(
        total_steps=60_000, gamma=0.99, eps_decay=5_000, lr=5e-4, memory_size=50_000, batch_size=128,
    ),
    "Acrobot-v1": dict(
        total_steps=60_000, gamma=0.99, eps_decay=5_000, lr=5e-4, memory_size=50_000, batch_size=128,
    ),
    # MountainCar uses the same 60k budget as the other environments. (The pilot,
    # pilot_base_config.py, found that some runs only first reach the flag after 120k steps.)
    "MountainCar-v0": dict(
        total_steps=60_000, gamma=0.99, eps_decay=15_000, lr=1e-3, memory_size=50_000, batch_size=128,
        eps_end=0.07,
    ),
}


# "Standard" training conditions: the same base configuration used for CartPole-v1 and Acrobot-v1
# (PyTorch DQN tutorial defaults), with none of the MountainCar-specific changes (no slower
# epsilon decay, no eps_end 0.07, no lr 1e-3, no tuned hyper-parameters).
STANDARD_SETTINGS: dict[str, Any] = dict(
    total_steps=60_000, gamma=0.99, eps_decay=5_000, eps_end=0.05, lr=5e-4, memory_size=50_000, batch_size=128,
)

# (env, algo) pairs that the final stage trains under STANDARD_SETTINGS instead of the tuned
# configuration. Testing, seed selection, checkpoint and video are the same as for every other run.
STANDARD_RUNS: set[tuple[str, str]] = {("MountainCar-v0", "dqn")}


def base_config(env_id: str, algo: str, seed: int = 0, device: str = "cpu", **overrides: Any) -> TrainConfig:
    if env_id not in ENV_DEFAULTS:
        raise ValueError(f"unknown env {env_id!r}; choose from {ENV_IDS}")
    if algo not in ALGOS:
        raise ValueError(f"unknown algo {algo!r}; choose from {ALGOS}")
    cfg = TrainConfig(env_id=env_id, algo=algo, seed=seed, device=device, **ENV_DEFAULTS[env_id])
    return cfg.with_overrides(**overrides) if overrides else cfg


# One-factor-at-a-time grid: every value listed is tried while the other four stay at the base value.
def ofat_grid(env_id: str) -> dict[str, list[Any]]:
    base = ENV_DEFAULTS[env_id]
    d = base["eps_decay"]
    return {
        "gamma": [0.9, 0.95, 0.99, 0.999],
        "eps_decay": [d / 5, d, d * 4],
        "lr": [1e-4, base["lr"], 5e-3],
        "memory_size": [1_000, 10_000, 50_000],
        "batch_size": [32, 128, 512],
    }


def optuna_space(trial, env_id: str) -> dict[str, Any]:
    """Search space used by Optuna (TPE). Covers all five studied hyper-parameters."""
    d = ENV_DEFAULTS[env_id]["eps_decay"]
    return {
        "gamma": trial.suggest_categorical("gamma", [0.95, 0.98, 0.99, 0.995]),
        "eps_decay": trial.suggest_float("eps_decay", d / 5, d * 4, log=True),
        "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
        "memory_size": trial.suggest_categorical("memory_size", [5_000, 10_000, 50_000, 100_000]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
    }


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))