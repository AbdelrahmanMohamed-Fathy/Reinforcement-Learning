"""Pieces shared by A2C, PPO and SAC: networks, seeding, greedy evaluation and the run logger
(Weights & Biases + a local JSON copy used for the report figures)."""
from __future__ import annotations

import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from .config import VAL_SEED
from .envs import make_env


def mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Actor(nn.Module):
    """Discrete policy pi(a|s): state -> logits -> Categorical distribution (lecture slide 54)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = mlp(obs_dim, n_actions, hidden)

    def dist(self, obs: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.net(obs))

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        d = self.dist(torch.as_tensor(obs, dtype=torch.float32))
        return (d.probs.argmax(-1) if deterministic else d.sample()).numpy()


@torch.no_grad()
def evaluate(actor: Actor, cfg: dict, episodes: int, seed: int, video_folder: str | None = None,
             video_prefix: str = "agent") -> dict:
    """Run greedy (arg-max) episodes on the ORIGINAL environment (no reward shaping). Episode i uses
    env seed `seed + i`, so every agent is tested on exactly the same start states."""
    env = make_env(cfg["env"], render_mode="rgb_array" if video_folder else None,
                   video_folder=video_folder, video_prefix=video_prefix)
    returns, lengths, seconds = [], [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        t0, done, ret, n = time.perf_counter(), False, 0.0, 0
        while not done:
            obs, r, term, trunc, _ = env.step(int(actor.act(obs[None])[0]))
            ret, n, done = ret + r, n + 1, term or trunc
        returns.append(ret)
        lengths.append(n)
        seconds.append(time.perf_counter() - t0)
    env.close()
    return dict(returns=returns, lengths=lengths, seconds=seconds,
                mean=float(np.mean(returns)), std=float(np.std(returns)))


class Logger:
    """Logs every metric to W&B (offline by default: no account needed; `wandb sync` uploads later,
    or set WANDB_MODE=online) and keeps the same series in memory for the local JSON."""

    def __init__(self, cfg: dict, name: str, group: str, use_wandb: bool = True):
        self.series = defaultdict(list)
        self.run = None
        if use_wandb:
            import wandb
            from .config import ROOT
            self.run = wandb.init(project=os.environ.get("WANDB_PROJECT", "cmps458-a4-actor-critic"),
                                  name=name, group=group, job_type=cfg["algo"], config=cfg,
                                  tags=[cfg["env"], cfg["algo"], group],
                                  mode=os.environ.get("WANDB_MODE", "offline"), dir=str(ROOT),
                                  reinit="finish_previous", settings=wandb.Settings(silent=True))
            self.run.define_metric("env_step")
            self.run.define_metric("train/*", step_metric="env_step")      # x-axis = env steps
            self.run.define_metric("test/episode")
            self.run.define_metric("test/*", step_metric="test/episode")   # x-axis = test episode

    def log(self, step: int, **metrics) -> None:
        for k, v in metrics.items():
            self.series[k].append((int(step), float(v)))
        if self.run is not None:
            self.run.log({"env_step": step, **{f"train/{k}": v for k, v in metrics.items()}})

    def log_test(self, test: dict) -> None:
        """One W&B point per test episode -> W&B's 'test episode duration' charts."""
        if self.run is None:
            return
        for i, (r, l, s) in enumerate(zip(test["returns"], test["lengths"], test["seconds"])):
            self.run.log({"test/episode": i, "test/return": r, "test/duration_steps": l,
                          "test/duration_s": s})

    def finish(self, summary: dict) -> None:
        if self.run is not None:
            for k, v in summary.items():
                if isinstance(v, (int, float, str)):
                    self.run.summary[k] = v
            self.run.finish()


class Trainer:
    """Book-keeping shared by every algorithm: episode logging, periodic validation and keeping the
    best-validation actor (policy-gradient agents can collapse late in training)."""

    def __init__(self, cfg: dict, actor: Actor, logger: Logger):
        self.cfg, self.actor, self.logger = cfg, actor, logger
        self.next_eval = cfg["eval_every"]
        self.evals: list[tuple[int, float]] = []
        self.best = (-np.inf, None, 0)          # (validation mean, actor state, step)
        self.t0 = time.perf_counter()

    def episodes_done(self, step: int, episodes) -> None:
        for r, l in episodes:
            self.logger.log(step, train_return=r, train_length=l)

    def maybe_eval(self, step: int, force: bool = False) -> None:
        if step < self.next_eval and not force:
            return
        self.next_eval += self.cfg["eval_every"]
        res = evaluate(self.actor, self.cfg, self.cfg["eval_episodes"], seed=VAL_SEED)
        self.evals.append((step, res["mean"]))
        self.logger.log(step, val_return=res["mean"], val_return_std=res["std"],
                        wall_time=time.perf_counter() - self.t0)
        if res["mean"] >= self.best[0]:      # ties -> keep the later (longer-trained) policy
            self.best = (res["mean"], {k: v.clone() for k, v in self.actor.state_dict().items()}, step)

    def result(self) -> dict:
        vals = [v for _, v in self.evals]
        return dict(
            train_seconds=time.perf_counter() - self.t0,
            evals=self.evals,
            objective=float(np.mean(vals[-3:])),          # mean of the last 3 validation passes
            auc=float(np.mean(vals)),                     # tie-breaker: how fast it learned
            best_val=float(self.best[0]), best_step=int(self.best[2]),
        )
