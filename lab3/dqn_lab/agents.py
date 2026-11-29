"""DQN and Double-DQN agents.

Both agents share everything (online/target networks, epsilon-greedy, replay-batch update,
Huber loss, gradient clipping, Polyak target update). They differ only in how the bootstrap
value of the next state is computed:

* DQN  (Mnih et al. 2015):   y = r + γ (1-done) · max_a' Q_target(s', a')
* DDQN (van Hasselt 2016):   a* = argmax_a' Q_online(s', a');   y = r + γ (1-done) · Q_target(s', a*)

Note: lecture slide 31 writes the DQN target with ``policy_net``; we use the standard
target-network form (as required by the task brief) so the *only* difference to DDQN is the
decoupling of action selection from evaluation, i.e. the cure for maximisation bias (slides 33-45).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import TrainConfig
from .networks import QNetwork
from .replay_buffer import Batch


class BaseAgent:
    algo = "base"

    def __init__(self, obs_dim: int, n_actions: int, cfg: TrainConfig, device: torch.device | str = "cpu"):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.q = QNetwork(obs_dim, n_actions, cfg.hidden_sizes).to(self.device)
        self.target = copy.deepcopy(self.q).to(self.device)
        self.target.requires_grad_(False)
        # AdamW + amsgrad as in the PyTorch DQN tutorial
        self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=cfg.lr, amsgrad=True)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss (lecture slide 31)
        self.n_updates = 0

    # ---------------- acting ----------------
    def epsilon(self, step: int) -> float:
        """Exponential decay (lecture slide 29): eps_end + (eps_start-eps_end)·exp(-step/eps_decay)."""
        c = self.cfg
        return c.eps_end + (c.eps_start - c.eps_end) * math.exp(-1.0 * step / c.eps_decay)

    @torch.no_grad()
    def greedy_action(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())

    def act(self, obs: np.ndarray, step: int, rng: np.random.Generator) -> int:
        if rng.random() > self.epsilon(step):
            return self.greedy_action(obs)
        return int(rng.integers(self.n_actions))

    # ---------------- learning ----------------
    def _to_tensors(self, b: Batch):
        d = self.device
        nb = d.type == "cuda"
        return (
            torch.from_numpy(b.obs).to(d, non_blocking=nb),
            torch.from_numpy(b.actions).to(d, non_blocking=nb).unsqueeze(1),
            torch.from_numpy(b.rewards).to(d, non_blocking=nb),
            torch.from_numpy(b.next_obs).to(d, non_blocking=nb),
            torch.from_numpy(b.terminated).to(d, non_blocking=nb),
        )

    def _next_q(self, next_obs: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def td_target(self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return rewards + self.cfg.gamma * (1.0 - terminated) * self._next_q(next_obs)

    def update(self, batch: Batch) -> torch.Tensor:
        """One gradient step on a replay batch. Returns the (detached) loss tensor; no host sync."""
        obs, actions, rewards, next_obs, terminated = self._to_tensors(batch)
        q_sa = self.q(obs).gather(1, actions).squeeze(1)
        target = self.td_target(rewards, next_obs, terminated)
        loss = self.loss_fn(q_sa, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.q.parameters(), self.cfg.grad_clip_value)  # lecture slide 48
        self.optimizer.step()
        self.n_updates += 1
        if self.n_updates % self.cfg.target_update_interval == 0:
            self.update_target()
        return loss.detach()

    @torch.no_grad()
    def update_target(self) -> None:
        """Polyak / soft update θ' ← τθ + (1-τ)θ' (τ=1 gives a hard copy)."""
        # θ' + τ(θ − θ') == τθ + (1−τ)θ'; one fused multi-tensor call instead of a Python loop
        torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), self.cfg.tau)

    # ---------------- persistence ----------------
    def q_state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().to("cpu").clone() for k, v in self.q.state_dict().items()}

    def checkpoint(self, q_state: dict | None = None, extra: dict | None = None) -> dict:
        return {
            "algo": self.algo,
            "obs_dim": self.obs_dim,
            "n_actions": self.n_actions,
            "config": self.cfg.to_dict(),
            "q_state_dict": q_state if q_state is not None else self.q_state_dict_cpu(),
            **(extra or {}),
        }

    def load_q_state(self, state: dict) -> None:
        self.q.load_state_dict(state)
        self.target.load_state_dict(state)


class DQNAgent(BaseAgent):
    algo = "dqn"

    def _next_q(self, next_obs: torch.Tensor) -> torch.Tensor:
        # target network both selects and evaluates the maximising action
        return self.target(next_obs).max(dim=1).values


class DDQNAgent(BaseAgent):
    algo = "ddqn"

    def _next_q(self, next_obs: torch.Tensor) -> torch.Tensor:
        # online network selects, target network evaluates
        a_star = self.q(next_obs).argmax(dim=1, keepdim=True)
        return self.target(next_obs).gather(1, a_star).squeeze(1)


AGENTS = {"dqn": DQNAgent, "ddqn": DDQNAgent}


def make_agent(obs_dim: int, n_actions: int, cfg: TrainConfig, device: str | torch.device = "cpu") -> BaseAgent:
    return AGENTS[cfg.algo](obs_dim, n_actions, cfg, device)


def load_agent(path: str | Path, device: str = "cpu") -> BaseAgent:
    """Rebuild an agent (online + target net = saved online weights) from a ``.pt`` checkpoint."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig.from_dict(ckpt["config"])
    agent = make_agent(ckpt["obs_dim"], ckpt["n_actions"], cfg, device)
    agent.load_q_state(ckpt["q_state_dict"])
    agent.q.eval()
    return agent
