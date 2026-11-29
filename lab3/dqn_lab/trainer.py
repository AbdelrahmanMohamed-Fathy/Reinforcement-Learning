"""Training pipeline: ε-greedy interaction → replay → TD updates, with periodic greedy validation.

``train(cfg)`` is a pure function of the config (and seed): it returns plain-Python histories,
the best/final network weights and timing/resource data, so it can run in a worker process
and be logged to MLflow by the parent (keeps the tracking store single-writer).
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch

from .agents import BaseAgent, make_agent
from .config import VALIDATION_SEED_BASE, TrainConfig
from .envs import env_dims, make_env
from .evaluate import evaluate_agent
from .replay_buffer import ReplayBuffer
from .resources import ResourceMonitor


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return device


def train(cfg: TrainConfig, verbose: bool = False, track_gpu: bool | None = None) -> dict:
    device = resolve_device(cfg.device)
    set_global_seeds(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    env = make_env(cfg.env_id)
    val_env = make_env(cfg.env_id)
    obs_dim, n_actions = env_dims(env)
    agent: BaseAgent = make_agent(obs_dim, n_actions, cfg, device)
    buffer = ReplayBuffer(cfg.memory_size, obs_dim, rng)
    monitor = ResourceMonitor(device, track_gpu=track_gpu if track_gpu is not None else device.startswith("cuda")).start()

    ep = {"reward": [], "length": [], "end_step": [], "epsilon": [], "loss": [], "wall_s": []}
    evals = {"step": [], "reward_mean": [], "reward_std": [], "length_mean": []}
    best = {"reward_mean": -np.inf, "step": 0, "state": agent.q_state_dict_cpu()}

    obs, _ = env.reset(seed=cfg.seed)
    ep_reward, ep_len = 0.0, 0
    loss_sum = torch.zeros((), device=device)
    loss_n = 0
    eval_time = 0.0
    n_updates = 0
    t_start = time.perf_counter()

    for step in range(1, cfg.total_steps + 1):
        action = agent.act(obs, step, rng)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.push(obs, action, reward, next_obs, terminated)
        obs = next_obs
        ep_reward += float(reward)
        ep_len += 1

        if step >= cfg.learning_starts and len(buffer) >= cfg.batch_size and step % cfg.train_freq == 0:
            loss_sum += agent.update(buffer.sample(cfg.batch_size))
            loss_n += 1
            n_updates += 1

        if terminated or truncated:
            ep["reward"].append(ep_reward)
            ep["length"].append(ep_len)
            ep["end_step"].append(step)
            ep["epsilon"].append(agent.epsilon(step))
            ep["loss"].append(float(loss_sum.item()) / loss_n if loss_n else float("nan"))
            ep["wall_s"].append(time.perf_counter() - t_start - eval_time)
            loss_sum.zero_()
            loss_n = 0
            obs, _ = env.reset()
            ep_reward, ep_len = 0.0, 0

        if step % cfg.eval_interval == 0 or step == cfg.total_steps:
            t0 = time.perf_counter()
            res = evaluate_agent(agent, cfg.env_id, cfg.eval_episodes, VALIDATION_SEED_BASE, env=val_env)
            evals["step"].append(step)
            evals["reward_mean"].append(res["reward_mean"])
            evals["reward_std"].append(res["reward_std"])
            evals["length_mean"].append(res["length_mean"])
            if res["reward_mean"] >= best["reward_mean"]:  # ties -> keep the later (more trained) net
                best = {"reward_mean": res["reward_mean"], "step": step, "state": agent.q_state_dict_cpu()}
            monitor.snapshot(step)
            eval_time += time.perf_counter() - t0
            if verbose:
                last = np.mean(ep["reward"][-10:]) if ep["reward"] else float("nan")
                print(
                    f"[{cfg.env_id} {cfg.algo} s{cfg.seed}] step {step:>7}  eps {agent.epsilon(step):.3f}  "
                    f"train_r(10) {last:8.2f}  val_r {res['reward_mean']:8.2f}  "
                    f"{step / (time.perf_counter() - t_start):6.0f} sps",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_start
    monitor.stop()
    env.close()
    val_env.close()
    train_time = total_wall - eval_time
    return {
        "config": cfg.to_dict(),
        "device": device,
        "obs_dim": obs_dim,
        "n_actions": n_actions,
        "episodes": ep,
        "evals": evals,
        "best_val_reward": float(best["reward_mean"]),
        "best_step": int(best["step"]),
        "best_state": best["state"],
        "final_state": agent.q_state_dict_cpu(),
        "timing": {
            "train_time_s": train_time,  # interaction + learning, excludes periodic validation
            "validation_time_s": eval_time,
            "wall_time_s": total_wall,
            "env_steps": cfg.total_steps,
            "updates": n_updates,
            "steps_per_s": cfg.total_steps / train_time,
            "updates_per_s": n_updates / train_time,
            "n_episodes": len(ep["reward"]),
        },
        "resources": {"history": monitor.history, "summary": monitor.summary()},
    }


def agent_from_state(result: dict, which: str = "best", device: str = "cpu") -> BaseAgent:
    cfg = TrainConfig.from_dict(result["config"])
    agent = make_agent(result["obs_dim"], result["n_actions"], cfg, device)
    agent.load_q_state(result[f"{which}_state"])
    agent.q.eval()
    return agent
