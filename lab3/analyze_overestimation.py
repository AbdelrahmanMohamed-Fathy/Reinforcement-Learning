"""Measure Q-value over-estimation (maximisation bias, lecture slides 33-41) of every final agent.

For each checkpoint (best and final weights of every final run) we roll out the greedy policy on
the first 20 test seeds and compare the network's prediction max_a Q(s_0, a) with the discounted
return actually obtained, G_0 = Σ γ^t r_t. Over-estimation = mean(Q_pred − G_0).

    uv run python analyze_overestimation.py
Outputs: results/final/overestimation.json, figures/10_q_overestimation.png (+ MLflow "lab3-summary").
"""
from __future__ import annotations

import numpy as np
import torch

from dqn_lab import tracking
from dqn_lab.agents import load_agent
from dqn_lab.config import ALGOS, ENV_IDS, PROJECT_ROOT, TEST_SEED_BASE, save_json
from dqn_lab.envs import make_env

N_EPISODES = 20
SEEDS = (100, 101, 102)


def rollout(agent, env, seed: int, gamma: float) -> tuple[float, float]:
    obs, _ = env.reset(seed=seed)
    with torch.inference_mode():
        q0 = float(agent.q(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).max())
    g, disc = 0.0, 1.0
    while True:
        obs, r, term, trunc, _ = env.step(agent.greedy_action(obs))
        g += disc * float(r)
        disc *= gamma
        if term or trunc:
            return q0, g


def main() -> None:
    out = {}
    for env_id in ENV_IDS:
        env = make_env(env_id)
        for algo in ALGOS:
            for seed in SEEDS:
                for which in ("best", "final"):
                    agent = load_agent(PROJECT_ROOT / "checkpoints" / env_id / algo / f"seed{seed}_{which}.pt")
                    pairs = [rollout(agent, env, TEST_SEED_BASE + i, agent.cfg.gamma) for i in range(N_EPISODES)]
                    q, g = np.array(pairs).T
                    out.setdefault(env_id, {}).setdefault(algo, {}).setdefault(which, {})[seed] = {
                        "q_pred_mean": float(q.mean()), "return_mean": float(g.mean()),
                        "overestimation_mean": float((q - g).mean()), "gamma": agent.cfg.gamma,
                        "q_bounds": [-1 / (1 - agent.cfg.gamma), 0.0] if env_id != "CartPole-v1" else [0.0, 1 / (1 - agent.cfg.gamma)],
                    }
        env.close()
    save_json(out, PROJECT_ROOT / "results" / "final" / "overestimation.json")
    for env_id, a in out.items():
        for algo, w in a.items():
            for which, s in w.items():
                print(f"{env_id:15s} {algo:4s} {which:5s} " + "  ".join(
                    f"s{k}: Q {v['q_pred_mean']:9.1f} vs G {v['return_mean']:7.1f} (bias {v['overestimation_mean']:+9.1f})"
                    for k, v in s.items()))
    plot(out)


def plot(out: dict) -> None:
    from dqn_lab.plots import COL, INK, LABEL, _save, plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for j, env_id in enumerate(ENV_IDS):
        ax = axes[j]
        for k, algo in enumerate(ALGOS):
            vals = [out[env_id][algo]["best"][s]["overestimation_mean"] for s in SEEDS]
            x = np.arange(len(SEEDS)) + (k - 0.5) * 0.36
            bars = ax.bar(x, vals, 0.33, color=COL[algo], label=LABEL[algo])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=8, color="#52514e")
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(SEEDS)), [f"seed {s}" for s in SEEDS])
        ax.set_title(env_id)
        ax.set_ylabel("mean[max_a Q(s₀,a) − G₀]  (best checkpoint)")
        ax.legend()
        ax.margins(y=0.2)
    fig.suptitle("Q-value over-estimation at the start state: prediction minus realised discounted return (20 test episodes)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    p = _save(fig, "10_q_overestimation")
    run_id = tracking.start_run("lab3-summary", "q-overestimation", {"stage": "summary"})
    client = tracking.setup_tracking()
    client.log_artifact(run_id, str(p), artifact_path="figures")
    client.log_artifact(run_id, str(PROJECT_ROOT / "results" / "final" / "overestimation.json"))
    tracking.end_run(run_id)


if __name__ == "__main__":
    main()
