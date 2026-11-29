"""Gymnasium run script: run a saved agent (or a random policy) greedily for N episodes.

    uv run python evaluate.py --checkpoint checkpoints/CartPole-v1/ddqn_selected.pt            # 100 test episodes
    uv run python evaluate.py --checkpoint checkpoints/Acrobot-v1/dqn_selected.pt --render --episodes 3
    uv run python evaluate.py --env MountainCar-v0 --random --episodes 100                     # baseline

No exploration, no optimizer, network in eval mode under torch.inference_mode -> weights never change.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dqn_lab.agents import load_agent
from dqn_lab.config import ENV_IDS, TEST_EPISODES, TEST_SEED_BASE, save_json
from dqn_lab.envs import make_env, run_episode
from dqn_lab.evaluate import evaluate_agent, evaluate_random, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--env", choices=ENV_IDS, help="needed with --random; otherwise read from the checkpoint")
    ap.add_argument("--random", action="store_true", help="uniform-random policy baseline")
    ap.add_argument("--episodes", type=int, default=TEST_EPISODES)
    ap.add_argument("--seed-base", type=int, default=TEST_SEED_BASE)
    ap.add_argument("--render", action="store_true", help="open a window (render_mode='human')")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, help="write per-episode results to this JSON")
    args = ap.parse_args()

    if args.random:
        if not args.env:
            ap.error("--random needs --env")
        res = evaluate_random(args.env, args.episodes, args.seed_base)
        env_id = args.env
    else:
        if not args.checkpoint:
            ap.error("--checkpoint is required unless --random")
        agent = load_agent(args.checkpoint, args.device)
        env_id = agent.cfg.env_id
        if args.render:
            env = make_env(env_id, render_mode="human")
            rewards, lengths = [], []
            with torch.inference_mode():
                for i in range(args.episodes):
                    r, n = run_episode(env, agent.greedy_action, seed=args.seed_base + i)
                    rewards.append(r)
                    lengths.append(n)
                    print(f"episode {i}: return {r:.1f}, {n} steps")
            env.close()
            res = summarize(rewards, lengths, 0.0, args.seed_base)
        else:
            res = evaluate_agent(agent, env_id, args.episodes, args.seed_base)
    print(f"{env_id}: {res['episodes']} episodes | return {res['reward_mean']:.2f} ± {res['reward_std']:.2f} "
          f"[{res['reward_min']:.0f}, {res['reward_max']:.0f}] | duration {res['length_mean']:.1f} ± {res['length_std']:.1f} "
          f"steps [{res['length_min']}, {res['length_max']}] | {res['duration_s']:.2f}s")
    if args.out:
        save_json(res, args.out)


if __name__ == "__main__":
    main()
