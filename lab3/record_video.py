"""Record a trained agent with Gymnasium's RecordVideo wrapper.

    uv run python record_video.py --checkpoint checkpoints/CartPole-v1/ddqn_selected.pt
    uv run python record_video.py --checkpoint checkpoints/MountainCar-v0/dqn_selected.pt --out videos/mc.mp4 --seed 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dqn_lab.agents import load_agent
from dqn_lab.config import PROJECT_ROOT, TEST_SEED_BASE
from dqn_lab.video import record_agent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=TEST_SEED_BASE)
    args = ap.parse_args()
    agent = load_agent(args.checkpoint)
    out = args.out or PROJECT_ROOT / "videos" / f"{agent.cfg.env_id}_{agent.cfg.algo}.mp4"
    info = record_agent(agent, agent.cfg.env_id, out, args.seed)
    print(f"recorded {info['path']} ({info['size_kb']:.0f} KB): return {info['return']:.1f}, {info['length']} steps")


if __name__ == "__main__":
    main()
