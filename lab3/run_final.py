"""Train + test the selected configurations (3 envs × DQN/DDQN × 3 seeds), record videos.

    uv run python run_final.py                                  # uses results/best_configs.json
    uv run python run_final.py --envs CartPole-v1 --seeds 100   # subset

Outputs: results/final/**, checkpoints/**, videos/*.mp4, MLflow experiments <env>/final.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dqn_lab.config import ALGOS, ENV_IDS, PROJECT_ROOT, load_json
from dqn_lab.final import find_final_run_ids, run_final, select_and_package
from dqn_lab.parallel import default_workers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=PROJECT_ROOT / "results" / "best_configs.json")
    ap.add_argument("--envs", nargs="+", default=list(ENV_IDS), choices=ENV_IDS)
    ap.add_argument("--algos", nargs="+", default=list(ALGOS), choices=ALGOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[100, 101, 102])
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--package-only", action="store_true",
                    help="skip training; select, verify, record videos and log models for existing final runs")
    args = ap.parse_args()
    best = load_json(args.config)["best_configs"]
    if args.package_only:
        run_ids = find_final_run_ids(args.envs, args.algos, args.seeds)
    else:
        run_ids = run_final(best, args.envs, args.algos, args.seeds, args.workers, args.device)
    select_and_package(args.envs, args.algos, args.seeds, run_ids)


if __name__ == "__main__":
    main()
