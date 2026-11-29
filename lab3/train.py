"""Train one DQN/DDQN agent, evaluate it, save checkpoints and log everything to MLflow.

Examples
--------
    uv run python train.py --env CartPole-v1 --algo ddqn --seed 0
    uv run python train.py --env MountainCar-v0 --algo dqn --set lr=0.002 gamma=0.98 --total-steps 150000
    uv run python train.py --env Acrobot-v1 --algo dqn --config results/best_configs.json
"""
from __future__ import annotations

import argparse
import ast
import time
from pathlib import Path

import torch

from dqn_lab import tracking
from dqn_lab.config import ALGOS, ENV_IDS, PROJECT_ROOT, TEST_EPISODES, TEST_SEED_BASE, base_config, load_json, save_json
from dqn_lab.evaluate import evaluate_agent
from dqn_lab.storage import save_checkpoint, save_result
from dqn_lab.trainer import agent_from_state, train


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=ENV_IDS, required=True)
    ap.add_argument("--algo", choices=ALGOS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | auto (see results/benchmark for why cpu)")
    ap.add_argument("--threads", type=int, default=1, help="torch intra-op threads (1 is fastest for these nets)")
    ap.add_argument("--total-steps", type=int)
    ap.add_argument("--config", type=Path, help="JSON with best_configs[env][algo] (from hparam_search.py)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any TrainConfig field")
    ap.add_argument("--test-episodes", type=int, default=TEST_EPISODES)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs")
    ap.add_argument("--experiment", default=None, help="MLflow experiment (default: <env>/manual)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    overrides = {}
    if args.config:
        overrides.update(load_json(args.config)["best_configs"][args.env][args.algo])
    overrides.update(parse_overrides(args.set))
    if args.total_steps:
        overrides["total_steps"] = args.total_steps
    overrides.pop("seed", None)
    cfg = base_config(args.env, args.algo, seed=args.seed, device=args.device, **overrides)
    print("config:", cfg.to_dict())

    result = train(cfg, verbose=True)
    t = result["timing"]
    print(f"trained in {t['train_time_s']:.1f}s ({t['steps_per_s']:.0f} env-steps/s, {t['updates_per_s']:.0f} updates/s); "
          f"best validation reward {result['best_val_reward']:.1f} @ step {result['best_step']}")

    run_dir = args.out / args.env / f"{args.algo}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    agent = agent_from_state(result, "best")
    test = evaluate_agent(agent, args.env, args.test_episodes, TEST_SEED_BASE)
    print(f"test ({args.test_episodes} greedy episodes): reward {test['reward_mean']:.2f} ± {test['reward_std']:.2f}, "
          f"length {test['length_mean']:.1f} ± {test['length_std']:.1f}")
    files = [
        save_result(result, run_dir / "result.json"),
        save_checkpoint(result, "best", run_dir / "best.pt"),
        save_checkpoint(result, "final", run_dir / "final.pt"),
    ]
    save_json(test, run_dir / "test_best.json")
    files.append(run_dir / "test_best.json")
    print("saved to", run_dir)

    if not args.no_mlflow:
        run_id = tracking.log_training_run(
            args.experiment or f"{args.env}/manual", f"{args.algo}-seed{args.seed}", result,
            tags={"algo": args.algo, "env_id": args.env, "stage": "manual", "seed": args.seed},
            extra_metrics=tracking.eval_metrics("test", test), artifacts=files,
        )
        print("MLflow run:", run_id)


if __name__ == "__main__":
    main()
