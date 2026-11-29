"""Pilot used to choose the *base* configuration of an environment before the HP studies.

The first MountainCar-v0 base config (lr 1e-3, gamma 0.99, memory 50k) barely solved the task
(sanity runs: -155 / -174 test return), which would make the one-factor-at-a-time study mostly
"nothing works". This pilot compares a handful of candidate base configs (3 seeds each) and is kept
for transparency. Logged to MLflow experiment "<env>/pilot" and results/pilot/.

    uv run python pilot_base_config.py --env MountainCar-v0
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from dqn_lab import tracking
from dqn_lab.config import ENV_IDS, PROJECT_ROOT, base_config, load_json, save_json
from dqn_lab.hpo import _hpo_metrics, hpo_post
from dqn_lab.parallel import default_workers, run_all, train_job
from dqn_lab.storage import save_result

CANDIDATES = {
    "MountainCar-v0": {
        "A_initial": {},
        "B_lr4e-3_g0.98_mem10k": dict(lr=4e-3, gamma=0.98, memory_size=10_000),
        "C_lr2e-3_g0.99_mem10k": dict(lr=2e-3, gamma=0.99, memory_size=10_000),
        "D_lr2e-3_g0.98_mem50k": dict(lr=2e-3, gamma=0.98, memory_size=50_000),
        "E_lr4e-3_g0.98_mem10k_eps8k": dict(lr=4e-3, gamma=0.98, memory_size=10_000, eps_decay=8_000),
        "F_lr1e-3_g0.98_mem10k_b64": dict(lr=1e-3, gamma=0.98, memory_size=10_000, batch_size=64),
        # round 2: failures above never reached the flag during training -> give exploration more room
        "G_initial_200k": dict(total_steps=200_000),
        "H_initial_200k_eps40k": dict(total_steps=200_000, eps_decay=40_000),
        "I_initial_200k_g0.995": dict(total_steps=200_000, gamma=0.995),
    }
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=ENV_IDS, default="MountainCar-v0")
    ap.add_argument("--algos", nargs="+", default=["dqn", "ddqn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--only", nargs="+", help="run only these candidate names")
    args = ap.parse_args()
    cands = {k: v for k, v in CANDIDATES[args.env].items() if not args.only or k in args.only}
    jobs = []
    for name, ov in cands.items():
        for algo in args.algos:
            for seed in args.seeds:
                cfg = base_config(args.env, algo, seed=seed, **ov)
                jobs.append(((name, algo, seed), train_job, (cfg.to_dict(), False, hpo_post)))
    out = PROJECT_ROOT / "results" / "pilot" / args.env
    scores: dict = {}
    t0 = time.perf_counter()

    def on_done(key, result):
        name, algo, seed = key
        save_result(result, out / f"{name}_{algo}_seed{seed}.json")
        tracking.log_training_run(f"{args.env}/pilot", f"{name}-{algo}-s{seed}", result,
                                  tags={"algo": algo, "env_id": args.env, "stage": "pilot", "seed": seed, "candidate": name},
                                  max_points=150, extra_metrics=_hpo_metrics(result))
        scores.setdefault(name, []).append(result["hpo"]["objective"])
        print(f"[{time.perf_counter() - t0:5.0f}s] {name} {algo} s{seed}: {result['hpo']['objective']:.1f}", flush=True)

    run_all(jobs, args.workers, on_done)
    summary = load_json(out / "summary.json") if (out / "summary.json").exists() else {}
    summary.update({n: {"mean": float(np.mean(v)), "std": float(np.std(v)), "scores": v} for n, v in scores.items()})
    save_json(summary, out / "summary.json")
    for n, s in sorted(summary.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"{n:32s} {s['mean']:8.1f} ± {s['std']:.1f}")


if __name__ == "__main__":
    main()
