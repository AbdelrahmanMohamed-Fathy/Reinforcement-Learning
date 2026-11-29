"""Hyper-parameter experiments over gamma, eps_decay, lr, memory_size and batch_size.

    uv run python hparam_search.py ofat    --seeds 0 1 2        # one-factor-at-a-time grid (effect of each HP)
    uv run python hparam_search.py optuna  --trials 24          # Optuna TPE, one nested MLflow run per trial
    uv run python hparam_search.py confirm --top 3 --seeds 1 2 3  # re-run top-3 Optuna configs + base on 3 seeds
    uv run python hparam_search.py importances                # (re)compute fANOVA importances of the studies

Results: results/{ofat,optuna,confirm}/** and MLflow experiments <env>/hparam-{ofat,optuna,confirm}.
`confirm` writes results/best_configs.json (best mean objective over seeds) used by run_final.py.
"""
from __future__ import annotations

import argparse

from dqn_lab.config import ALGOS, ENV_IDS, PROJECT_ROOT, STUDIED_HPARAMS, load_json, save_json
from dqn_lab.hpo import recompute_importances, run_confirm, run_ofat, run_optuna
from dqn_lab.parallel import default_workers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["ofat", "optuna", "confirm", "importances"])
    ap.add_argument("--envs", nargs="+", default=list(ENV_IDS), choices=ENV_IDS)
    ap.add_argument("--algos", nargs="+", default=list(ALGOS), choices=ALGOS)
    ap.add_argument("--seeds", nargs="+", type=int, help="training seeds (ofat default 0 1 2, confirm default 1 2 3)")
    ap.add_argument("--trials", type=int, default=24, help="Optuna trials per (env, algo)")
    ap.add_argument("--top", type=int, default=3, help="confirm: number of Optuna configs to re-run")
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.mode == "importances":
        recompute_importances(args.envs, args.algos)
        return
    if args.mode == "ofat":
        run_ofat(args.envs, args.algos, args.seeds or [0, 1, 2], args.workers, args.device)
        return

    path = PROJECT_ROOT / "results" / "best_configs.json"
    data = load_json(path) if path.exists() else {"best_configs": {}, "source": {}}
    if args.mode == "optuna":
        summaries = run_optuna(args.envs, args.algos, args.trials, args.workers, device=args.device)
        for (env_id, algo), s in summaries.items():
            print(f"{env_id} {algo}: best {s['best_value']:.2f} (trial {s['best_trial']}) {s['best_params']}")
        return

    out = run_confirm(args.envs, args.algos, args.top, args.seeds or [1, 2, 3], args.workers, args.device)
    for (env_id, algo), r in out.items():
        best = r["table"][r["best"]]
        data["best_configs"].setdefault(env_id, {})[algo] = {k: best["params"][k] for k in STUDIED_HPARAMS}
        data["source"].setdefault(env_id, {})[algo] = {
            "candidate": r["best"], "mean_objective": best["mean"], "std_objective": best["std"],
            "seeds": args.seeds or [1, 2, 3],
            "all_candidates": {n: {"mean": v["mean"], "std": v["std"]} for n, v in r["table"].items()},
        }
    save_json(data, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
