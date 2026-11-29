"""Hyper-parameter experiments (MLflow replacement for WandB Sweeps).

Two complementary studies over the five assignment hyper-parameters
(gamma, eps_decay, lr, memory_size, batch_size):

* **OFAT** (one-factor-at-a-time): vary one HP over a grid while the other four stay at the
  base value, several seeds each. Answers "what is the effect of each hyper-parameter" and gives
  a paired DQN-vs-DDQN comparison under identical settings.
* **Optuna** (TPE, all five HPs jointly): finds the best setup per (env, algo). Each trial is a
  nested MLflow run under a study parent run.

Objective (both studies): mean return of the selected (best-validation) checkpoint over 20 greedy
episodes on held-out seeds 20_000-20_019. The 100-episode test set (seeds 1_000_000+) is never
used for selection.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

import numpy as np
from mlflow.entities import Metric

from . import tracking
from .config import (
    HPO_EPISODES,
    HPO_SEED_BASE,
    PROJECT_ROOT,
    STUDIED_HPARAMS,
    base_config,
    ofat_grid,
    optuna_space,
    save_json,
)
from .evaluate import evaluate_agent
from .parallel import make_pool, run_all, train_job
from .storage import save_result

RESULTS = PROJECT_ROOT / "results"


def hpo_post(result: dict) -> dict:
    """Runs in the worker after training: score the selected checkpoint on the HPO seeds."""
    from .trainer import agent_from_state

    agent = agent_from_state(result, "best")
    res = evaluate_agent(agent, result["config"]["env_id"], HPO_EPISODES, HPO_SEED_BASE)
    ev = result["evals"]["reward_mean"]
    return {"hpo": {"objective": res["reward_mean"], "objective_std": res["reward_std"],
                    "objective_length_mean": res["length_mean"],
                    "val_auc": float(np.mean(ev)) if ev else float("nan")}}


def _hpo_metrics(result: dict) -> list[Metric]:
    h = result["hpo"]
    return [Metric(f"hpo/{k}", float(v), tracking._now(), 0) for k, v in h.items() if not math.isnan(float(v))]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# ----------------------------------------------------------------------------- OFAT
def run_ofat(envs, algos, seeds, workers: int, device: str = "cpu") -> None:
    jobs, meta = [], {}
    parents: dict[tuple[str, str], str] = {}
    for env_id in envs:
        grid = ofat_grid(env_id)
        for algo in algos:
            parents[(env_id, algo)] = tracking.start_run(
                f"{env_id}/hparam-ofat", f"ofat-{algo}",
                {"algo": algo, "env_id": env_id, "stage": "hparam-ofat", "kind": "parent"},
            )
            base = base_config(env_id, algo, device=device)
            seen = set()
            for hp in STUDIED_HPARAMS:
                for value in grid[hp]:
                    is_base = getattr(base, hp) == value
                    label = "base" if is_base else f"{hp}={_fmt(value)}"
                    for seed in seeds:
                        key = (env_id, algo, label, seed)
                        if key in seen:
                            continue
                        seen.add(key)
                        cfg = base.with_overrides(**{hp: value}, seed=seed)
                        meta[key] = {"hp": None if is_base else hp, "value": value}
                        jobs.append((key, train_job, (cfg.to_dict(), False, hpo_post)))
    jobs.sort(key=lambda j: -j[2][0]["total_steps"] * (1 + j[2][0]["batch_size"] / 512))  # longest first
    print(f"OFAT: {len(jobs)} runs on {workers} workers", flush=True)
    t0 = time.perf_counter()
    done = [0]

    def on_done(key, result):
        env_id, algo, label, seed = key
        m = meta[key]
        result["ofat"] = {"label": label, "hp": m["hp"], "value": m["value"], "seed": seed}
        save_result(result, RESULTS / "ofat" / env_id / algo / f"{label}_seed{seed}.json")
        tracking.log_training_run(
            f"{env_id}/hparam-ofat", f"{algo}-{label}-s{seed}", result,
            tags={"algo": algo, "env_id": env_id, "stage": "hparam-ofat", "seed": seed,
                  "hp_studied": m["hp"] or "base", "hp_value": _fmt(m["value"]), "label": label},
            parent_run_id=parents[(env_id, algo)], max_points=150, extra_metrics=_hpo_metrics(result),
        )
        done[0] += 1
        print(f"[{done[0]}/{len(jobs)} {time.perf_counter() - t0:6.0f}s] {env_id} {algo} {label} s{seed}: "
              f"objective {result['hpo']['objective']:.1f}  train {result['timing']['train_time_s']:.0f}s", flush=True)

    run_all(jobs, workers, on_done)
    for rid in parents.values():
        tracking.end_run(rid)


# ----------------------------------------------------------------------------- Optuna
def run_optuna(envs, algos, n_trials: int, workers: int, seed: int = 0, device: str = "cpu") -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{(RESULTS / 'optuna' / 'optuna.db').as_posix()}"
    (RESULTS / "optuna").mkdir(parents=True, exist_ok=True)
    studies = {}
    for env_id in envs:
        for algo in algos:
            name = f"{env_id}-{algo}"
            study = optuna.create_study(
                study_name=name, storage=storage, direction="maximize", load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=8, constant_liar=True, multivariate=True),
            )
            # enqueue the base configuration as trial 0 so TPE starts from a known-good point
            if len(study.trials) == 0:
                b = base_config(env_id, algo)
                study.enqueue_trial({hp: getattr(b, hp) for hp in STUDIED_HPARAMS})
            parent = tracking.start_run(
                f"{env_id}/hparam-optuna", f"optuna-{algo}",
                {"algo": algo, "env_id": env_id, "stage": "hparam-optuna", "kind": "parent",
                 "sampler": "TPE(multivariate, constant_liar)", "n_trials": n_trials},
            )
            done_n = sum(t.state.is_finished() for t in study.trials)
            studies[(env_id, algo)] = {"study": study, "parent": parent, "remaining": max(0, n_trials - done_n), "inflight": 0}

    slots_per_study = max(1, math.ceil(workers / len(studies)))
    total = sum(s["remaining"] for s in studies.values())
    print(f"Optuna: {len(studies)} studies, {total} trials, {workers} workers ({slots_per_study} per study)", flush=True)
    t0 = time.perf_counter()
    finished = 0
    with make_pool(workers) as pool:
        futures = {}

        def fill():
            for key, s in studies.items():
                while s["remaining"] > 0 and s["inflight"] < slots_per_study and len(futures) < workers:
                    trial = s["study"].ask()
                    params = optuna_space(trial, key[0])
                    cfg = base_config(key[0], key[1], seed=seed, device=device, **params)
                    futures[pool.submit(train_job, cfg.to_dict(), False, hpo_post)] = (key, trial, params)
                    s["remaining"] -= 1
                    s["inflight"] += 1

        fill()
        while futures:
            done, _ = wait(list(futures), return_when=FIRST_COMPLETED)
            for f in done:
                key, trial, params = futures.pop(f)
                s = studies[key]
                s["inflight"] -= 1
                try:
                    result = f.result()
                except Exception as e:  # keep the study going; record failure
                    s["study"].tell(trial, state=optuna.trial.TrialState.FAIL)
                    print("trial failed:", key, trial.number, repr(e), flush=True)
                    continue
                obj = result["hpo"]["objective"]
                s["study"].tell(trial, obj)
                env_id, algo = key
                result["optuna"] = {"trial": trial.number, "params": params}
                save_result(result, RESULTS / "optuna" / env_id / algo / f"trial{trial.number:03d}.json")
                tracking.log_training_run(
                    f"{env_id}/hparam-optuna", f"{algo}-trial{trial.number:03d}", result,
                    tags={"algo": algo, "env_id": env_id, "stage": "hparam-optuna", "seed": seed,
                          "optuna_trial": trial.number},
                    parent_run_id=s["parent"], max_points=150, extra_metrics=_hpo_metrics(result),
                )
                finished += 1
                print(f"[{finished}/{total} {time.perf_counter() - t0:6.0f}s] {env_id} {algo} trial {trial.number}: "
                      f"{obj:8.2f}  {params}", flush=True)
            fill()

    return {key: _finish_study(key, s) for key, s in studies.items()}


def _finish_study(key, s) -> dict:
    import optuna
    from optuna.visualization import matplotlib as ovm
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env_id, algo = key
    study = s["study"]
    out_dir = RESULTS / "optuna" / env_id / algo
    out_dir.mkdir(parents=True, exist_ok=True)
    df = study.trials_dataframe()
    df.to_csv(out_dir / "trials.csv", index=False)
    best = study.best_trial
    files = [out_dir / "trials.csv"]
    try:
        importances = _importances(study)
    except Exception:
        importances = {}
    for name, fn in (("optimization_history", ovm.plot_optimization_history),
                     ("param_importances", ovm.plot_param_importances),
                     ("slice", ovm.plot_slice)):
        try:
            ax = fn(study)
            fig = (ax.flat[0] if hasattr(ax, "flat") else ax).figure
            fig.suptitle(f"{env_id} {algo.upper()} – Optuna {name.replace('_', ' ')}")
            fig.set_size_inches(12 if name == "slice" else 7, 4.5)
            fig.tight_layout()
            p = out_dir / f"{name}.png"
            fig.savefig(p, dpi=110)
            plt.close(fig)
            files.append(p)
        except Exception as e:
            print("plot failed", name, e)
    summary = {"best_value": best.value, "best_trial": best.number, "best_params": best.params,
               "n_trials": len(df), "importances": importances}
    save_json(summary, out_dir / "summary.json")
    files.append(out_dir / "summary.json")

    client = tracking.setup_tracking()
    from mlflow.entities import Param

    tracking.log_batch(
        client, s["parent"],
        metrics=[Metric("best/objective", float(best.value), tracking._now(), 0), Metric("best/trial", float(best.number), tracking._now(), 0)]
        + [Metric(f"importance/{k}", float(v), tracking._now(), 0) for k, v in importances.items()],
        params=[Param(f"best_{k}", str(v)) for k, v in best.params.items()],
    )
    for f in files:
        client.log_artifact(s["parent"], str(f))
    tracking.end_run(s["parent"])
    return summary


# ----------------------------------------------------------------------------- confirmation
def run_confirm(envs, algos, top_k: int, seeds, workers: int, device: str = "cpu") -> dict:
    """Re-train the top-k Optuna configurations and the base configuration on fresh seeds and pick
    the configuration with the best *mean* objective (single-seed Optuna scores are noisy)."""
    import optuna

    storage = f"sqlite:///{(RESULTS / 'optuna' / 'optuna.db').as_posix()}"
    candidates: dict = {}
    jobs = []
    for env_id in envs:
        for algo in algos:
            study = optuna.load_study(study_name=f"{env_id}-{algo}", storage=storage)
            done = sorted([t for t in study.trials if t.value is not None], key=lambda t: -t.value)
            b = base_config(env_id, algo)
            cands = {"base": {hp: getattr(b, hp) for hp in STUDIED_HPARAMS}}
            for t in done:
                params = {hp: t.params[hp] for hp in STUDIED_HPARAMS}
                if len([k for k in cands if k != "base"]) >= top_k:
                    break
                if all(np.isclose(float(params[h]), float(cands["base"][h])) for h in STUDIED_HPARAMS):
                    continue  # trial 0 (the enqueued base) is already a candidate
                cands[f"trial{t.number:03d}"] = params
            candidates[(env_id, algo)] = cands
            for name, params in cands.items():
                for seed in seeds:
                    cfg = base_config(env_id, algo, seed=seed, device=device, **params)
                    jobs.append(((env_id, algo, name, seed), train_job, (cfg.to_dict(), False, hpo_post)))
    jobs.sort(key=lambda j: -j[2][0]["total_steps"] * (1 + j[2][0]["batch_size"] / 512))
    parents = {k: tracking.start_run(f"{k[0]}/hparam-confirm", f"confirm-{k[1]}",
                                     {"algo": k[1], "env_id": k[0], "stage": "hparam-confirm", "kind": "parent"})
               for k in candidates}
    scores: dict = defaultdict(list)
    print(f"confirm: {len(jobs)} runs on {workers} workers", flush=True)
    t0 = time.perf_counter()

    def on_done(key, result):
        env_id, algo, name, seed = key
        result["confirm"] = {"candidate": name, "seed": seed}
        save_result(result, RESULTS / "confirm" / env_id / algo / f"{name}_seed{seed}.json")
        tracking.log_training_run(
            f"{env_id}/hparam-confirm", f"{algo}-{name}-s{seed}", result,
            tags={"algo": algo, "env_id": env_id, "stage": "hparam-confirm", "seed": seed, "candidate": name},
            parent_run_id=parents[(env_id, algo)], max_points=150, extra_metrics=_hpo_metrics(result),
        )
        scores[(env_id, algo, name)].append(result["hpo"]["objective"])
        print(f"[{sum(map(len, scores.values()))}/{len(jobs)} {time.perf_counter() - t0:5.0f}s] {env_id} {algo} {name} "
              f"s{seed}: {result['hpo']['objective']:.1f}", flush=True)

    run_all(jobs, workers, on_done)
    out = {}
    for (env_id, algo), cands in candidates.items():
        table = {n: {"params": p, "scores": scores[(env_id, algo, n)], "mean": float(np.mean(scores[(env_id, algo, n)])),
                     "std": float(np.std(scores[(env_id, algo, n)]))} for n, p in cands.items()}
        best = max(table, key=lambda n: (table[n]["mean"], n == "base"))
        out[(env_id, algo)] = {"best": best, "table": table}
        save_json({"best": best, "candidates": table}, RESULTS / "confirm" / env_id / algo / "summary.json")
        client = tracking.setup_tracking()
        from mlflow.entities import Param

        tracking.log_batch(client, parents[(env_id, algo)],
                           metrics=[Metric(f"mean_objective/{n}", v["mean"], tracking._now(), 0) for n, v in table.items()],
                           params=[Param("selected_candidate", best)] + [Param(f"selected_{k}", str(v)) for k, v in table[best]["params"].items()])
        tracking.end_run(parents[(env_id, algo)])
        print(f"{env_id} {algo}: selected {best} " + "  ".join(f"{n}={v['mean']:.1f}±{v['std']:.1f}" for n, v in table.items()))
    return out


def _importances(study) -> dict:
    import optuna

    ev = optuna.importance.FanovaImportanceEvaluator(seed=0)
    return {k: float(v) for k, v in optuna.importance.get_param_importances(study, evaluator=ev).items()}


def recompute_importances(envs, algos) -> None:
    """(Re)compute fANOVA importances of finished studies, update summary.json and the MLflow parent run."""
    import optuna
    from mlflow.entities import Param  # noqa: F401  (kept for symmetry with other loggers)

    storage = f"sqlite:///{(RESULTS / 'optuna' / 'optuna.db').as_posix()}"
    client = tracking.setup_tracking()
    for env_id in envs:
        exp_id = tracking.get_experiment_id(f"{env_id}/hparam-optuna")
        for algo in algos:
            study = optuna.load_study(study_name=f"{env_id}-{algo}", storage=storage)
            imp = _importances(study)
            p = RESULTS / "optuna" / env_id / algo / "summary.json"
            s = json.loads(p.read_text(encoding="utf-8"))
            s["importances"] = imp
            save_json(s, p)
            parents = client.search_runs([exp_id], f"tags.kind = 'parent' and tags.algo = '{algo}'",
                                         order_by=["attributes.start_time DESC"], max_results=1)
            if parents:
                tracking.log_batch(client, parents[0].info.run_id,
                                   metrics=[Metric(f"importance/{k}", v, tracking._now(), 0) for k, v in imp.items()])
            print(env_id, algo, {k: round(v, 3) for k, v in imp.items()})
