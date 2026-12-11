"""Final experiments: train the selected configuration of DQN and DDQN on every environment with
fresh seeds, test each agent for 100 greedy episodes, save checkpoints, record videos, and log
everything (incl. PyTorch models) to MLflow."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import gymnasium as gym
import mlflow
import numpy as np

from . import tracking
from .agents import load_agent
from .config import (
    HPO_EPISODES,
    HPO_SEED_BASE,
    PROJECT_ROOT,
    STANDARD_RUNS,
    STANDARD_SETTINGS,
    TEST_EPISODES,
    TEST_SEED_BASE,
    base_config,
    load_json,
    save_json,
)
from .evaluate import evaluate_agent, evaluate_random
from .parallel import run_all, train_job
from .storage import save_checkpoint, save_result
from .video import record_agent

RESULTS = PROJECT_ROOT / "results" / "final"
CKPT = PROJECT_ROOT / "checkpoints"
VIDEOS = PROJECT_ROOT / "videos"


def final_post(result: dict) -> dict:
    """Worker-side: validation score for model selection + 100-episode tests of best and final nets."""
    from .trainer import agent_from_state

    env_id = result["config"]["env_id"]
    out = {}
    best = agent_from_state(result, "best")
    out["selection"] = evaluate_agent(best, env_id, HPO_EPISODES, HPO_SEED_BASE)
    out["test_best"] = evaluate_agent(best, env_id, TEST_EPISODES, TEST_SEED_BASE)
    out["test_final"] = evaluate_agent(
        agent_from_state(result, "final"), env_id, TEST_EPISODES, TEST_SEED_BASE
    )
    return out


def run_final(
    best_configs: dict, envs, algos, seeds, workers: int, device: str = "cpu"
) -> dict:
    jobs = []
    for env_id in envs:
        for algo in algos:
            hp = (
                STANDARD_SETTINGS
                if (env_id, algo) in STANDARD_RUNS
                else best_configs[env_id][algo]
            )
            for seed in seeds:
                cfg = base_config(env_id, algo, seed=seed, device=device, **hp)
                jobs.append(
                    (
                        (env_id, algo, seed),
                        train_job,
                        (cfg.to_dict(), False, final_post),
                    )
                )
    print(f"final: {len(jobs)} runs on {workers} workers", flush=True)
    run_ids: dict = {}
    t0 = time.perf_counter()

    def on_done(key, result):
        env_id, algo, seed = key
        d = RESULTS / env_id / algo
        save_result(result, d / f"seed{seed}.json")
        ckpts = [
            save_checkpoint(
                result, "best", CKPT / env_id / algo / f"seed{seed}_best.pt"
            ),
            save_checkpoint(
                result, "final", CKPT / env_id / algo / f"seed{seed}_final.pt"
            ),
        ]
        extra = (
            tracking.eval_metrics("test_best", result["test_best"])
            + tracking.eval_metrics("test_final", result["test_final"])
            + [
                tracking.Metric(
                    "selection/reward_mean",
                    result["selection"]["reward_mean"],
                    tracking._now(),
                    0,
                )
            ]
        )
        run_ids[key] = tracking.log_training_run(
            f"{env_id}/final",
            f"{algo}-seed{seed}",
            result,
            tags={
                "algo": algo,
                "env_id": env_id,
                "stage": "final",
                "seed": seed,
                "setting": "standard" if (env_id, algo) in STANDARD_RUNS else "tuned",
            },
            extra_metrics=extra,
            artifacts=[d / f"seed{seed}.json", *ckpts],
            end=False,
        )
        tb = result["test_best"]
        print(
            f"[{len(run_ids)}/{len(jobs)} {time.perf_counter() - t0:5.0f}s] {env_id} {algo} seed {seed}: "
            f"test reward {tb['reward_mean']:.1f}±{tb['reward_std']:.1f}  len {tb['length_mean']:.1f}±{tb['length_std']:.1f}  "
            f"train {result['timing']['train_time_s']:.0f}s",
            flush=True,
        )

    run_all(jobs, workers, on_done)
    return run_ids


def find_final_run_ids(envs, algos, seeds) -> dict:
    """Latest MLflow run of each (env, algo, seed) in the ``<env>/final`` experiments."""
    client = tracking.setup_tracking()
    out = {}
    for env_id in envs:
        exp_id = tracking.get_experiment_id(f"{env_id}/final")
        runs = client.search_runs(
            [exp_id], "tags.stage = 'final'", order_by=["attributes.start_time DESC"]
        )
        for r in runs:
            key = (env_id, r.data.tags.get("algo"), int(r.data.tags.get("seed", -1)))
            if key[1] in algos and key[2] in seeds and key not in out:
                out[key] = r.info.run_id
    return out


def select_and_package(envs, algos, seeds, run_ids: dict) -> dict:
    """Pick one agent per (env, algo) by the *validation* score (never the test score), copy its
    checkpoint, verify it reloads, record its video and log model + video to its MLflow run.
    Every (env, algo) is treated the same here, including those trained under STANDARD_SETTINGS."""
    from .storage import load_result

    tracking.setup_tracking()
    summary_path = RESULTS / "summary.json"
    # merge, so that re-running a subset (e.g. --envs MountainCar-v0 --algos dqn) keeps the rest
    summary = load_json(summary_path) if summary_path.exists() else {}
    for env_id in envs:
        time_limit = gym.spec(env_id).max_episode_steps
        rnd = evaluate_random(env_id, TEST_EPISODES, TEST_SEED_BASE)
        summary.setdefault(env_id, {})["random"] = {
            k: v for k, v in rnd.items() if k not in ("rewards", "lengths")
        }
        for algo in algos:
            standard = (
                env_id,
                algo,
            ) in STANDARD_RUNS  # only affects the label in the summary
            res = {
                s: load_result(RESULTS / env_id / algo / f"seed{s}.json") for s in seeds
            }
            sel = max(seeds, key=lambda s: (res[s]["selection"]["reward_mean"], -s))
            src = CKPT / env_id / algo / f"seed{sel}_best.pt"
            dst = CKPT / env_id / f"{algo}_selected.pt"
            shutil.copyfile(src, dst)

            agent = load_agent(dst)  # verifies the checkpoint loads
            check = evaluate_agent(agent, env_id, 5, TEST_SEED_BASE)
            ok = np.allclose(check["rewards"], res[sel]["test_best"]["rewards"][:5])
            vid = record_agent(
                agent, env_id, VIDEOS / f"{env_id}_{algo}.mp4", seed=TEST_SEED_BASE
            )

            run_id = run_ids.get((env_id, algo, sel))
            if run_id:
                with mlflow.start_run(run_id=run_id):
                    mlflow.set_tags({"selected": "true"})
                    mlflow.log_artifact(vid["path"], artifact_path="video")
                    example = np.zeros((1, agent.obs_dim), dtype=np.float32)
                    mlflow.pytorch.log_model(
                        agent.q, name="q_network", input_example=example
                    )
            for s, rid in run_ids.items():
                if s[0] == env_id and s[1] == algo:
                    tracking.end_run(rid)

            def agg(key, field):
                return [res[s][key][field] for s in seeds]

            def flag_count(
                lengths,
            ):  # episodes that ended before the time limit = reached the goal
                return int(sum(n < time_limit for n in lengths))

            summary[env_id][algo] = {
                "setting": "standard" if standard else "tuned",
                "selected_seed": sel,
                "checkpoint": str(dst.relative_to(PROJECT_ROOT)),
                "checkpoint_reload_matches_test": bool(ok),
                "video": {
                    **vid,
                    "path": str(Path(vid["path"]).relative_to(PROJECT_ROOT)),
                },
                "config": res[sel]["config"],
                "per_seed": {
                    s: {
                        "test_best_reward_mean": res[s]["test_best"]["reward_mean"],
                        "test_best_reward_std": res[s]["test_best"]["reward_std"],
                        "test_best_length_mean": res[s]["test_best"]["length_mean"],
                        "test_best_length_std": res[s]["test_best"]["length_std"],
                        "test_final_reward_mean": res[s]["test_final"]["reward_mean"],
                        "test_final_reward_std": res[s]["test_final"]["reward_std"],
                        "test_final_length_mean": res[s]["test_final"]["length_mean"],
                        "selection_reward_mean": res[s]["selection"]["reward_mean"],
                        "best_val_reward": res[s]["best_val_reward"],
                        "best_step": res[s]["best_step"],
                        "train_time_s": res[s]["timing"]["train_time_s"],
                        "steps_per_s": res[s]["timing"]["steps_per_s"],
                        "updates_per_s": res[s]["timing"]["updates_per_s"],
                        "test_eval_duration_s": res[s]["test_best"]["duration_s"],
                        "n_episodes": res[s]["timing"]["n_episodes"],
                        "training_episodes_reaching_goal": flag_count(
                            res[s]["episodes"]["length"]
                        ),
                        "test_best_episodes_reaching_goal": flag_count(
                            res[s]["test_best"]["lengths"]
                        ),
                    }
                    for s in seeds
                },
                "across_seeds": {
                    "test_best_reward_mean": float(
                        np.mean(agg("test_best", "reward_mean"))
                    ),
                    "test_best_reward_mean_std": float(
                        np.std(agg("test_best", "reward_mean"))
                    ),
                    "test_final_reward_mean": float(
                        np.mean(agg("test_final", "reward_mean"))
                    ),
                    "test_final_reward_mean_std": float(
                        np.std(agg("test_final", "reward_mean"))
                    ),
                    "train_time_s": float(np.mean(agg("timing", "train_time_s"))),
                    "train_time_s_std": float(np.std(agg("timing", "train_time_s"))),
                    "pooled_test_best_reward_std": float(
                        np.std(sum((res[s]["test_best"]["rewards"] for s in seeds), []))
                    ),
                    "pooled_test_best_length_mean": float(
                        np.mean(
                            sum((res[s]["test_best"]["lengths"] for s in seeds), [])
                        )
                    ),
                    "pooled_test_best_length_std": float(
                        np.std(sum((res[s]["test_best"]["lengths"] for s in seeds), []))
                    ),
                },
                "selected_test": {
                    k: v
                    for k, v in res[sel]["test_best"].items()
                    if k not in ("rewards", "lengths")
                },
            }
            print(
                f"{env_id} {algo} ({'standard' if standard else 'tuned'} settings): selected seed {sel}, reload ok={ok}, "
                f"test reached the goal in {flag_count(res[sel]['test_best']['lengths'])}/{TEST_EPISODES}, "
                f"video {vid['size_kb']:.0f} KB (return {vid['return']:.0f}, {vid['length']} steps)",
                flush=True,
            )
    save_json(summary, summary_path)
    return summary
