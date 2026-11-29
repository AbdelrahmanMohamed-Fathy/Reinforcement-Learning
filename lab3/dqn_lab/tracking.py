"""MLflow tracking (replacement for Weights & Biases).

* Tracking store : ``sqlite:///<lab3>/mlflow.db`` (local, no account needed)
* Artifacts      : ``<lab3>/mlartifacts/<experiment_id>/<run_id>/artifacts``
* Experiments    : ``<env_id>/<stage>`` (stage = hparam-ofat | hparam-optuna | final), plus
                   ``lab3-smoke-test``, ``lab3-device-benchmark``, ``lab3-summary``
* Runs           : one per training run; tags ``algo``, ``env_id``, ``stage``, ``seed``

All logging happens in the parent process (workers only compute), so SQLite has a single writer.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

from .config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "mlflow.db"
ARTIFACT_ROOT = PROJECT_ROOT / "mlartifacts"
TRACKING_URI = f"sqlite:///{DB_PATH.as_posix()}"


def setup_tracking() -> MlflowClient:
    os.environ.setdefault("MLFLOW_ENABLE_ASYNC_LOGGING", "false")
    mlflow.set_tracking_uri(TRACKING_URI)
    return MlflowClient(TRACKING_URI)


def get_experiment_id(name: str) -> str:
    client = setup_tracking()
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name, artifact_location=ARTIFACT_ROOT.as_uri() + "/" + _safe(name))


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def _now() -> int:
    return int(time.time() * 1000)


def _finite(x: float) -> bool:
    return x is not None and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def _downsample_idx(n: int, max_points: int | None) -> np.ndarray:
    if max_points is None or n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def log_batch(client: MlflowClient, run_id: str, metrics=(), params=(), tags=()) -> None:
    metrics, params, tags = list(metrics), list(params), list(tags)
    for i in range(0, max(len(metrics), 1), 1000):
        client.log_batch(run_id, metrics=metrics[i : i + 1000],
                         params=params if i == 0 else [], tags=tags if i == 0 else [])


def config_params(cfg: dict) -> list[Param]:
    return [Param(k, str(v)) for k, v in cfg.items()]


def training_metrics(result: dict, max_points: int | None = None, ts: int = 0) -> list[Metric]:
    """Per-episode training curves (x = env step) + validation + resource metrics + summaries."""
    ts = ts or _now()
    out: list[Metric] = []
    ep = result["episodes"]
    rewards = np.asarray(ep["reward"], dtype=float)
    ma = np.array([rewards[max(0, i - 19) : i + 1].mean() for i in range(len(rewards))]) if len(rewards) else rewards
    for i in _downsample_idx(len(rewards), max_points):
        s = int(ep["end_step"][i])
        out += [
            Metric("train/episode_reward", float(rewards[i]), ts, s),
            Metric("train/episode_reward_ma20", float(ma[i]), ts, s),
            Metric("train/episode_length", float(ep["length"][i]), ts, s),
            Metric("train/epsilon", float(ep["epsilon"][i]), ts, s),
        ]
        if _finite(ep["loss"][i]):
            out.append(Metric("train/loss", float(ep["loss"][i]), ts, s))
    ev = result["evals"]
    for j, s in enumerate(ev["step"]):
        out += [
            Metric("val/reward_mean", float(ev["reward_mean"][j]), ts, int(s)),
            Metric("val/reward_std", float(ev["reward_std"][j]), ts, int(s)),
            Metric("val/length_mean", float(ev["length_mean"][j]), ts, int(s)),
        ]
    for snap in result["resources"]["history"]:
        s = int(snap.get("step", 0))
        out += [Metric(k, float(v), ts, s) for k, v in snap.items() if k != "step"]
    out += summary_metrics(result, ts)
    return out


def summary_metrics(result: dict, ts: int = 0) -> list[Metric]:
    ts = ts or _now()
    t = result["timing"]
    ep = result["episodes"]
    last = ep["reward"][-20:] if ep["reward"] else [float("nan")]
    vals = {
        "summary/train_time_s": t["train_time_s"],
        "summary/validation_time_s": t["validation_time_s"],
        "summary/wall_time_s": t["wall_time_s"],
        "summary/env_steps_per_s": t["steps_per_s"],
        "summary/updates_per_s": t["updates_per_s"],
        "summary/n_episodes": t["n_episodes"],
        "summary/best_val_reward": result["best_val_reward"],
        "summary/best_step": result["best_step"],
        "summary/final_val_reward": result["evals"]["reward_mean"][-1],
        "summary/train_reward_last20": float(np.mean(last)),
    }
    vals.update({f"summary/{k}": v for k, v in result["resources"]["summary"].items()})
    return [Metric(k, float(v), ts, 0) for k, v in vals.items() if _finite(float(v))]


def eval_metrics(prefix: str, res: dict, ts: int = 0) -> list[Metric]:
    """Per-episode test returns/durations (x = test episode index) + aggregate stats."""
    ts = ts or _now()
    out = []
    for i, (r, n) in enumerate(zip(res["rewards"], res["lengths"])):
        out += [Metric(f"{prefix}/episode_reward", float(r), ts, i), Metric(f"{prefix}/episode_length", float(n), ts, i)]
    for k in ("reward_mean", "reward_std", "reward_min", "reward_max", "length_mean", "length_std",
              "length_min", "length_max", "duration_s"):
        out.append(Metric(f"{prefix}/{k}", float(res[k]), ts, 0))
    return out


def start_run(experiment: str, run_name: str, tags: dict[str, Any], parent_run_id: str | None = None) -> str:
    client = setup_tracking()
    exp_id = get_experiment_id(experiment)
    t = {k: str(v) for k, v in tags.items()}
    if parent_run_id:
        t["mlflow.parentRunId"] = parent_run_id  # how MLflow represents nested runs
    run = client.create_run(exp_id, run_name=run_name, tags=t)
    return run.info.run_id


def end_run(run_id: str, status: str = "FINISHED") -> None:
    setup_tracking().set_terminated(run_id, status)


def log_training_run(
    experiment: str,
    run_name: str,
    result: dict,
    tags: dict[str, Any],
    parent_run_id: str | None = None,
    max_points: int | None = None,
    extra_metrics: list[Metric] | None = None,
    artifacts: list[Path] | None = None,
    end: bool = True,
) -> str:
    client = setup_tracking()
    run_id = start_run(experiment, run_name, tags, parent_run_id)
    params = config_params(result["config"]) + [Param("resolved_device", result["device"])]
    log_batch(client, run_id, metrics=training_metrics(result, max_points) + (extra_metrics or []), params=params)
    for a in artifacts or []:
        client.log_artifact(run_id, str(a))
    if end:
        end_run(run_id)
    return run_id
