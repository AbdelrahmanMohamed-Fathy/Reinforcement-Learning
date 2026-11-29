"""CPU vs CUDA benchmark for DQN training (run BEFORE choosing the execution device).

Identical environment (CartPole-v1), network (128x128 MLP), hyper-parameters and number of
environment steps for every setting; only the device / thread count / batch size changes.

Part A - single training run:   cpu x {1, 4, 28} threads,  cuda;  batch 128 and 512
Part B - throughput when running N independent runs in parallel (how the experiments are run):
         N x cpu(1 thread)  vs  N x cuda   for N in {8, 20}

Measured: env steps/s, gradient updates/s, training time, process CPU %, GPU util %, VRAM.
Results -> results/benchmark/benchmark.json + .md, and MLflow experiment "lab3-device-benchmark".

    uv run python benchmark_device.py               # full benchmark (~6-8 min)
    uv run python benchmark_device.py --steps 5000  # quick check
"""
from __future__ import annotations

import argparse
import time

import psutil
import torch

from dqn_lab import tracking
from dqn_lab.config import PROJECT_ROOT, base_config, save_json
from dqn_lab.parallel import make_pool, train_job
from dqn_lab.resources import ResourceMonitor

OUT = PROJECT_ROOT / "results" / "benchmark"


def bench_cfg(device: str, batch: int, steps: int, seed: int = 0) -> dict:
    return base_config(
        "CartPole-v1", "dqn", seed=seed, device=device, total_steps=steps, batch_size=batch,
        learning_starts=1_000, eval_interval=max(steps // 4, 1), eval_episodes=1,
    ).to_dict()


def single(device: str, threads: int, batch: int, steps: int) -> dict:
    with make_pool(1, threads) as pool:  # fresh process: clean CUDA init + thread setting
        t0 = time.perf_counter()
        r = pool.submit(train_job, bench_cfg(device, batch, steps), True).result()
        wall_incl_init = time.perf_counter() - t0
    t = r["timing"]
    s = r["resources"]["summary"]
    return {
        "part": "A-single", "device": device, "threads": threads, "batch_size": batch, "parallel_runs": 1,
        "env_steps": steps, "updates": t["updates"], "train_time_s": t["train_time_s"],
        "wall_incl_process_start_s": wall_incl_init,
        "env_steps_per_s": t["steps_per_s"], "updates_per_s": t["updates_per_s"],
        "process_cpu_percent": s.get("sys/process_cpu_percent_mean"),
        "gpu_util_percent": s.get("sys/gpu_util_percent_mean"),
        "gpu_mem_used_mb": s.get("sys/gpu_mem_used_mb_max"),
        "torch_cuda_peak_mb": s.get("sys/torch_cuda_peak_mb_max"),
    }


def parallel(device: str, n: int, batch: int, steps: int) -> dict:
    mon = ResourceMonitor("cpu", track_gpu=True).start()
    psutil.cpu_percent(None)
    with make_pool(n, 1) as pool:
        t0 = time.perf_counter()
        futs = [pool.submit(train_job, bench_cfg(device, batch, steps, seed=i), False) for i in range(n)]
        results = [f.result() for f in futs]
        wall = time.perf_counter() - t0
    mon.stop()
    snap = mon.snapshot()
    total_steps = sum(r["timing"]["env_steps"] for r in results)
    total_updates = sum(r["timing"]["updates"] for r in results)
    return {
        "part": "B-parallel", "device": device, "threads": 1, "batch_size": batch, "parallel_runs": n,
        "env_steps": total_steps, "updates": total_updates, "train_time_s": wall,
        "env_steps_per_s": total_steps / wall, "updates_per_s": total_updates / wall,
        "per_run_env_steps_per_s": sum(r["timing"]["steps_per_s"] for r in results) / n,
        "system_cpu_percent": snap["sys/system_cpu_percent"],
        "gpu_util_percent": snap.get("sys/gpu_util_percent"),
        "gpu_mem_used_mb": snap.get("sys/gpu_mem_used_mb"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000, help="env steps per single run")
    ap.add_argument("--parallel-steps", type=int, default=10_000, help="env steps per run in part B")
    args = ap.parse_args()
    cuda = torch.cuda.is_available()
    print("CUDA available:", cuda, torch.cuda.get_device_name(0) if cuda else "")
    rows = []
    for batch in (128, 512):
        for threads in (1, 4, psutil.cpu_count()):
            rows.append(single("cpu", threads, batch, args.steps))
            print(rows[-1], flush=True)
        if cuda:
            rows.append(single("cuda", 1, batch, args.steps))
            print(rows[-1], flush=True)
    for n in (8, 20):
        rows.append(parallel("cpu", n, 128, args.parallel_steps))
        print(rows[-1], flush=True)
        if cuda:
            rows.append(parallel("cuda", n, 128, args.parallel_steps))
            print(rows[-1], flush=True)

    meta = {
        "cpu": "Intel Core i7-14700K (20C/28T)", "logical_cpus": psutil.cpu_count(),
        "gpu": torch.cuda.get_device_name(0) if cuda else None, "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "env": "CartPole-v1", "algo": "dqn", "network": "128x128 MLP",
    }
    save_json({"meta": meta, "rows": rows}, OUT / "benchmark.json")
    write_markdown(rows, meta)

    client = tracking.setup_tracking()
    for r in rows:
        name = f"{r['part']}-{r['device']}-t{r['threads']}-b{r['batch_size']}-n{r['parallel_runs']}"
        run_id = tracking.start_run("lab3-device-benchmark", name, {"stage": "benchmark", "device": r["device"]})
        from mlflow.entities import Metric, Param

        tracking.log_batch(
            client, run_id,
            metrics=[Metric(k, float(v), tracking._now(), 0) for k, v in r.items() if isinstance(v, (int, float)) and v is not None],
            params=[Param(k, str(v)) for k, v in {**meta, "part": r["part"], "device": r["device"],
                                                  "threads": r["threads"], "batch_size": r["batch_size"],
                                                  "parallel_runs": r["parallel_runs"]}.items()],
        )
        client.log_artifact(run_id, str(OUT / "benchmark.md"))
        tracking.end_run(run_id)
    print("wrote", OUT / "benchmark.md")


def write_markdown(rows: list[dict], meta: dict) -> None:
    def f(x, nd=0):
        return "–" if x is None else f"{x:,.{nd}f}"

    lines = [
        f"# Device benchmark ({meta['env']}, {meta['algo'].upper()}, {meta['network']}, torch {meta['torch']}, CUDA {meta['cuda_runtime']})",
        "",
        "## A. One training run",
        "",
        "| device | torch threads | batch | env steps/s | updates/s | train time (s) | process CPU % | GPU util % | VRAM used (MB, device) | torch peak (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["part"] == "A-single":
            lines.append(
                f"| {r['device']} | {r['threads']} | {r['batch_size']} | {f(r['env_steps_per_s'])} | {f(r['updates_per_s'])} | "
                f"{f(r['train_time_s'], 1)} | {f(r['process_cpu_percent'])} | {f(r['gpu_util_percent'])} | "
                f"{f(r['gpu_mem_used_mb'])} | {f(r['torch_cuda_peak_mb'], 1)} |"
            )
    lines += [
        "",
        "## B. N independent runs in parallel (aggregate throughput, batch 128)",
        "",
        "| device | parallel runs | aggregate env steps/s | aggregate updates/s | per-run env steps/s | wall time (s) | system CPU % | GPU util % | VRAM used (MB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r["part"] == "B-parallel":
            lines.append(
                f"| {r['device']} | {r['parallel_runs']} | {f(r['env_steps_per_s'])} | {f(r['updates_per_s'])} | "
                f"{f(r['per_run_env_steps_per_s'])} | {f(r['train_time_s'], 1)} | {f(r['system_cpu_percent'])} | "
                f"{f(r['gpu_util_percent'])} | {f(r['gpu_mem_used_mb'])} |"
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
