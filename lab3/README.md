# Assignment 3 — DQN & Double DQN on classic control (PyTorch + Gymnasium + MLflow)

> **Submission package.** This folder holds only what the assignment requires: the code, the report, the videos,
> the charts, the selected checkpoints and the summary results. The full working folder `../lab3/` also contains:
> - every per-run result JSON (`results/ofat`, `results/optuna`, `results/confirm`, `results/pilot`, `results/final/*/seed*.json`)
> - all per-seed checkpoints
> - the unit tests
> - the MLflow store (`mlflow_store.zip`, 31.6 MB)
>
> Paths in the report that point to those items refer to `../lab3/`. Running the pipeline here (section 2)
> regenerates them in this folder.


CMPS458 Reinforcement Learning, Fall 2026. DQN and DDQN are implemented in PyTorch, trained on
**CartPole-v1**, **Acrobot-v1** and **MountainCar-v0**, tuned over the five required
hyper-parameters, tested for 100 greedy episodes, and recorded with `RecordVideo`.
WandB was unavailable, so **MLflow** does the experiment tracking and **Optuna** stands in for WandB Sweeps
(the mapping is in [CHECKLIST.md](CHECKLIST.md) §D).

* Report with results and answers to the 4 questions: **[REPORT.md](REPORT.md)**
* Requirement → implementation checklist and final audit: [CHECKLIST.md](CHECKLIST.md)
* Submission file: [submission.txt](submission.txt)

## 1. Install

Requires [uv](https://docs.astral.sh/uv/) (or plain `pip`). Python 3.12; PyTorch is pulled from the CUDA 12.8 wheel index
(it still runs on CPU-only machines).

```powershell
cd lab3
uv sync                      # creates .venv with torch, gymnasium[classic-control], moviepy, mlflow, optuna, ...
uv run pytest -q             # unit tests (DQN/DDQN targets, replay buffer, evaluation does not change weights)
```

Without uv: `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt`
(add `--index-url https://download.pytorch.org/whl/cu128` for a CUDA build of torch).

## 2. Reproduce everything

All commands run from `lab3/`. `train.py`, `evaluate.py`, `hparam_search.py` and `run_final.py` accept `--device {cpu,cuda,auto}`; the default is `cpu`, chosen from the
benchmark in step 2 (see REPORT §2). Scripts that run many trainings accept `--workers N`
(default: logical cores − 4, one torch thread per run).

| step | command | output |
|---|---|---|
| 1. MLflow "quickstart" smoke test | `uv run python smoke_test_mlflow.py` | experiment `lab3-smoke-test` |
| 2. CPU vs CUDA benchmark | `uv run python benchmark_device.py` | `results/benchmark/`, experiment `lab3-device-benchmark` |
| 2b. (optional) base-config pilot | `uv run python pilot_base_config.py --env MountainCar-v0` | `results/pilot/`, experiment `MountainCar-v0/pilot` |
| 3. One-factor-at-a-time HP study | `uv run python hparam_search.py ofat --seeds 0 1 2` | `results/ofat/`, experiments `<env>/hparam-ofat` |
| 4. Optuna HP search (nested runs) | `uv run python hparam_search.py optuna --trials 24` | `results/optuna/` (incl. `optuna.db`), experiments `<env>/hparam-optuna` |
| 5. Confirm top-3 Optuna configs + base on 3 new seeds | `uv run python hparam_search.py confirm --top 3 --seeds 1 2 3` | `results/confirm/`, **`results/best_configs.json`**, experiments `<env>/hparam-confirm` |
| 6. Final training + 100-episode tests + videos | `uv run python run_final.py` | `results/final/`, `checkpoints/`, `videos/`, experiments `<env>/final` |
| 6b. Q over-estimation analysis | `uv run python analyze_overestimation.py` | `results/final/overestimation.json`, `figures/10_q_overestimation.png` |
| 7. Charts | `uv run python make_plots.py` | `figures/`, experiment `lab3-summary` |
| 8. Tables used in the report | `uv run python summarize.py` | `results/summary_tables.md` |

Measured wall-clock on the i7-14700K with 24 workers: OFAT 216 runs ≈ 44 min, Optuna 144 trials ≈ 48 min,
confirmation 72 runs ≈ 16 min, final 18 runs ≈ 9 min (+1 min packaging).

Single runs and the Gymnasium run script:

```powershell
uv run python train.py --env CartPole-v1 --algo ddqn --seed 0                       # base config
uv run python train.py --env Acrobot-v1 --algo dqn --config results/best_configs.json
uv run python train.py --env MountainCar-v0 --algo dqn --set lr=0.002 gamma=0.98 batch_size=64
uv run python evaluate.py --checkpoint checkpoints/CartPole-v1/ddqn_selected.pt     # 100 greedy test episodes
uv run python evaluate.py --checkpoint checkpoints/Acrobot-v1/ddqn_selected.pt --render --episodes 3
uv run python evaluate.py --env MountainCar-v0 --random                             # random-policy baseline
uv run python record_video.py --checkpoint checkpoints/MountainCar-v0/ddqn_selected.pt
```

## 3. MLflow UI

The recorded store is shipped as `mlflow_store.zip` (31.6 MB), because `mlflow.db` itself is 158 MB and over
GitHub's 100 MB limit. Restore it once, then start the UI:

```powershell
uv run python export_mlflow_store.py unpack
```

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

On another machine or folder, all params, metrics, tags and charts work. Artifact links point to the original
absolute path, but the same files are in the repo under `results/`, `figures/`, `checkpoints/` and `videos/`.

Open <http://127.0.0.1:5000>. Experiments are organised by environment and stage:

| experiment | contents |
|---|---|
| `lab3-smoke-test` | quickstart-style run (param, metric series, artifact) |
| `sanity-check` | first end-to-end training runs (all envs × algos, base config) |
| `lab3-device-benchmark` | one run per benchmarked device setting |
| `<env>/hparam-ofat` | parent run per algorithm, one nested run per (HP value, seed) |
| `<env>/hparam-optuna` | parent run per algorithm (best params, importances, Optuna plots), one nested run per trial |
| `<env>/hparam-confirm` | parent run per algorithm (selected candidate), one nested run per (candidate, seed) |
| `MountainCar-v0/pilot` | base-configuration pilot runs |
| `<env>/final` | one run per (algorithm, seed): full curves, 100-episode test metrics, checkpoints; selected run also has the video and an `mlflow.pytorch` model |
| `lab3-summary` | all report figures as artifacts |

Useful views: select runs → **Compare** (parallel-coordinates over `gamma, eps_decay, lr, memory_size, batch_size` vs
`hpo/objective`), filter with `tags.algo = "ddqn"` or `params.gamma = "0.99"`, chart `train/episode_reward_ma20`,
`val/reward_mean`, `train/loss`, `train/epsilon`, `sys/*`.

Logged per run — **params**: every `TrainConfig` field (algo, env, seed, device, the 5 studied HPs and the fixed ones);
**tags**: `algo`, `env_id`, `stage`, `seed`; **metrics** (x = env step): `train/episode_reward`, `train/episode_reward_ma20`,
`train/episode_length`, `train/loss`, `train/epsilon`, `val/reward_mean|std`, `val/length_mean`,
`sys/process_cpu_percent`, `sys/process_ram_mb`, `sys/system_cpu_percent`, (`sys/gpu_util_percent`, `sys/gpu_mem_used_mb`
when CUDA is used), `summary/*` (training time, steps/s, updates/s, best validation return), `test_best/*` and
`test_final/*` (per-episode return and duration for the 100 test episodes + mean/std/min/max), `hpo/objective`.

## 4. Layout

```
lab3/
  dqn_lab/                 the package
    config.py              TrainConfig, per-env base configs, seeds, OFAT grid, Optuna search space
    networks.py            Q-network (MLP 128x128, lecture slide 27)
    replay_buffer.py       experience replay (NumPy ring buffer)
    agents.py              DQNAgent / DDQNAgent (differ only in the bootstrap target), save/load
    envs.py                env factory, RecordVideo wrapper, episode runner
    trainer.py             training loop (ε-greedy, replay, TD updates, periodic greedy validation)
    evaluate.py            greedy evaluation (no exploration, no gradient, eval mode)
    resources.py           CPU/RAM (psutil) + GPU util/VRAM (NVML) monitoring
    tracking.py            MLflow helpers (experiments, runs, params, metrics, artifacts, nesting)
    parallel.py            process pool: many independent runs, 1 torch thread each
    hpo.py                 OFAT study + Optuna TPE study
    final.py               final multi-seed runs, test, model selection, videos, model logging
    video.py               RecordVideo recording
    plots.py               all charts
    report.py              aggregation into the tables used in REPORT.md
  smoke_test_mlflow.py  benchmark_device.py  pilot_base_config.py  train.py  evaluate.py  record_video.py
  analyze_overestimation.py  export_mlflow_store.py
  hparam_search.py      run_final.py         make_plots.py         summarize.py
  tests/                   unit tests
  results/                 JSON/CSV results of every run (benchmark, ofat, optuna, final, summaries)
  figures/                 report charts (PNG)
  checkpoints/             <env>/<algo>/seed*_{best,final}.pt and <env>/<algo>_selected.pt
  videos/                  one short mp4 per environment and algorithm
  results/logs/            console logs of the OFAT / Optuna / confirm / final stages
  mlflow_store.zip         snapshot of the MLflow store (export_mlflow_store.py unpack -> mlflow.db + mlartifacts/)
```

## 5. Implementation notes

* **DQN target**: `r + γ(1−terminated)·max_a' Q_target(s',a')`. **DDQN target**: `a* = argmax_a' Q_online(s',a')`,
  `r + γ(1−terminated)·Q_target(s',a*)`. Everything else is shared (`agents.py`).
* Huber (SmoothL1) loss, AdamW (amsgrad), gradient value clipping at 100, Polyak target update τ = 0.005 every step,
  exponential ε decay `ε_end + (ε_start−ε_end)·exp(−step/τ_ε)` — all as in the lecture / PyTorch tutorial.
* Bootstrapping is cut only on `terminated`, not on time-limit `truncated` (CartPole 500, Acrobot 500, MountainCar 200).
* Every 5,000 steps the greedy policy is validated on 10 fixed seeds; the best validation checkpoint is the
  "selected" network. The final weights are also saved and tested so the report can show both.
* Seeds: training seeds 0–2 (HP studies), 100–102 (final); validation seeds 10,000+; HP-objective seeds 20,000–20,019;
  **test seeds 1,000,000–1,000,099 (identical for every agent, never used for any choice)**.
