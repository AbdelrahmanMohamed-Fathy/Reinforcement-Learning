# Assignment 4: Actor-Critic methods (A2C, PPO, SAC) on classic control

> **Submission package.** This folder holds only what the assignment requires: the code, the report, the
> 9 videos, the charts, the selected checkpoint per environment × model, the final and no-shaping result JSONs,
> the summary results and the W&B offline runs (`wandb_runs.zip`, 82.6 MB; restore with
> `uv run python export_wandb_runs.py unpack`). The full working folder `../lab4/` also contains:
> - the 216 grid-search result JSONs (`results/tune/`, 61 MB)
> - every per-seed final checkpoint (`checkpoints/<env>/<algo>_final[_c2]_s<seed>.pt`)
> - the run logs (`logs/`)
>
> Running the pipeline here (section "Reproduce everything") regenerates them in this folder.

CMPS458 Reinforcement Learning, Fall 2026. A2C (bonus), PPO and SAC are implemented in PyTorch and
trained on **CartPole-v1**, **Acrobot-v1** and **MountainCar-v0**. A grid search covers the discount
factor and the learning rate. Each trained agent is tested on 100 episodes, recorded with `RecordVideo`,
and tracked with **Weights & Biases**.

* Report with results and answers to the questions: **[REPORT.md](REPORT.md)**
* Submission file: [submission.txt](submission.txt)

## Layout

| path | content |
|---|---|
| `run.py` | Gymnasium run script: `train`, `tune` (γ × lr grid), `final` (confirmation + test + video), `plain`, `test` |
| `ac_lab/config.py` | all settings: grid, budgets, per-algorithm defaults, seeds |
| `ac_lab/envs.py` | environment construction, observation scaling, MountainCar reward shaping, `RecordVideo` |
| `ac_lab/a2c.py`, `ac_lab/ppo.py`, `ac_lab/sac.py` | the three models (`onpolicy.py` holds the rollout + GAE shared by A2C and PPO) |
| `ac_lab/common.py` | networks, greedy evaluation, W&B logger, best-checkpoint keeping |
| `plots.py` | report figures (`figures/`) and tables (`results/summary_tables.md`); uploads figures to W&B |
| `results/` | one JSON per run (`final/`, `plain/`; `tune/` only in `../lab4/` or after `run.py tune`), `best_configs.json` (top-2 per env × algo), `final_selected.json` (chosen config + agent), `final_summary.json`, `summary_tables.md` |
| `checkpoints/<env>/<algo>.pt` | selected agent per env × algo (every per-seed final run is in `../lab4/checkpoints/`) |
| `videos/` | one `RecordVideo` clip per env × algo |
| `wandb_runs.zip` | the W&B offline runs; `export_wandb_runs.py unpack` restores them to `wandb/` (see below) |

## Install

Requires [uv](https://docs.astral.sh/uv/) (or plain `pip`), Python 3.12.

```powershell
cd lab4_submission
uv sync
```

Without uv: `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt`.

## Reproduce everything

Runs use the CPU, one torch thread per run, and `--workers` runs in parallel (default: logical cores − 4).
All scripts can be resumed: a run whose result JSON exists is skipped.

| step | command | output |
|---|---|---|
| 1. grid search γ ∈ {0.5, 0.7, 0.9, 0.99} × lr ∈ {1e-3, 1e-4, 1e-5}, 3 envs × 3 algos × 2 seeds (216 runs) | `uv run python run.py tune` | `results/tune/`, `results/best_configs.json` |
| 2. confirmation + final: top-2 configs × seeds 100-102, 100 test episodes each; the config with the better validation score is kept; checkpoints, videos | `uv run python run.py final` | `results/final/`, `results/final_selected.json`, `checkpoints/`, `videos/` |
| 3. MountainCar without reward shaping (shows why shaping is used) | `uv run python run.py plain` | `results/plain/` |
| 4. figures + tables | `uv run python plots.py` | `figures/`, `results/summary_tables.md`, `results/final_summary.json` |

Measured wall-clock on an i7-14700K with 24 workers: tune ≈ 35 min, final ≈ 13 min, plain ≈ 3 min.

Single runs and tests:

```powershell
uv run python run.py train --env CartPole-v1 --algo ppo --gamma 0.99 --lr 1e-3
uv run python run.py train --env MountainCar-v0 --algo a2c --no-shaping           # original reward only
uv run python run.py train --env Acrobot-v1 --algo sac --set init_alpha=1.0 batch_size=256   # any config key
uv run python run.py test --checkpoint checkpoints/Acrobot-v1/ppo.pt --episodes 100 --video
```

## Weights & Biases

Every run logs its config, training curves (`train/*` against `env_step`), validation return, losses,
entropy (and α for SAC), and the 100 test episodes (`test/return`, `test/duration_steps`, `test/duration_s`
against `test/episode`). `plots.py` also uploads all report figures to a `summary-figures` run.

Runs are written in **offline mode** by default (no account needed while training, and 24 parallel
runs do not hit the API). To get the W&B charts in the browser, restore the recorded runs, then sync them:

```powershell
uv run python export_wandb_runs.py unpack
```

```powershell
uv run wandb login
uv run wandb sync --sync-all        # run from lab4_submission/
```

To log directly online instead, set `$env:WANDB_MODE = "online"` before running. The project name
is `cmps458-a4-actor-critic` (change it with `$env:WANDB_PROJECT`).
