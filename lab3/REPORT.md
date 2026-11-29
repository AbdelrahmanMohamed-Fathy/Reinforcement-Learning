# Assignment 3 Report — DQN vs Double DQN on CartPole, Acrobot and MountainCar

> **Submission package.** This folder holds only what the assignment requires: the code, the report, the videos,
> the charts, the selected checkpoints and the summary results. The full working folder `../lab3/` also contains:
> - every per-run result JSON (`results/ofat`, `results/optuna`, `results/confirm`, `results/pilot`, `results/final/*/seed*.json`)
> - all per-seed checkpoints
> - the unit tests
> - the MLflow store (`mlflow_store.zip`, 31.6 MB)
>
> Paths in the report that point to those items refer to `../lab3/`. Running the pipeline here (section 2)
> regenerates them in this folder.


**Repository:** `<your GitHub URL here>` · **Code:** `lab3/dqn_lab/` · **Videos:** `lab3/videos/` · **Charts:** `lab3/figures/`
· **Tracking:** MLflow (`lab3/mlflow.db`, UI command in the README)

## 1. Outcome summary

* **What was built.** DQN and Double DQN in PyTorch (`lab3/dqn_lab/`). The two share all code except the bootstrap
  target. There are Gymnasium run, training and evaluation scripts, a `RecordVideo` recorder, and MLflow tracking that
  replaces WandB. Optuna replaces WandB Sweeps, and explicit CPU/RAM/GPU monitoring replaces WandB system metrics.
* **How much was run.** In total **510 training runs** were recorded in MLflow, plus 12 device-benchmark runs:

  | stage | runs |
  |---|---|
  | sanity checks | 6 |
  | MountainCar base-config pilot | 54 |
  | one-factor-at-a-time study of all 5 hyper-parameters | 216 |
  | Optuna TPE search | 144 |
  | multi-seed confirmation | 72 |
  | final runs (3 seeds per agent) | 18 |

  Every final agent was tested on the **same 100 held-out test seeds**.
* **Device.** Benchmarked, not assumed. CPU with 1 torch thread per run and 24 runs in parallel is **4×** faster than
  CUDA for these 17k-parameter networks (§2).
* **Test results.** All numbers are from the 100-episode test, using the selected (best-validation) checkpoint of each
  run, as mean ± std over the 300 pooled episodes of 3 seeds. A uniform-random policy is listed for reference.

  | env | DQN | DDQN | random policy |
  |---|---|---|---|
  | CartPole-v1 (max 500) | 487.2 ± 43.0 (2 of 3 seeds perfect) | **500.0 ± 0.0** (3 of 3 perfect) | 22.8 ± 12.4 |
  | Acrobot-v1 (higher = better) | −83.0 ± 24.0 | **−78.9 ± 18.1** | −500.0 ± 0.0 |
  | MountainCar-v0 (higher = better) | **−140.2 ± 45.3** (2 of 3 seeds solve) | −144.3 ± 46.5 (2 of 3 seeds solve) | −200.0 ± 0.0 |

  The selected agent of each pair (in the videos) scores:

  | env | DQN | DDQN |
  |---|---|---|
  | CartPole | 500 ± 0 | 500 ± 0 |
  | Acrobot | −79.4 ± 9.5 | −75.3 ± 15.4 |
  | MountainCar | −100.6 ± 9.0 | −108.9 ± 25.9 |

* **DQN vs DDQN.** DDQN's extra forward pass costs **+3–6 % training time** on identical configurations: the median of
  36 paired runs per environment is 1.037 / 1.060 / 1.026. Their final performance is statistically indistinguishable
  on all three tasks. Across the 108 paired sweep runs, DDQN beat DQN in 28, tied in 29 and lost in 51.

  Measured directly, neither algorithm shows systematic over-estimation of Q at the start state, so in these
  low-noise, 2–3-action problems there is little maximisation bias for DDQN to remove.
* **Stability is the real issue.**
  * CartPole agents can forget. The final weights of one DQN seed and one DDQN seed balance for only 79 and 168 steps,
    although earlier checkpoints of the same runs scored 500.
  * MountainCar depends on whether ε-greedy exploration ever reaches the flag: seed 102 never did, for either
    algorithm.
  * About two thirds of the MountainCar runs that learned to reach the flag later became **numerically unstable**.
    That is 35 of 55 runs across all stages, the same rate for DQN and DDQN, with mean TD error above 10 on a problem
    whose values span 0 to −50. In the final runs the start-state Q-values reached +4,000 to +28,000, where the true
    value is about −45.

  Keeping the best-validation checkpoint is what makes the reported agents reliable.
* **Best hyper-parameters** (§5, `results/best_configs.json`): the base configuration for CartPole (both algorithms)
  and Acrobot DQN. Acrobot DDQN and both MountainCar agents use an Optuna configuration with γ = 0.98, a larger batch
  (256) and lr ≈ 1e-3. These configurations were confirmed on 3 fresh seeds: Optuna's single-seed winners did not always
  hold up.

## 2. Execution device: measured, not assumed

`benchmark_device.py` trains the same DQN (CartPole-v1, 128×128 MLP, 1 gradient update per env step,
identical hyper-parameters and 20,000 env steps) on every setting. Raw numbers: `results/benchmark/benchmark.md`,
MLflow experiment `lab3-device-benchmark`, chart `figures/09a_device_benchmark.png`.

| setting (batch 128) | env steps/s | updates/s | train time (20k steps) | process CPU % | GPU util % (device) | VRAM (device / torch peak) |
|---|---|---|---|---|---|---|
| CPU, 1 torch thread | **868** | **825** | **23.0 s** | 97 % | 24 % (idle desktop) | – |
| CPU, 4 threads | 840 | 798 | 23.8 s | 397 % | – | – |
| CPU, 28 threads | 477 | 453 | 41.9 s | 2,541 % | – | – |
| CUDA (RTX 3060) | 573 | 544 | 34.9 s | 96 % | 35 % | 1,588 MB / 18 MB |
| *batch 512:* CPU 1 / 4 / 28 threads, CUDA | 626 / 795 / 412 / 568 | | | | | |

| N independent runs at once | aggregate env steps/s | per-run steps/s | system CPU % | GPU util % |
|---|---|---|---|---|
| 8 × CPU (1 thread each) | 2,817 | 653 | 35 % | – |
| 8 × CUDA | 1,250 | 204 | 37 % | 80 % |
| **20 × CPU (1 thread each)** | **5,130** | 516 | 78 % | – |
| 20 × CUDA | 1,270 | 75 | 82 % | 87 % |

**Decision: CPU, one torch thread per run, many runs in parallel processes (`--workers 24`).**
The networks have ~17k parameters and a batch is 128×4 floats, so each update is dominated by fixed per-operation
overhead, not arithmetic. On CUDA every environment step needs a host→device copy of the observation and a
device→host sync for the `argmax`, and every update (forward, backward, optimiser, target update) launches dozens of tiny kernels; the GPU therefore *loses* even for a
single run (573 vs 868 steps/s) and saturates at ~1,270 steps/s total no matter how many processes share it.
More CPU threads per run also hurt (28 threads: 477 steps/s) because the matrices are too small to split. Independent
single-threaded runs scale almost linearly with cores (20 runs → 5,130 steps/s, 5.9× a single run). Vectorised
environments were not used: the bottleneck is the per-step gradient update, not the simulator, and parallelism across
runs (seeds / configs / trials) is simpler and gives the same speed-up. Note: the RTX 3060 also drives the desktop, so
NVML shows ~20–25 % utilisation and ~1.4 GB VRAM before any training starts. The device stays configurable
(`--device cpu|cuda|auto`) in every script.

## 3. Method

### 3.1 Implementation (follows the lecture and the PyTorch DQN tutorial)

| component | choice | where |
|---|---|---|
| Q-network | MLP `obs → 128 → ReLU → 128 → ReLU → n_actions` (lecture slide 27) | `networks.py` |
| exploration | ε-greedy, `ε = ε_end + (ε_start − ε_end)·exp(−step/τ_ε)`, ε_start = 1 (slide 29) | `agents.py` |
| replay memory | uniform ring buffer, capacity = *memory size* (slide 30) | `replay_buffer.py` |
| loss / optimiser | Huber (SmoothL1) TD loss, AdamW (amsgrad), gradient value clipping at 100 (slides 31, 48) | `agents.py` |
| target network | Polyak/soft update `θ' ← 0.005·θ + 0.995·θ'` after every update (slide 47) | `agents.py` |
| **DQN target** | `y = r + γ(1 − terminated)·max_a' Q_target(s', a')` | `DQNAgent._next_q` |
| **DDQN target** | `a* = argmax_a' Q_online(s', a')`, `y = r + γ(1 − terminated)·Q_target(s', a*)` (slides 44–47) | `DDQNAgent._next_q` |
| bootstrapping | cut only on true termination, never on the time limit (truncation) | `trainer.py` |
| updates | one gradient step per environment step after 1,000 warm-up steps | `trainer.py` |
| evaluation | greedy (ε = 0), `torch.inference_mode`, network in `eval()`, no optimiser → weights cannot change (unit-tested) | `evaluate.py` |

DQN and DDQN share every line except `_next_q`, so any difference in the results is caused by the target
(unit tests check both targets, that DDQN's target is never above DQN's for the same networks, and that terminal
transitions do not bootstrap). Lecture slide 31 writes the DQN target with the *policy* net; we use the standard
target-network form (Mnih et al. 2015) so that DQN and DDQN both have a target network and differ only in
action selection.

### 3.2 Seeds and data splits

| purpose | seeds | used for |
|---|---|---|
| training | 0, 1, 2 (HP studies) · 100, 101, 102 (final runs) | network init, replay sampling, exploration, env |
| in-training validation | env seeds 10,000–10,009, every 5,000 steps | choosing the checkpoint within a run ("best") |
| HP objective / model selection | env seeds 20,000–20,019 (20 greedy episodes) | choosing hyper-parameters and the seed whose agent is recorded |
| **test** | env seeds **1,000,000–1,000,099** (100 greedy episodes), same for every agent | **only the reported numbers** |

Both the best-validation checkpoint and the final weights of every run are saved and tested on the 100 test episodes,
so the report can show how much the "keep the best checkpoint" step matters (it is part of the training procedure,
not of the test).

### 3.3 Budgets and base configurations

| env | env steps | γ | ε-decay τ_ε (steps) | learning rate | memory | batch | ε_end |
|---|---|---|---|---|---|---|---|
| CartPole-v1 | 60,000 | 0.99 | 5,000 | 5e-4 | 50,000 | 128 | 0.05 |
| Acrobot-v1 | 60,000 | 0.99 | 5,000 | 5e-4 | 50,000 | 128 | 0.05 |
| MountainCar-v0 | 200,000 | 0.99 | 15,000 | 1e-3 | 50,000 | 128 | 0.07 |

The MountainCar base was chosen by a logged pilot (`pilot_base_config.py`, MLflow experiment `MountainCar-v0/pilot`,
`results/pilot/`): 9 candidates × 2 algorithms × 3 seeds. No candidate beat the initial hyper-parameters beyond seed
noise (all ±35–40). The analysis showed that failed runs **never reached the flag a single time during training**
(0 of ~600 episodes), so MountainCar is an exploration problem; the budget was raised from 120k to 200k steps because
several runs first reached the flag only after 120k steps.

### 3.4 Hyper-parameter studies (replacing WandB Sweeps)

1. **One-factor-at-a-time (OFAT)** — `hparam_search.py ofat`: each of the five hyper-parameters is varied over a grid
   while the other four stay at the base value, 3 seeds per point, for both algorithms (216 runs). This isolates the
   effect of each hyper-parameter (Q3) and gives a paired DQN-vs-DDQN comparison on 12 identical configurations.
   Grids: γ ∈ {0.9, 0.95, 0.99, 0.999}; τ_ε ∈ {base/5, base, 4·base}; lr ∈ {1e-4, base, 5e-3};
   memory ∈ {1k, 10k, 50k}; batch ∈ {32, 128, 512}.
2. **Optuna TPE** — `hparam_search.py optuna`: all five hyper-parameters jointly, 24 trials per (environment, algorithm),
   trial 0 = base configuration, multivariate TPE with constant-liar for parallel trials. Each trial is a nested MLflow
   run under the study's parent run, which also stores the best parameters, fANOVA importances and Optuna plots.
   Space: γ ∈ {0.95, 0.98, 0.99, 0.995}; τ_ε ∈ [base/5, 4·base] (log); lr ∈ [1e-4, 5e-3] (log);
   memory ∈ {5k, 10k, 50k, 100k}; batch ∈ {32, 64, 128, 256}.

Objective in both: mean return of the run's selected checkpoint over the 20 HP-objective episodes.

## 4. Experiment tracking (MLflow instead of WandB)

| WandB item in the assignment | what was done here |
|---|---|
| academic account, API key | not needed: local tracking store `sqlite:///lab3/mlflow.db`, artifacts in `lab3/mlartifacts/` |
| install | `mlflow` (3.18) in `pyproject.toml` / `requirements.txt` |
| "Quickstart" demo | `smoke_test_mlflow.py` logs a config, an accuracy/loss series and an artifact, then reads them back (experiment `lab3-smoke-test`) |
| projects / runs / config | experiments `<env>/{pilot,hparam-ofat,hparam-optuna,hparam-confirm,final}`; one run per training run; every `TrainConfig` field as params; tags `algo`, `env_id`, `stage`, `seed` |
| metrics | per episode (x = env step): return, MA-20 return, length, Huber loss, ε; validation return every 5k steps; `sys/*` resources; `summary/*` timings; `test_best/*`, `test_final/*` per test episode; `hpo/objective` |
| sweeps | Optuna TPE (nested runs under a study parent with best params, fANOVA importances, Optuna plots) + OFAT grid + confirmation stage |
| artifacts / models | result JSON and `.pt` checkpoints for every final run; video + `mlflow.pytorch` model (`q_network`) on the selected run of each (env, algo); all report figures in `lab3-summary` |
| system metrics | `ResourceMonitor`: process CPU %, RSS, system CPU %, GPU utilisation and VRAM (NVML), torch CUDA peak memory |
| charts / comparison | MLflow UI charts and run comparison (parallel coordinates of the 5 HPs vs `hpo/objective`), plus the matplotlib figures below |

Training was kept separate from MLflow on purpose: worker processes only compute, the parent process logs
(single writer for SQLite). Sweep runs log curves downsampled to 150 points to keep the store small; final runs log
every episode.

## 5. Hyper-parameters: best setup and the effect of each one

### 5.1 Selection procedure and best setup

Optuna (24 trials, single seed) → top-3 trials + base re-trained on seeds 1, 2, 3 → highest mean objective.
The confirmation step mattered: e.g. Optuna's best MountainCar DQN trial (−99.8 on seed 0) scored −152.5 ± 35.0 on
fresh seeds and was rejected in favour of trial 16 (−105.3 ± 4.6).

| env | algo | γ | ε-decay τ_ε | learning rate | memory | batch | confirmed objective (3 seeds) | source |
|---|---|---|---|---|---|---|---|---|
| CartPole-v1 | DQN | 0.99 | 5,000 | 5.0e-4 | 50,000 | 128 | 500.0 ± 0.0 | base (4 candidates tie at 500) |
| CartPole-v1 | DDQN | 0.99 | 5,000 | 5.0e-4 | 50,000 | 128 | 500.0 ± 0.0 | base (others 425–492) |
| Acrobot-v1 | DQN | 0.99 | 5,000 | 5.0e-4 | 50,000 | 128 | −78.6 ± 1.8 | base |
| Acrobot-v1 | DDQN | 0.98 | 3,620 | 1.05e-3 | 50,000 | 256 | −80.1 ± 4.8 | Optuna trial 11 (base −82.4 ± 1.0) |
| MountainCar-v0 | DQN | 0.98 | 31,886 | 1.02e-3 | 50,000 | 256 | −105.3 ± 4.6 | Optuna trial 16 (base −134.2 ± 42.9) |
| MountainCar-v0 | DDQN | 0.98 | 10,674 | 1.25e-3 | 50,000 | 256 | −102.5 ± 2.7 | Optuna trial 1 (base −135.7 ± 44.0) |

Why these are the best: they have the highest mean validation return over three independent seeds. For MountainCar
they are also by far the most *reliable* settings: std 3–5 vs 43–44 for the base. The Acrobot DDQN choice beats its
base by only 2.3, which is within noise, so the base would be an equally good choice there. Full candidate tables:
`results/summary_tables.md`.

### 5.2 Effect of each hyper-parameter (OFAT, 3 seeds × 2 algorithms per point)

Figures: `figures/07a_hparam_ofat_<env>.png` (final objective), `figures/07b_hparam_ofat_curves_{dqn,ddqn}.png`
(validation-return curves per value), `figures/07c_optuna_history.png`, `figures/07d_optuna_importance.png`.

![OFAT CartPole](figures/07a_hparam_ofat_CartPole-v1.png)
![OFAT Acrobot](figures/07a_hparam_ofat_Acrobot-v1.png)
![OFAT MountainCar](figures/07a_hparam_ofat_MountainCar-v0.png)

Objective (validation return, 20 greedy episodes) as DQN / DDQN mean over 3 seeds; base value in bold:

| HP | value | CartPole | Acrobot | MountainCar |
|---|---|---|---|---|
| γ | 0.9 | 294 / 306 | −284 / −339 | −174 / −198 |
| | 0.95 | 382 / 328 | −97 / −107 | −162 / −200 |
| | **0.99** | 500 / 500 | −80 / −84 | −168 / −119 |
| | 0.999 | 500 / 500 | −81 / −87 | −134 / −133 |
| ε-decay τ_ε | base/5 | 500 / 491 | −84 / −84 | −164 / −141 |
| | **base** | 500 / 500 | −80 / −84 | −168 / −119 |
| | 4·base | 335 / 352 | −89 / −79 | **−115 / −117** |
| learning rate | 1e-4 | 489 / 354 | −92 / −92 | −180 / −145 |
| | **base** (5e-4; MC 1e-3) | 500 / 500 | −80 / −84 | −168 / −119 |
| | 5e-3 | 490 / 370 | −79 / −88 | −189 / −200 |
| memory | 1,000 | 500 / 499 | −84 / −88 | −133 / −135 |
| | 10,000 | 500 / 500 | −76 / −79 | −122 / −164 |
| | **50,000** | 500 / 500 | −80 / −84 | −168 / −119 |
| batch | 32 | 500 / 500 | −81 / −80 | −164 / −167 |
| | **128** | 500 / 500 | −80 / −84 | −168 / −119 |
| | 512 | 500 / 500 | −82 / −92 | **−101 / −122** |

Training time per run grows with batch size (CartPole DQN: 121 s / 145 s / 219 s for batch 32 / 128 / 512;
MountainCar: 446 / 532 / 770 s). The other four hyper-parameters do not change the cost of an update.

Optuna fANOVA importance (share of objective variance, DQN / DDQN):

| env | γ | ε-decay | lr | memory | batch |
|---|---|---|---|---|---|
| CartPole-v1 * | 0.21 / 0.13 | 0.06 / 0.43 | 0.35 / 0.11 | 0.20 / 0.29 | 0.18 / 0.04 |
| Acrobot-v1 | 0.28 / 0.33 | 0.16 / 0.00 | **0.45 / 0.60** | 0.04 / 0.06 | 0.07 / 0.01 |
| MountainCar-v0 | 0.06 / 0.26 | **0.38 / 0.34** | 0.18 / 0.13 | 0.10 / 0.16 | 0.29 / 0.12 |

\* For CartPole the median Optuna trial already scored 498.6, so there is almost no variance to explain and these
importances carry little information.

## 6. Final results (selected configuration, seeds 100–102, 100 test episodes each)

![training return](figures/01_train_reward.png)
![training episode length](figures/02_train_episode_length.png)
![validation return](figures/02b_validation_return.png)
![training loss](figures/03_train_loss.png)
![epsilon](figures/04_epsilon_decay.png)
![test durations per episode](figures/05a_test_duration_per_episode.png)
![test duration distribution](figures/05b_test_duration_distribution.png)
![test return distribution](figures/06_test_reward_distribution.png)
![training time](figures/08_training_time.png)
![resources](figures/09b_resources_final.png)
![Q over-estimation](figures/10_q_overestimation.png)

| env | algo | train time (s) | env steps/s | test return, per seed (best ckpt) | pooled 300 eps | test duration (steps), pooled | episodes solved, per seed | final-weights test return, per seed | 100-ep test wall time (s) |
|---|---|---|---|---|---|---|---|---|---|
| CartPole-v1 | DQN | 128 ± 1 | 468 | 500.0 / 461.5 / 500.0 | 487.2 ± 43.0 | 487.2 ± 43.0 | 100 / 75 / 100 % | 500.0 / 79.2 / 485.8 | 4.39 |
| | DDQN | 138 ± 1 | 435 | 500.0 / 500.0 / 500.0 | 500.0 ± 0.0 | 500.0 ± 0.0 | 100 / 100 / 100 % | 167.6 / 500.0 / 500.0 | 4.07 |
| Acrobot-v1 | DQN | 124 ± 1 | 484 | −87.5 / −82.1 / −79.4 | −83.0 ± 24.0 | 84.0 ± 24.0 | 100 / 100 / 100 % | −86.8 / −84.8 / −83.2 | 1.23 |
| | DDQN | 162 ± 1 † | 370 | −80.6 / −80.8 / −75.3 | −78.9 ± 18.1 | 79.9 ± 18.1 | 100 / 100 / 100 % | −74.7 / −79.7 / −75.3 | 0.92 |
| MountainCar-v0 | DQN | 463 ± 9 | 432 | −100.6 / −120.0 / −200.0 | −140.2 ± 45.3 | 140.2 ± 45.3 | 100 / 100 / 0 % | −131.0 / −131.5 / −200.0 | 1.05 |
| | DDQN | 501 ± 4 | 399 | −108.9 / −123.8 / −200.0 | −144.3 ± 46.5 | 144.3 ± 46.5 | 95 / 96 / 0 % | −134.9 / −134.9 / −200.0 | 0.80 |

"Solved" means: CartPole lasts 500 steps; Acrobot or MountainCar reaches the goal before the time limit. Random
policy: CartPole 22.8 ± 12.4, Acrobot −500 (never solves), MountainCar −200 (never solves).

† The Acrobot DDQN configuration uses batch 256, against batch 128 for DQN, so this time difference is mostly the batch
size (see Q1).

Q-value over-estimation at the start state, `max_a Q(s₀,a) − G₀` over 20 test episodes, best checkpoints, seeds
100 / 101 / 102:

| env | DQN | DDQN |
|---|---|---|
| CartPole | +0.6 / −33.9 / −2.0 | +4.7 / +2.7 / +5.8 |
| Acrobot | −3.0 / −16.1 / −13.4 | −0.6 / −3.1 / −1.1 |
| MountainCar | −0.9 / −0.2 / −0.9 | −0.6 / +14.8 / −0.9 |

Final weights of MountainCar DQN seed 100 and DDQN seeds 100 and 101 show +4,250, +28,555 and +5,885
(`results/final/overestimation.json`).

The selected agent of each (env, algo) is the seed with the best HP-objective score, never the test score.
Its checkpoint is `checkpoints/<env>/<algo>_selected.pt`, and its video is `videos/<env>_<algo>.mp4`:

| agent | test result | video length |
|---|---|---|
| CartPole DQN, seed 100 | 500 ± 0 | 500 steps |
| CartPole DDQN, seed 100 | 500 ± 0 | 500 steps |
| Acrobot DQN, seed 102 | −79.4 ± 9.5 | 79 steps |
| Acrobot DDQN, seed 102 | −75.3 ± 15.4 | 71 steps |
| MountainCar DQN, seed 100 | −100.6 ± 9.0 | 106 steps |
| MountainCar DDQN, seed 100 | −108.9 ± 25.9 | 106 steps |

The six videos total 270 KB.

## 7. Answers to the questions

### 7.1 CartPole-v1

**Q1 — DQN vs DDQN: training time and performance.**

*Time.* With identical configurations DDQN is **slower by 8 %** in the final runs (138 ± 1 s vs 128 ± 1 s for
60k steps). Over 36 paired OFAT runs the slowdown is a median of **3.7 %**. The cause is that each DDQN update needs
an extra forward pass of the online network on the next states, to pick `a*`. Evaluation time is the same order
(4.1 vs 4.4 s for 100 episodes of 500 steps) because the greedy policy is identical in form.

*Performance.* The best checkpoints reach 500 in 3 of 3 seeds for DDQN and 2 of 3 for DQN (DQN seed 101: 461.5,
75 % of episodes reach 500). With only three seeds this is not significant. In the OFAT study, on the same
configurations and seeds, DQN is ahead: 457.6 vs 433.4 mean objective, with DDQN better in 3 runs, tied in 24 and
worse in 9. Learning speed is similar: both find a 500-step policy at around 45–55k steps (`02b_validation_return.png`).

*Conclusion.* No performance advantage for either algorithm on CartPole, and DDQN costs a few percent more time.

**Q2 — Stability (test episode duration).**

*Of a frozen policy: very stable.* The two selected agents balance for exactly 500 steps in all 100 test episodes
(std 0; flat lines in `05a`). The environment is deterministic given the start state, and all 100 random start states
are handled.

*Of training: unstable.*
* Validation return jumps between 500 and below 100 within 5,000 steps (`02b`).
* The **final** weights of DQN seed 101 last only 79 ± 23 steps, and those of DDQN seed 100 only 168 ± 7 steps, even
  though earlier checkpoints of the same runs scored 500 (`05b`).

This is the well-known "catastrophic forgetting" of DQN on CartPole: once the buffer is full of successful episodes,
the network stops seeing failures and its values drift. Without the best-checkpoint rule, 2 of 6 agents would fail
the test.

**Q3 — Effect of each hyper-parameter** (`07a_hparam_ofat_CartPole-v1.png`, `07b_*`).
* **γ.** Higher is better up to 0.99 (0.9 → ~300; 0.95 → ~355; 0.99 and 0.999 → 500). With γ = 0.9 the effective
  horizon is about 10 steps, so the values of "about to fall in 10 steps" and "balanced forever" differ very little
  and the greedy policy is noisy.
* **ε-decay.** Fast or moderate decay (τ = 1k–5k steps) works. Slow decay (τ = 20k) leaves ε ≈ 0.1–0.4 for most of
  the 60k budget, and the score drops to ~340. CartPole needs long, near-greedy episodes to learn to balance for
  500 steps.
* **Learning rate.** 5e-4 is best. 1e-4 learns too slowly for DDQN within 60k steps (354). 5e-3 is unstable for DDQN
  (370 ± 183).
* **Replay memory.** No measurable effect (1k–50k all ≈ 500).
* **Batch size.** No effect on performance (all 500), but a large effect on cost: 121 → 219 s from batch 32 to 512.
  Batch 32 is the most efficient choice.

**Q4 — Suitability.** CartPole suits DQN/DDQN well. The state is small and fully observed, there are 2 discrete
actions and the reward is dense, so both reach the maximum score in about 2 minutes of CPU training. The weak point is
non-monotonic training: a practical solution needs validation-based checkpointing or early stopping. DDQN brings no
benefit here, because over-estimation is small. Start-state Q is within a few units of the realised discounted return
for both algorithms (Q ≤ 1/(1−γ) = 100), and with only two actions the max operator has little to over-select.

### 7.2 Acrobot-v1

**Q1 — Time and performance.**

*Time.* On identical configurations DDQN is **6.0 % slower** (median of 36 paired OFAT runs). The final DDQN
configuration also uses batch 256 instead of 128, which raises its training time to 162 s vs 124 s; that difference is
due to the batch size, not the algorithm.

*Performance.* DDQN's final agents are slightly better: −78.9 ± 18.1 vs −83.0 ± 24.0 pooled, and every DDQN seed is
at least as good as the worst DQN seed. But the OFAT study, with the **same** configurations, says the opposite:
DQN −100.7 vs DDQN −108.2, with DDQN worse in 24 of 36 pairs. The final-run gain therefore comes from DDQN's tuned
configuration (lr 1e-3, γ 0.98, batch 256), not from double Q-learning itself. The training curves of the two
algorithms are almost identical (`01_train_reward.png`): both jump from −500 to about −100 between 5k and 15k steps.

**Q2 — Stability.** Very stable, both during training and at test.
* All 12 tested checkpoints (3 seeds × best/final × 2 algorithms) swing up in **100 % of the 100 test episodes**.
* Test durations stay in a narrow band. The 5th–95th percentile is 62–120 steps; the selected agents last
  80.4 ± 9.5 steps (DQN, range 64–126) and 76.3 ± 15.4 steps (DDQN, range 62–178, a single outlier at 178) (`05a`).
* Final weights perform the same as the best checkpoints (−83 to −87 DQN, −75 to −80 DDQN): no forgetting.
* Validation return is flat from 25k steps onwards in every seed (`02b`).

Seed-to-seed spread is small (per-seed means within 8 steps).

**Q3 — Effect of each hyper-parameter.**
* **γ.** The most important setting together with lr (Optuna importance 0.28 / 0.33). γ = 0.9 fails (−284 / −339):
  the swing-up needs ~80 steps, and 0.9⁸⁰ ≈ 2·10⁻⁴, so the goal is invisible to the value function. γ = 0.95 reaches
  about −100. γ = 0.99–0.999 gives about −80.
* **Learning rate.** The most important setting overall (importance 0.45 / 0.60). 1e-4 is too slow (−92); 5e-4 to
  1e-3 is best; 5e-3 is still fine for DQN (−79) but worse for DDQN (−88).
* **ε-decay.** Hardly matters (−79 to −89). The termination reward is reached easily by random swinging, so
  exploration is not the bottleneck.
* **Replay memory.** Mild effect. 10k is best (−76 / −79), 1k slightly worse (−84 / −88) because recent,
  correlated data dominates.
* **Batch size.** 32 to 128 is equivalent; 512 is slightly worse for DDQN (−92) and doubles the time (219–244 s
  vs 100 s for batch 32).

**Q4 — Suitability.** Acrobot is the best fit of the three tasks. A uniform-random policy never swings up (−500 in
all 100 episodes), yet both algorithms learn in about 15k steps on every seed and every reasonable configuration.
They end well past the usual −100 "solved" threshold with low variance. The reason is that the reward (−1 per step
until the goal) gives a constant, dense learning signal, and random exploration reaches the goal often enough. DDQN
is as good as DQN but not better: over-estimation is small, and DQN even slightly *under*-estimates its start-state
value.

### 7.3 MountainCar-v0

**Q1 — Time and performance.**

*Time.* Both final configurations use batch 256. DDQN takes 501 ± 4 s vs 463 ± 9 s, i.e. **8 % slower**; the paired
OFAT median is 2.6 %.

*Performance.* The two are indistinguishable:
* Pooled test return −144.3 vs −140.2.
* Both algorithms fail on the same seed (102) and solve the other two.
* OFAT paired comparison: −153.5 vs −150.4, with DDQN better in 13, tied in 5 and worse in 18 of 36 pairs.

The selected DQN agent is a little more consistent at test (100 % solved, 100.6 ± 9.0 steps) than the selected DDQN
agent (95 % solved, 108.9 ± 25.9 steps).

**Q2 — Stability.** This is the least stable task, and it is unstable in three different ways.
1. *Across seeds it is bimodal.* An agent either never reaches the flag during training — seed 102 for both
   algorithms, 0 % at test (all 100 episodes time out at 200 steps) — or learns a good policy (seeds 100/101:
   95–100 % solved, durations 84–145 steps at the 5th–95th percentile; `05b`).
2. *Within a solved agent, the test duration is fairly tight.* The selected DQN runs 100.6 ± 9.0 steps (range
   83–110). The selected DDQN runs 108.9 ± 25.9 steps, with 5 timeouts among the 100 episodes (`05a`).
3. *After solving, the value function diverges* in about 2/3 of solving runs (35 of 55 over all stages; DQN 18/28,
   DDQN 17/27). The TD loss grows to 10³–10⁴ (`03_train_loss.png`). The final weights predict Q(s₀) = +4,250 (DQN
   seed 100) and +28,555 / +5,885 (DDQN seeds 100/101), although every return is negative. The greedy *policy* survives
   this for a while: final-weight agents still solve 97–100 % of test episodes, but more slowly (−131 to −135 vs −101
   to −124). This is the classic "deadly triad" of off-policy bootstrapping with function approximation. It never
   occurred on CartPole or Acrobot (0 of 192 runs).

**Q3 — Effect of each hyper-parameter.**
* **ε-decay.** The most important setting (Optuna importance 0.38 / 0.34). Slow decay (τ = 60k) gives the best and
  most reliable OFAT result (−115 / −117 with std 15–22, against −119 / −168 with std 21–42 for the base). Fast decay
  (3k) is worse. The selected configurations also decay slowly (DQN τ ≈ 32k). More random actions means more chances
  to hit the flag, which is the bottleneck.
* **γ.** It must be large. γ = 0.9 and 0.95 fail (−162 to −200): reaching the flag takes 100+ steps, so its value is
  discounted away. γ = 0.98–0.999 all work, and 0.98 was chosen by Optuna for both algorithms.
* **Batch size.** Larger is better: 512 gives DQN −101 ± 2 (the best OFAT point) but costs 1.5× the time (770 s vs
  532 s). 32 is clearly worse (−164 / −167). Larger batches revisit the rare successful transitions more often.
* **Learning rate.** 1e-3 is best. 1e-4 is too slow (−180 / −145). 5e-3 fails completely (−189 / −200) because
  values are already unstable here.
* **Replay memory.** No consistent effect: the 1k / 10k / 50k means overlap within their seed spreads of ±25–45.

**Q4 — Suitability.** In their plain ε-greedy form, DQN and DDQN are **poorly suited** to MountainCar. The reward is
−1 everywhere until the flag, which a random policy never reaches (−200 in all 100 episodes). The agent learns only
if ε-greedy dithering happens to reach the goal, which failed on 1 of 3 seeds in the final runs and on about half of
all 102 runs. When it does learn, the result is near-optimal (−100 to −110, at the usual −110 "solved" threshold).
But the values then tend to diverge, so checkpoint selection is essential.

DDQN does not help, because MountainCar's difficulty is exploration and value-function stability, not
over-estimation (start-state bias at the best checkpoints is about −1 for both algorithms). The tasks this needs
were **not tested here** and are listed only as directions: directed exploration (count- or novelty-based bonuses,
optimistic initial values as in lecture slide 14), reward shaping, input normalisation, n-step returns, or a lower
learning rate late in training.

### 7.4 Cross-environment conclusions
* **Time.** DDQN costs +3–6 % per update on identical settings, which is negligible. Batch size is what drives
  training time (about linear, ×1.8 from 32 to 512).
* **Performance.** DDQN never beats DQN in a statistically meaningful way on these tasks. This matches the theory in
  the lecture: double Q-learning fixes maximisation bias, which matters with many actions and noisy value estimates.
  These problems are deterministic with 2–3 actions, and the measured bias is small for both algorithms.
* **Hyper-parameters.**
  * γ must cover the task horizon (≥ 0.98 for 80–150-step tasks).
  * The learning rate has a sweet spot around 5e-4 to 1e-3.
  * ε-decay should be fast for dense-reward balancing (CartPole) and slow for sparse-reward exploration
    (MountainCar).
  * Replay size matters little in these small problems.
* **Stability.** Stability, not peak score, separates the environments. Without keeping the best validation
  checkpoint, two CartPole agents would fail the test (79 and 168 steps instead of 500). Three of the four solving
  MountainCar agents would also ship with diverged Q-values and slower policies (−131 to −135 instead of −101 to −124).

## 8. Limitations and interpretations
* **Seeds.** Three seeds per final configuration and per OFAT point is a compute compromise. All stages together took
  about 2.5 wall-clock hours on 24 workers, roughly 50 core-hours. Differences smaller than the reported seed spread are not claimed as real.
* **Timing.** All runs share a hybrid 8P + 12E-core CPU with 24 parallel workers. Wall-clock times therefore depend on
  which core the OS used. The final 18 runs ran together under equal load, and the paired OFAT ratio is reported as
  the cleaner algorithm-time comparison.
* **What "best" means.** The assignment asks for the best setup. It is defined here as the best mean validation return
  over 3 seeds after the Optuna search, and is reported per (environment, algorithm). The base and the tuned
  configurations are both shown, so the effect of tuning is visible.
* **Test episode duration.** Interpreted as the number of environment steps per test episode (reported per episode),
  plus the wall-clock time of the 100-episode evaluation.
* **Visual chart conventions.** Charts are matplotlib, generated from the recorded results by `make_plots.py` and
  logged to MLflow. They replace "charts generated by Weights & Biases"; the same metrics can be charted live in the
  MLflow UI.
