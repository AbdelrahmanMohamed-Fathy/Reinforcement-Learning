"""All experiment charts (matplotlib, static PNG). Every figure covers the three environments.

Inputs are the JSON files written by the experiments (results/final, results/ofat,
results/optuna, results/benchmark); outputs go to figures/ and are logged to MLflow.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ENV_IDS, PROJECT_ROOT, STUDIED_HPARAMS, load_json

RESULTS = PROJECT_ROOT / "results"
FIG = PROJECT_ROOT / "figures"

# validated categorical palette (slots 1-3), recessive ink/grid
COL = {"dqn": "#2a78d6", "ddqn": "#eb6834", "random": "#8a8984"}
LABEL = {"dqn": "DQN", "ddqn": "DDQN", "random": "random policy"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "font.family": "DejaVu Sans", "axes.axisbelow": True, "axes.grid.axis": "y",
})


def _save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return p


def _load_dir(d: Path) -> list[dict]:
    return [load_json(p) for p in sorted(d.glob("*.json"))] if d.exists() else []


def load_final() -> dict:
    out = {}
    for env in ENV_IDS:
        for algo in ("dqn", "ddqn"):
            runs = [r for r in _load_dir(RESULTS / "final" / env / algo)]
            if runs:
                out[(env, algo)] = runs
    return out


def _smooth(y: np.ndarray, w: int) -> np.ndarray:
    if len(y) == 0:
        return y
    c = np.cumsum(np.insert(np.asarray(y, float), 0, 0.0))
    out = np.empty(len(y))
    for i in range(len(y)):
        lo = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def _on_grid(runs, key, grid, w=20, nan_ok=False):
    """Moving-average per run, interpolated onto a common env-step grid -> (n_runs, len(grid))."""
    rows = []
    for r in runs:
        x = np.asarray(r["episodes"]["end_step"], float)
        y = np.asarray(r["episodes"][key], float)
        if nan_ok:
            m = ~np.isnan(y)
            x, y = x[m], y[m]
        if len(x) < 2:
            continue
        ys = _smooth(y, w)
        row = np.interp(grid, x, ys, left=np.nan, right=ys[-1])
        rows.append(row)
    return np.array(rows)


def _band(ax, grid, M, algo, label=None):
    mean = np.nanmean(M, axis=0)
    ax.fill_between(grid, np.nanmin(M, axis=0), np.nanmax(M, axis=0), color=COL[algo], alpha=0.15, lw=0)
    ax.plot(grid, mean, color=COL[algo], label=label or LABEL[algo])


def _env_axes(n_rows=1, height=3.6):
    fig, axes = plt.subplots(n_rows, 3, figsize=(15, height * n_rows), squeeze=False)
    return fig, axes


def curves(final, key, name, ylabel, title, log=False, w=20):
    fig, axes = _env_axes()
    for j, env in enumerate(ENV_IDS):
        ax = axes[0, j]
        for algo in ("dqn", "ddqn"):
            runs = final.get((env, algo))
            if not runs:
                continue
            total = runs[0]["config"]["total_steps"]
            grid = np.linspace(0, total, 300)
            M = _on_grid(runs, key, grid, w=w, nan_ok=(key == "loss"))
            if len(M):
                _band(ax, grid, M, algo, f"{LABEL[algo]} (mean of {len(M)} seeds, band = min–max)")
        ax.set_title(env)
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        ax.legend(loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return _save(fig, name)


def epsilon_curves(final):
    fig, axes = _env_axes()
    for j, env in enumerate(ENV_IDS):
        ax = axes[0, j]
        for algo, ls in (("dqn", "-"), ("ddqn", "--")):
            runs = final.get((env, algo))
            if not runs:
                continue
            c = runs[0]["config"]
            x = np.linspace(0, c["total_steps"], 400)
            eps = c["eps_end"] + (c["eps_start"] - c["eps_end"]) * np.exp(-x / c["eps_decay"])
            ax.plot(x, eps, color=COL[algo], ls=ls, label=f"{LABEL[algo]} schedule (decay τ={c['eps_decay']:.0f} steps)")
            r = runs[0]["episodes"]
            ax.plot(r["end_step"], r["epsilon"], "o", ms=2.5, color=COL[algo], alpha=0.5)
        ax.set_title(env)
        ax.set_xlabel("environment steps")
        ax.set_ylabel("ε (exploration probability)")
        ax.set_ylim(0, 1.02)
        ax.legend()
    fig.suptitle("Epsilon decay: ε = ε_end + (ε_start − ε_end)·exp(−step/τ)   (dots = value at each episode end, seed 1)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return _save(fig, "04_epsilon_decay")


def validation_curves(final):
    fig, axes = _env_axes()
    for j, env in enumerate(ENV_IDS):
        ax = axes[0, j]
        for algo in ("dqn", "ddqn"):
            for k, r in enumerate(final.get((env, algo), [])):
                ev = r["evals"]
                ax.plot(ev["step"], ev["reward_mean"], color=COL[algo], alpha=0.85, lw=1.4,
                        marker="o", ms=3, label=LABEL[algo] if k == 0 else None)
        ax.set_title(env)
        ax.set_xlabel("environment steps")
        ax.set_ylabel("greedy validation return (10 eps)")
        ax.legend()
    fig.suptitle("Greedy validation return during training (one line per seed) — used to pick the checkpoint",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return _save(fig, "02b_validation_return")


def test_per_episode(final, summary):
    """Test-episode duration for each of the 100 episodes of the selected agents (Q2)."""
    fig, axes = _env_axes(2, 3.4)
    for j, env in enumerate(ENV_IDS):
        for i, metric in enumerate(("lengths", "rewards")):
            ax = axes[i, j]
            for algo in ("dqn", "ddqn"):
                runs = final.get((env, algo))
                if not runs:
                    continue
                sel = summary.get(env, {}).get(algo, {}).get("selected_seed", runs[0]["config"]["seed"])
                r = next(x for x in runs if x["config"]["seed"] == sel)
                y = np.asarray(r["test_best"][metric])
                ax.plot(np.arange(1, len(y) + 1), y, color=COL[algo], lw=1.3, marker="o", ms=2.5,
                        label=f"{LABEL[algo]} (seed {sel}): {y.mean():.1f} ± {y.std():.1f}")
            ax.set_title(env if i == 0 else "")
            ax.set_xlabel("test episode")
            ax.set_ylabel("episode duration (steps)" if metric == "lengths" else "episode return")
            ax.legend(loc="best")
    fig.suptitle("100 greedy test episodes of the selected agents (test seeds 1,000,000–1,000,099)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return _save(fig, "05a_test_duration_per_episode")


def test_distributions(final, metric, name, ylabel, title):
    fig, axes = _env_axes(1, 4.0)
    for j, env in enumerate(ENV_IDS):
        ax = axes[0, j]
        data, labels, cols = [], [], []
        for algo in ("dqn", "ddqn"):
            for r in final.get((env, algo), []):
                for which in ("test_best", "test_final"):
                    data.append(np.asarray(r[which][metric], float))
                    labels.append(f"{LABEL[algo]}\ns{r['config']['seed']}\n{'best' if which == 'test_best' else 'final'}")
                    cols.append(COL[algo])
        if not data:
            continue
        pos = np.arange(1, len(data) + 1)
        parts = ax.violinplot(data, positions=pos, showextrema=False, widths=0.85)
        for b, c in zip(parts["bodies"], cols):
            b.set_facecolor(c)
            b.set_alpha(0.25)
            b.set_edgecolor("none")
        ax.boxplot(data, positions=pos, widths=0.25, showfliers=False,
                   medianprops=dict(color=INK, lw=1.2), boxprops=dict(color=INK2), whiskerprops=dict(color=INK2),
                   capprops=dict(color=INK2))
        for p, d, c in zip(pos, data, cols):
            jitter = np.random.default_rng(0).uniform(-0.18, 0.18, len(d))
            ax.scatter(p + jitter, d, s=6, color=c, alpha=0.55, lw=0)
            ax.text(p, ax.get_ylim()[1] if False else np.max(d), f"{d.mean():.0f}\n±{d.std():.0f}", ha="center",
                    va="bottom", fontsize=7, color=INK2)
        ax.set_xticks(pos, labels, fontsize=7)
        ax.set_title(env)
        ax.set_ylabel(ylabel)
        ax.margins(y=0.15)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    return _save(fig, name)


def time_comparison(final, ofat):
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    width = 0.36
    x = np.arange(len(ENV_IDS))
    for k, algo in enumerate(("dqn", "ddqn")):
        m, s = [], []
        for env in ENV_IDS:
            t = [r["timing"]["train_time_s"] for r in final.get((env, algo), [])]
            m.append(np.mean(t) if t else np.nan)
            s.append(np.std(t) if t else 0)
        bars = axes[0].bar(x + (k - 0.5) * width, m, width * 0.92, yerr=s, color=COL[algo], label=LABEL[algo],
                           error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for b, v in zip(bars, m):
            axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}s", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].set_xticks(x, ENV_IDS)
    axes[0].set_ylabel("training time (s, excl. validation)")
    axes[0].set_title("Final runs: wall-clock training time (mean ± std over seeds)")
    axes[0].legend()

    # paired OFAT comparison: identical configs & seeds for DQN and DDQN
    ratios = {}
    for env in ENV_IDS:
        by = {}
        for r in ofat.get(env, []):
            by[(r["config"]["algo"], r["ofat"]["label"], r["ofat"]["seed"])] = r["timing"]["train_time_s"]
        ratios[env] = [by[("ddqn", l, s)] / by[("dqn", l, s)] for (a, l, s) in by if a == "dqn" and ("ddqn", l, s) in by]
    data = [ratios[e] for e in ENV_IDS if ratios[e]]
    if data:
        axes[1].boxplot(data, widths=0.4, showfliers=True, medianprops=dict(color=INK))
        for i, d in enumerate(data, 1):
            axes[1].scatter(i + np.random.default_rng(1).uniform(-0.12, 0.12, len(d)), d, s=10, color=COL["ddqn"], alpha=0.6)
            axes[1].text(i + 0.25, np.median(d), f"median {np.median(d):.3f}", fontsize=8, color=INK2, va="center")
        axes[1].axhline(1.0, color=INK2, lw=1, ls="--")
        axes[1].set_xticks(range(1, len(data) + 1), [e for e in ENV_IDS if ratios[e]])
    axes[1].set_ylabel("DDQN time / DQN time")
    axes[1].set_title("Paired OFAT runs (same config & seed): DDQN/DQN training-time ratio")
    fig.tight_layout()
    return _save(fig, "08_training_time")


def load_ofat() -> dict:
    out = defaultdict(list)
    for env in ENV_IDS:
        for algo in ("dqn", "ddqn"):
            out[env] += _load_dir(RESULTS / "ofat" / env / algo)
    return out


def ofat_charts(ofat) -> list[Path]:
    paths = []
    for env in ENV_IDS:
        runs = ofat.get(env, [])
        if not runs:
            continue
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.8), sharey=True)
        base_vals = {}
        from .config import ENV_DEFAULTS, ofat_grid

        grid = ofat_grid(env)
        for hp in STUDIED_HPARAMS:
            base_vals[hp] = ENV_DEFAULTS[env][hp]
        for i, hp in enumerate(STUDIED_HPARAMS):
            ax = axes[i]
            values = grid[hp]
            for k, algo in enumerate(("dqn", "ddqn")):
                means, stds = [], []
                for v in values:
                    sel = [r for r in runs if r["config"]["algo"] == algo and (
                        (r["ofat"]["hp"] == hp and np.isclose(float(r["ofat"]["value"]), float(v))) or
                        (r["ofat"]["hp"] is None and np.isclose(float(v), float(base_vals[hp]))))]
                    obj = [r["hpo"]["objective"] for r in sel]
                    means.append(np.mean(obj) if obj else np.nan)
                    stds.append(np.std(obj) if obj else 0)
                    xs = np.full(len(obj), values.index(v) + (k - 0.5) * 0.18)
                    ax.scatter(xs, obj, s=12, color=COL[algo], alpha=0.45, lw=0)
                ax.errorbar(np.arange(len(values)) + (k - 0.5) * 0.18, means, yerr=stds, color=COL[algo], marker="o",
                            ms=6, lw=1.8, capsize=3, label=LABEL[algo])
            ticks = [f"{v:g}" + ("\n(base)" if np.isclose(float(v), float(base_vals[hp])) else "") for v in values]
            ax.set_xticks(range(len(values)), ticks)
            ax.set_title({"gamma": "discount factor γ", "eps_decay": "ε decay τ (steps)", "lr": "learning rate",
                          "memory_size": "replay memory size", "batch_size": "batch size"}[hp])
            if i == 0:
                ax.set_ylabel("validation return (20 greedy eps)\nmean ± std over seeds")
        axes[0].legend()
        fig.suptitle(f"{env}: one-factor-at-a-time hyper-parameter study (other four HPs at base value; dots = seeds)",
                     x=0.01, ha="left", fontsize=12.5, color=INK)
        fig.tight_layout()
        paths.append(_save(fig, f"07a_hparam_ofat_{env}"))
    return paths


def ofat_learning_curves(ofat) -> list[Path]:
    """Validation-return curves per HP value (mean over seeds) — effect of each HP on *training*."""
    from .config import ENV_DEFAULTS, ofat_grid

    paths = []
    shades = ["#9ec5f0", "#2a78d6", "#123f75", "#000000"]
    for algo in ("dqn", "ddqn"):
        fig, axes = plt.subplots(3, 5, figsize=(20, 9.5), squeeze=False)
        any_data = False
        for row, env in enumerate(ENV_IDS):
            runs = [r for r in ofat.get(env, []) if r["config"]["algo"] == algo]
            grid = ofat_grid(env)
            for col, hp in enumerate(STUDIED_HPARAMS):
                ax = axes[row, col]
                base_v = ENV_DEFAULTS[env][hp]
                for k, v in enumerate(grid[hp]):
                    sel = [r for r in runs if (r["ofat"]["hp"] == hp and np.isclose(float(r["ofat"]["value"]), float(v)))
                           or (r["ofat"]["hp"] is None and np.isclose(float(v), float(base_v)))]
                    if not sel:
                        continue
                    any_data = True
                    steps = sel[0]["evals"]["step"]
                    M = np.array([r["evals"]["reward_mean"] for r in sel if len(r["evals"]["step"]) == len(steps)])
                    ax.plot(steps, M.mean(0), color=shades[k % len(shades)], lw=1.6,
                            label=f"{v:g}" + (" (base)" if np.isclose(float(v), float(base_v)) else ""))
                ax.legend(title=hp, fontsize=7, title_fontsize=7.5)
                if row == 0:
                    ax.set_title(hp)
                if col == 0:
                    ax.set_ylabel(f"{env}\nvalidation return")
                if row == 2:
                    ax.set_xlabel("environment steps")
        if any_data:
            fig.suptitle(f"{LABEL[algo]}: greedy validation return during training for each hyper-parameter value (mean over seeds)",
                         x=0.01, ha="left", fontsize=13, color=INK)
            fig.tight_layout()
            paths.append(_save(fig, f"07b_hparam_ofat_curves_{algo}"))
        else:
            plt.close(fig)
    return paths


def optuna_charts() -> list[Path]:
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), squeeze=False)
    any_data = False
    for j, env in enumerate(ENV_IDS):
        for i, algo in enumerate(("dqn", "ddqn")):
            ax = axes[i, j]
            p = RESULTS / "optuna" / env / algo / "trials.csv"
            if not p.exists():
                ax.set_visible(False)
                continue
            import pandas as pd

            df = pd.read_csv(p)
            df = df[df["state"] == "COMPLETE"].sort_values("number")
            any_data = True
            ax.scatter(df["number"], df["value"], s=14, color=COL[algo], alpha=0.6, lw=0, label="trial")
            ax.plot(df["number"], df["value"].cummax(), color=INK, lw=1.6, label="best so far")
            b = df.loc[df["value"].idxmax()]
            ax.annotate(f"best {b['value']:.1f}\n(trial {int(b['number'])})", (b["number"], b["value"]),
                        textcoords="offset points", xytext=(6, -22), fontsize=8, color=INK2)
            ax.set_title(f"{env} – {LABEL[algo]}")
            ax.set_xlabel("trial")
            ax.set_ylabel("objective (validation return)")
            ax.legend(loc="lower right")
    fig.suptitle("Optuna TPE search over γ, ε-decay, learning rate, memory size and batch size",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    paths = [_save(fig, "07c_optuna_history")] if any_data else []
    if not any_data:
        plt.close(fig)

    # importances
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    any_imp = False
    for j, env in enumerate(ENV_IDS):
        ax = axes[j]
        width = 0.38
        for k, algo in enumerate(("dqn", "ddqn")):
            p = RESULTS / "optuna" / env / algo / "summary.json"
            if not p.exists():
                continue
            imp = load_json(p).get("importances", {})
            if not imp:
                continue
            any_imp = True
            vals = [imp.get(hp, 0.0) for hp in STUDIED_HPARAMS]
            ax.barh(np.arange(5) + (k - 0.5) * width, vals, width * 0.9, color=COL[algo], label=LABEL[algo])
        ax.set_yticks(range(5), STUDIED_HPARAMS)
        ax.set_xlabel("fANOVA importance (share of objective variance)")
        ax.set_title(env)
        ax.legend()
    fig.suptitle("Optuna hyper-parameter importance", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    if any_imp:
        paths.append(_save(fig, "07d_optuna_importance"))
    else:
        plt.close(fig)
    return paths


def resource_charts(final) -> list[Path]:
    paths = []
    bpath = RESULTS / "benchmark" / "benchmark.json"
    if bpath.exists():
        rows = load_json(bpath)["rows"]
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
        a = [r for r in rows if r["part"] == "A-single"]
        labels = [f"{r['device']}\n{r['threads']} thr\nb{r['batch_size']}" for r in a]
        cols = [COL["dqn"] if r["device"] == "cpu" else COL["ddqn"] for r in a]
        bars = axes[0].bar(range(len(a)), [r["env_steps_per_s"] for r in a], color=cols, width=0.7)
        for b, r in zip(bars, a):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{r['env_steps_per_s']:.0f}", ha="center",
                         va="bottom", fontsize=8, color=INK2)
        axes[0].set_xticks(range(len(a)), labels, fontsize=7.5)
        axes[0].set_ylabel("env steps / s (1 update per step)")
        axes[0].set_title("Single training run (blue = CPU, orange = CUDA)")
        b = [r for r in rows if r["part"] == "B-parallel"]
        labels = [f"{r['parallel_runs']} × {r['device']}" for r in b]
        cols = [COL["dqn"] if r["device"] == "cpu" else COL["ddqn"] for r in b]
        bars = axes[1].bar(range(len(b)), [r["env_steps_per_s"] for r in b], color=cols, width=0.6)
        for bb, r in zip(bars, b):
            txt = f"{r['env_steps_per_s']:.0f}\nCPU {r['system_cpu_percent']:.0f}%"
            if r.get("gpu_util_percent") is not None:
                txt += f"\nGPU {r['gpu_util_percent']:.0f}%"
            axes[1].text(bb.get_x() + bb.get_width() / 2, bb.get_height(), txt, ha="center", va="bottom", fontsize=7.5,
                         color=INK2)
        axes[1].set_xticks(range(len(b)), labels)
        axes[1].set_ylabel("aggregate env steps / s")
        axes[1].set_title("N independent runs in parallel")
        axes[1].margins(y=0.25)
        fig.suptitle("Device benchmark: DQN on CartPole-v1, 128×128 MLP", x=0.01, ha="left", fontsize=13, color=INK)
        fig.tight_layout()
        paths.append(_save(fig, "09a_device_benchmark"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    metrics = [("sys/process_cpu_percent_mean", "process CPU % (100 = 1 core)"),
               ("sys/process_ram_mb_max", "peak process RAM (MB)")]
    width = 0.38
    for m_i, (key, lab) in enumerate(metrics):
        ax = axes[m_i]
        for k, algo in enumerate(("dqn", "ddqn")):
            vals = [np.mean([r["resources"]["summary"].get(key, np.nan) for r in final.get((env, algo), [])] or [np.nan])
                    for env in ENV_IDS]
            ax.bar(np.arange(3) + (k - 0.5) * width, vals, width * 0.92, color=COL[algo], label=LABEL[algo])
        ax.set_xticks(range(3), ENV_IDS)
        ax.set_ylabel(lab)
        ax.legend()
    ax = axes[2]
    for k, algo in enumerate(("dqn", "ddqn")):
        vals = [np.mean([r["timing"]["updates_per_s"] for r in final.get((env, algo), [])] or [np.nan]) for env in ENV_IDS]
        ax.bar(np.arange(3) + (k - 0.5) * width, vals, width * 0.92, color=COL[algo], label=LABEL[algo])
    ax.set_xticks(range(3), ENV_IDS)
    ax.set_ylabel("gradient updates / s")
    ax.legend()
    fig.suptitle("Resource use of the final runs (CPU, 1 torch thread per run, runs in parallel)",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    paths.append(_save(fig, "09b_resources_final"))
    return paths


def make_all() -> list[Path]:
    final = load_final()
    summary = load_json(RESULTS / "final" / "summary.json") if (RESULTS / "final" / "summary.json").exists() else {}
    ofat = load_ofat()
    paths = []
    if final:
        paths += [
            curves(final, "reward", "01_train_reward", "episode return (moving avg, 20 eps)",
                   "Training return: DQN vs DDQN (ε-greedy behaviour policy)"),
            validation_curves(final),
            curves(final, "length", "02_train_episode_length", "episode length (steps, moving avg 20)",
                   "Training episode length: DQN vs DDQN"),
            curves(final, "loss", "03_train_loss", "mean Huber TD loss per episode (moving avg 20)",
                   "Training loss (Huber/SmoothL1 TD error)", log=True),
            epsilon_curves(final),
            test_per_episode(final, summary),
            test_distributions(final, "lengths", "05b_test_duration_distribution", "test episode duration (steps)",
                               "Test episode duration distribution: 100 greedy episodes per agent (best and final checkpoint, every seed)"),
            test_distributions(final, "rewards", "06_test_reward_distribution", "test episode return",
                               "Test return distribution: 100 greedy episodes per agent (best and final checkpoint, every seed)"),
            time_comparison(final, ofat),
        ]
        paths += resource_charts(final)
    else:
        paths += resource_charts({})
    paths += ofat_charts(ofat)
    paths += ofat_learning_curves(ofat)
    paths += optuna_charts()
    return paths
