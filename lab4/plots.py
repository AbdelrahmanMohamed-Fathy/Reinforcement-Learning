"""Figures + summary tables for the report, from results/*.json. Also uploads every figure to a
W&B run (group "summary") so the charts live next to the per-run W&B charts.

    uv run python plots.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ac_lab.config import ALGOS, ENVS, GAMMAS, LRS, ROOT, SOLVED, load_json, save_json

RES, FIG = ROOT / "results", ROOT / "figures"
COLORS = {"a2c": "#1f77b4", "ppo": "#ff7f0e", "sac": "#2ca02c", "ddqn": "#7f7f7f"}
NAMES = {"a2c": "A2C", "ppo": "PPO", "sac": "SAC (discrete)", "ddqn": "DDQN (A3)"}
LAB3 = ROOT.parent / "lab3_submission" / "results" / "final" / "summary.json"


def runs(stage: str) -> list[dict]:
    return [load_json(p) for p in sorted((RES / stage).glob("*.json"))]


def by(rs, env=None, algo=None, **cfg):
    return [r for r in rs if (env is None or r["config"]["env"] == env)
            and (algo is None or r["config"]["algo"] == algo)
            and all(r["config"][k] == v for k, v in cfg.items())]


def steps_to_solve(r: dict, env: str):
    hit = [s for s, v in r["evals"] if v >= SOLVED[env]]
    return hit[0] if hit else None


def save(fig, name: str, saved: list) -> None:
    FIG.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=120)
    plt.close(fig)
    saved.append(FIG / name)


# ----------------------------------------------------------------------------- tuning
def fig_tuning(tune, saved, lines):
    lines += ["## Hyper-parameter grid (objective = mean greedy validation return of the last 3 evaluations;"
              " mean over seeds 0, 1)", ""]
    best = load_json(RES / "best_configs.json")
    for env in ENVS:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
        lines += [f"### {env}", "", "| algo | " + " | ".join(f"γ={g}" for g in GAMMAS) + " |",
                  "|---|" + "---|" * len(GAMMAS)]
        lo, hi = {"CartPole-v1": (0, 500), "Acrobot-v1": (-500, -60), "MountainCar-v0": (-200, -90)}[env]
        for ax, algo in zip(axes, ALGOS):
            m = np.full((len(LRS), len(GAMMAS)), np.nan)
            for i, lr in enumerate(LRS):
                for j, g in enumerate(GAMMAS):
                    rs = by(tune, env, algo, gamma=g, lr=lr)
                    if rs:
                        m[i, j] = np.mean([r["objective"] for r in rs])
            im = ax.imshow(m, cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
            for i in range(len(LRS)):
                for j in range(len(GAMMAS)):
                    b = best[env][algo]
                    star = "*" if (b["gamma"], b["lr"]) == (GAMMAS[j], LRS[i]) else ""
                    ax.text(j, i, f"{m[i, j]:.0f}{star}", ha="center", va="center",
                            color="w" if m[i, j] < (lo + hi) / 2 else "k", fontsize=9)
            ax.set_xticks(range(len(GAMMAS)), [str(g) for g in GAMMAS])
            ax.set_yticks(range(len(LRS)), [f"{lr:g}" for lr in LRS])
            ax.set_xlabel("discount factor γ"); ax.set_ylabel("learning rate")
            ax.set_title(NAMES[algo])
            lines += [f"| {NAMES[algo]} lr={lr:g} | " + " | ".join(
                f"{m[i, j]:.1f}" + (" **best**" if (best[env][algo]["gamma"], best[env][algo]["lr"])
                                    == (GAMMAS[j], lr) else "") for j in range(len(GAMMAS))) + " |"
                      for i, lr in enumerate(LRS)]
        fig.colorbar(im, ax=axes, shrink=0.8)
        fig.suptitle(f"{env}: grid search γ × learning rate (* = selected)")
        fig.savefig(FIG / f"01_tuning_{env}.png", dpi=120); plt.close(fig); saved.append(FIG / f"01_tuning_{env}.png")
        lines.append("")
    lines += ["### Selected configuration per environment × algorithm", "",
              "| env | algo | γ | lr | objective |", "|---|---|---|---|---|"]
    for env in ENVS:
        for algo in ALGOS:
            b = best[env][algo]
            lines.append(f"| {env} | {NAMES[algo]} | {b['gamma']} | {b['lr']:g} | {b['objective']:.1f} |")
    lines.append("")


# ----------------------------------------------------------------------------- final runs
def curve(r, key):
    s = r["train_series"].get(key, [])
    return np.array([a for a, _ in s]), np.array([b for _, b in s])


def fig_learning(final, saved):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for col, env in enumerate(ENVS):
        for algo in ALGOS:
            rs = by(final, env, algo)
            for k, r in enumerate(rs):
                x, y = np.array([s for s, _ in r["evals"]]), np.array([v for _, v in r["evals"]])
                axes[0, col].plot(x, y, color=COLORS[algo], alpha=0.8, label=NAMES[algo] if k == 0 else None)
                x, y = curve(r, "train_return")
                if len(y) > 20:
                    w = 20
                    axes[1, col].plot(x[w - 1:], np.convolve(y, np.ones(w) / w, "valid"), color=COLORS[algo],
                                      alpha=0.8, label=NAMES[algo] if k == 0 else None)
        for row, t in enumerate(("greedy validation return (10 eps)", "training episode return (moving avg 20)")):
            ax = axes[row, col]
            ax.axhline(SOLVED[env], ls="--", c="k", lw=0.8)
            ax.set_xscale("log"); ax.set_xlabel("env steps (log)"); ax.set_title(f"{env}: {t}")
            ax.legend(fontsize=8)
    fig.suptitle("Final runs: 3 seeds per algorithm (dashed = Gym 'solved' threshold)")
    save(fig, "02_learning_curves.png", saved)


def fig_losses(final, saved):
    keys = ["actor_loss", "critic_loss", "entropy"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    for col, env in enumerate(ENVS):
        for row, key in enumerate(keys):
            ax = axes[row, col]
            for algo in ALGOS:
                for k, r in enumerate(by(final, env, algo)):
                    x, y = curve(r, key)
                    ax.plot(x, y, color=COLORS[algo], alpha=0.6, lw=0.8, label=NAMES[algo] if k == 0 else None)
            ax.set_xscale("log"); ax.set_title(f"{env}: {key}"); ax.set_xlabel("env steps (log)")
            if key == "critic_loss":
                ax.set_yscale("log")
            ax.legend(fontsize=8)
    save(fig, "03_losses_entropy.png", saved)


def selected(final, env, algo):
    """The agent in the video / checkpoints/<env>/<algo>.pt (chosen on validation by run.py final)."""
    name = load_json(RES / "final_selected.json")[env][algo]["selected_run"]
    return next(r for r in final if r["name"] == name)


def confirmation_table(lines):
    sel = load_json(RES / "final_selected.json")
    allr = {r["name"]: r for r in runs("final")}
    lines += ["## Confirmation stage (top-2 grid configs retrained on seeds 100-102; chosen on the mean validation"
              " objective; test return shown for information only)", "",
              "| env | algo | candidate | γ | lr | grid objective (seeds 0, 1) | validation objective (seeds 100-102) |"
              " test return per seed | chosen |", "|---|---|---|---|---|---|---|---|---|"]
    best = load_json(RES / "best_configs.json")
    for env in ENVS:
        for algo in ALGOS:
            for c, g in zip(sel[env][algo]["candidates"], best[env][algo]["top"]):
                tests = ", ".join(f"{allr[n]['test_mean']:.1f}" for n in c["names"])
                lines.append(f"| {env} | {NAMES[algo]} | #{c['rank']} | {c['gamma']} | {c['lr']:g} | {g['objective']:.1f} |"
                             f" {c['objective']:.1f} | {tests} | {'**yes**' if c['rank'] == sel[env][algo]['rank'] else ''} |")
    lines.append("")


def fig_test_duration(final, saved):
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for col, env in enumerate(ENVS):
        ax = axes[0, col]
        for algo in ALGOS:
            r = selected(final, env, algo)
            ax.plot(range(1, 101), r["test"]["lengths"], ".-", ms=3, lw=0.7, color=COLORS[algo],
                    label=f"{NAMES[algo]} (seed {r['config']['seed']})")
        ax.set_title(f"{env}: duration of each of the 100 test episodes\n(selected agent)")
        ax.set_xlabel("test episode"); ax.set_ylabel("episode duration (steps)"); ax.legend(fontsize=8)
        ax = axes[1, col]
        data, labels = [], []
        for algo in ALGOS:
            for r in by(final, env, algo):
                data.append(r["test"]["lengths"]); labels.append(f"{algo.upper()}\ns{r['config']['seed']}")
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for patch, algo in zip(bp["boxes"], [a for a in ALGOS for _ in by(final, env, a)]):
            patch.set_facecolor(COLORS[algo]); patch.set_alpha(0.5)
        ax.set_title(f"{env}: test duration per seed (100 episodes each)")
        ax.set_ylabel("steps"); ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Stability of the trained agents: test episode duration "
                 "(CartPole: longer = better; Acrobot / MountainCar: shorter = better)")
    save(fig, "04_test_duration.png", saved)


def fig_time(final, saved):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    w = 0.25
    for k, algo in enumerate(ALGOS):
        t = [np.mean([r["train_seconds"] for r in by(final, env, algo)]) for env in ENVS]
        e = [np.std([r["train_seconds"] for r in by(final, env, algo)]) for env in ENVS]
        axes[0].bar(np.arange(3) + (k - 1) * w, t, w, yerr=e, color=COLORS[algo], label=NAMES[algo])
        st = []
        for env in ENVS:
            v = [steps_to_solve(r, env) for r in by(final, env, algo)]
            v = [x for x in v if x is not None]
            st.append(np.median(v) if v else np.nan)
        axes[1].bar(np.arange(3) + (k - 1) * w, st, w, color=COLORS[algo], label=NAMES[algo])
    axes[0].set_title("wall-clock training time per run (s)"); axes[0].set_ylabel("seconds")
    axes[1].set_title("env steps until greedy validation first reaches the 'solved' threshold\n(median over seeds that reach it)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xticks(range(3), ENVS); ax.legend(fontsize=8, ncol=3, loc="upper center")
        ax.set_ylim(top=ax.get_ylim()[1] * (1.25 if ax.get_yscale() == "linear" else 3))
    save(fig, "05_training_time.png", saved)


def fig_plain(final, plain, saved):
    if not plain:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for algo in ALGOS:
        for k, (rs, ls) in enumerate(((by(final, "MountainCar-v0", algo), "-"), (by(plain, "MountainCar-v0", algo), ":"))):
            for j, r in enumerate(rs):
                x, y = np.array([s for s, _ in r["evals"]]), np.array([v for _, v in r["evals"]])
                lab = f"{NAMES[algo]} {'shaped' if k == 0 else 'original reward'}" if j == 0 else None
                axes[0].plot(x, y, ls, color=COLORS[algo], label=lab)
    axes[0].set_xscale("log"); axes[0].set_xlabel("env steps (log)"); axes[0].set_ylabel("greedy validation return")
    axes[0].set_title("MountainCar-v0: with vs without reward shaping (training)"); axes[0].legend(fontsize=7)
    data, labels = [], []
    for algo in ALGOS:
        data += [np.concatenate([r["test"]["returns"] for r in by(final, "MountainCar-v0", algo)]),
                 np.concatenate([r["test"]["returns"] for r in by(plain, "MountainCar-v0", algo)])]
        labels += [f"{algo.upper()}\nshaped", f"{algo.upper()}\noriginal"]
    axes[1].boxplot(data, tick_labels=labels)
    axes[1].set_title("100-episode test return, 3 seeds pooled\n(the test always uses the original reward)")
    save(fig, "06_mountaincar_shaping.png", saved)


def tables(final, plain, lines):
    lines += ["## Final runs (chosen γ/lr; seeds 100, 101, 102; 100 greedy test episodes each, test env seeds"
              " 1,000,000-1,000,099; best-validation checkpoint)", "",
              "| env | algo | γ | lr | env steps | train time (s) | steps to solve (per seed) | test return per seed |"
              " pooled 300 eps return | pooled test duration (steps) | selected seed: return / duration [min, max] |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    summary = {}
    for env in ENVS:
        for algo in ALGOS:
            rs = by(final, env, algo)
            if not rs:
                continue
            c = rs[0]["config"]
            ret = np.concatenate([r["test"]["returns"] for r in rs])
            dur = np.concatenate([r["test"]["lengths"] for r in rs])
            sel = selected(final, env, algo)
            sl = np.array(sel["test"]["lengths"])
            sts = [steps_to_solve(r, env) for r in rs]
            ts = [r["train_seconds"] for r in rs]
            lines.append(
                f"| {env} | {NAMES[algo]} | {c['gamma']} | {c['lr']:g} | {c['total_steps']:,} | "
                f"{np.mean(ts):.0f} ± {np.std(ts):.0f} | {', '.join('—' if s is None else f'{s:,}' for s in sts)} | "
                f"{', '.join(f'{r['test_mean']:.1f}' for r in rs)} | {ret.mean():.1f} ± {ret.std():.1f} | "
                f"{dur.mean():.1f} ± {dur.std():.1f} | {sel['test_mean']:.1f} ± {sel['test_std']:.1f} / "
                f"{sl.mean():.1f} [{sl.min()}, {sl.max()}] (seed {sel['config']['seed']}) |")
            summary.setdefault(env, {})[algo] = dict(
                gamma=c["gamma"], lr=c["lr"], total_steps=c["total_steps"],
                train_seconds_mean=float(np.mean(ts)), steps_to_solve=sts,
                test_mean_per_seed=[r["test_mean"] for r in rs],
                pooled_return_mean=float(ret.mean()), pooled_return_std=float(ret.std()),
                pooled_duration_mean=float(dur.mean()), pooled_duration_std=float(dur.std()),
                solved_fraction=float(np.mean(ret >= SOLVED[env])),
                selected_seed=sel["config"]["seed"], selected_test_mean=sel["test_mean"],
                selected_test_std=sel["test_std"],
                test_seconds_per_episode=float(np.mean(np.concatenate([r["test"]["seconds"] for r in rs]))))
    lines.append("")
    if plain:
        lines += ["## MountainCar-v0 without reward shaping (same γ/lr/budget as the final runs; seeds 100-102)", "",
                  "| algo | test return per seed | pooled return | episodes reaching the flag |", "|---|---|---|---|"]
        for algo in ALGOS:
            rs = by(plain, "MountainCar-v0", algo)
            ret = np.concatenate([r["test"]["returns"] for r in rs])
            lines.append(f"| {NAMES[algo]} | {', '.join(f'{r['test_mean']:.1f}' for r in rs)} | "
                         f"{ret.mean():.1f} ± {ret.std():.1f} | {np.mean(ret > -200) * 100:.0f} % |")
            summary["MountainCar-v0"][algo]["plain_pooled_return_mean"] = float(ret.mean())
        lines.append("")
    if LAB3.exists():
        lab3 = load_json(LAB3)
        lines += ["## Assignment 3 DDQN (same 100 test seeds; 60k env steps; 3 seeds pooled)", "",
                  "| env | DDQN pooled return | DDQN train time (s) |", "|---|---|---|"]
        for env in ENVS:
            a = lab3[env]["ddqn"]["across_seeds"]
            lines.append(f"| {env} | {a['test_best_reward_mean']:.1f} ± {a['pooled_test_best_reward_std']:.1f} | "
                         f"{a['train_time_s']:.0f} |")
            summary[env]["ddqn_assignment3"] = dict(pooled_return_mean=a["test_best_reward_mean"],
                                                    pooled_return_std=a["pooled_test_best_reward_std"],
                                                    train_seconds_mean=a["train_time_s"], total_steps=60_000)
        lines.append("")
    save_json(summary, RES / "final_summary.json")


def upload(saved):
    try:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "cmps458-a4-actor-critic"), name="summary-figures",
                         group="summary", mode=os.environ.get("WANDB_MODE", "offline"), dir=str(ROOT),
                         settings=wandb.Settings(silent=True))
        run.log({p.stem: wandb.Image(str(p)) for p in saved})
        run.finish()
    except Exception as e:  # noqa: BLE001 - figures are already on disk
        print("W&B upload skipped:", e)


def main():
    FIG.mkdir(exist_ok=True)
    tune, final, plain = runs("tune"), runs("final"), runs("plain")
    if final:   # keep only the runs of the chosen candidate of every env x algo
        sel = load_json(RES / "final_selected.json")
        keep = {n for env in sel for algo in sel[env] for n in sel[env][algo]["runs"]}
        final = [r for r in final if r["name"] in keep]
    saved, lines = [], ["# Summary tables (generated by plots.py)", ""]
    if tune:
        fig_tuning(tune, saved, lines)
    if final:
        fig_learning(final, saved); fig_losses(final, saved); fig_test_duration(final, saved)
        fig_time(final, saved); fig_plain(final, plain, saved)
        confirmation_table(lines); tables(final, plain, lines)
    (RES / "summary_tables.md").write_text("\n".join(lines), encoding="utf-8")
    upload(saved)
    print(f"{len(saved)} figures -> {FIG}; tables -> {RES / 'summary_tables.md'}")


if __name__ == "__main__":
    main()
