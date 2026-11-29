"""Aggregate all recorded results into the Markdown tables quoted in REPORT.md."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .config import ENV_DEFAULTS, ENV_IDS, PROJECT_ROOT, STUDIED_HPARAMS, load_json, ofat_grid
from .plots import load_final, load_ofat

RESULTS = PROJECT_ROOT / "results"
L = {"dqn": "DQN", "ddqn": "DDQN"}


def _ms(xs, nd=1):
    xs = np.asarray(xs, float)
    return f"{xs.mean():.{nd}f} ± {xs.std():.{nd}f}" if len(xs) else "–"


def final_tables(final, summary) -> list[str]:
    out = ["## Final runs (selected config, seeds 100–102, 100 test episodes each, test seeds 1,000,000–1,000,099)", ""]
    for env in ENV_IDS:
        out += [f"### {env}", "",
                "| algo | train time (s) | env steps/s | episodes | best-ckpt test return: per-seed means | pooled 300 eps (mean ± std) | test duration pooled (steps) | final-weights test return (per-seed means) | selected seed: return | selected seed: duration |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for algo in ("dqn", "ddqn"):
            runs = final.get((env, algo), [])
            if not runs:
                continue
            tb = [r["test_best"] for r in runs]
            tf = [r["test_final"] for r in runs]
            sel = summary.get(env, {}).get(algo, {})
            st = sel.get("selected_test", {})
            out.append(
                f"| {L[algo]} | {_ms([r['timing']['train_time_s'] for r in runs], 0)} | "
                f"{np.mean([r['timing']['steps_per_s'] for r in runs]):.0f} | "
                f"{np.mean([r['timing']['n_episodes'] for r in runs]):.0f} | "
                + ", ".join(f"{t['reward_mean']:.1f}" for t in tb) + " | "
                f"{_ms(sum((t['rewards'] for t in tb), []))} | {_ms(sum((t['lengths'] for t in tb), []))} | "
                + ", ".join(f"{t['reward_mean']:.1f}" for t in tf) + " | "
                f"{st.get('reward_mean', float('nan')):.1f} ± {st.get('reward_std', float('nan')):.1f} (seed {sel.get('selected_seed', '?')}) | "
                f"{st.get('length_mean', float('nan')):.1f} ± {st.get('length_std', float('nan')):.1f} [{st.get('length_min', '?')}, {st.get('length_max', '?')}] |"
            )
        rnd = summary.get(env, {}).get("random")
        if rnd:
            out.append(f"| random | – | – | – | – | {rnd['reward_mean']:.1f} ± {rnd['reward_std']:.1f} | "
                       f"{rnd['length_mean']:.1f} ± {rnd['length_std']:.1f} | – | – | – |")
        # extra: evaluation time + selection info
        out.append("")
        for algo in ("dqn", "ddqn"):
            runs = final.get((env, algo), [])
            if runs:
                out.append(f"* {L[algo]}: 100-episode test wall time {_ms([r['test_best']['duration_s'] for r in runs], 2)} s; "
                           f"best checkpoint at steps {[r['best_step'] for r in runs]} of {runs[0]['config']['total_steps']}; "
                           f"selection score (20 eps) {[round(r['selection']['reward_mean'], 1) for r in runs]}")
        out.append("")
    return out


def config_table() -> list[str]:
    p = RESULTS / "best_configs.json"
    if not p.exists():
        return []
    data = load_json(p)
    out = ["## Selected hyper-parameters (best mean objective in the confirmation stage; base values in brackets)", "",
           "| env | algo | γ | ε-decay τ (steps) | learning rate | memory size | batch size | objective, 3 seeds (candidate) |",
           "|---|---|---|---|---|---|---|---|"]
    for env in ENV_IDS:
        b = ENV_DEFAULTS[env]
        for algo in ("dqn", "ddqn"):
            c = data["best_configs"].get(env, {}).get(algo)
            if not c:
                continue
            s = data.get("source", {}).get(env, {}).get(algo, {})
            out.append(f"| {env} | {L[algo]} | {c['gamma']} [{b['gamma']}] | {c['eps_decay']:.0f} [{b['eps_decay']}] | "
                       f"{c['lr']:.2e} [{b['lr']:g}] | {c['memory_size']} [{b['memory_size']}] | {c['batch_size']} [{b['batch_size']}] | "
                       f"{s.get('mean_objective', float('nan')):.1f} ± {s.get('std_objective', float('nan')):.1f} "
                       f"({s.get('candidate', '?')}) |")
    out += ["", "Confirmation stage (mean ± std of the objective over seeds 1, 2, 3):", "",
            "| env | algo | " + " | ".join(["candidate"] * 1) + " | mean ± std |", "|---|---|---|---|"]
    for env in ENV_IDS:
        for algo in ("dqn", "ddqn"):
            s = data.get("source", {}).get(env, {}).get(algo, {})
            for n, v in s.get("all_candidates", {}).items():
                sel = " **selected**" if n == s.get("candidate") else ""
                out.append(f"| {env} | {L[algo]} | {n}{sel} | {v['mean']:.1f} ± {v['std']:.1f} |")
    out.append("")
    return out


def optuna_tables() -> list[str]:
    out = ["## Optuna studies", "", "| env | algo | trials | best objective | median objective | importance (γ / ε-decay / lr / memory / batch) |",
           "|---|---|---|---|---|---|"]
    import pandas as pd

    for env in ENV_IDS:
        for algo in ("dqn", "ddqn"):
            p = RESULTS / "optuna" / env / algo / "trials.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            df = df[df["state"] == "COMPLETE"]
            imp = load_json(RESULTS / "optuna" / env / algo / "summary.json").get("importances", {})
            out.append(f"| {env} | {L[algo]} | {len(df)} | {df['value'].max():.1f} | {df['value'].median():.1f} | "
                       + " / ".join(f"{imp.get(h, 0):.2f}" for h in STUDIED_HPARAMS) + " |")
    out.append("")
    return out


def ofat_tables(ofat) -> list[str]:
    out = ["## One-factor-at-a-time study (objective = validation return over 20 greedy episodes; mean ± std over seeds 0,1,2)", ""]
    for env in ENV_IDS:
        runs = ofat.get(env, [])
        if not runs:
            continue
        grid = ofat_grid(env)
        out += [f"### {env}", "", "| HP | value | DQN objective | DDQN objective | DQN train s | DDQN train s | DQN best-ckpt step | DDQN best-ckpt step |",
                "|---|---|---|---|---|---|---|---|"]
        for hp in STUDIED_HPARAMS:
            base_v = ENV_DEFAULTS[env][hp]
            for v in grid[hp]:
                cells = []
                for key in ("obj", "time", "step"):
                    for algo in ("dqn", "ddqn"):
                        sel = [r for r in runs if r["config"]["algo"] == algo and (
                            (r["ofat"]["hp"] == hp and np.isclose(float(r["ofat"]["value"]), float(v)))
                            or (r["ofat"]["hp"] is None and np.isclose(float(v), float(base_v))))]
                        vals = {"obj": [r["hpo"]["objective"] for r in sel],
                                "time": [r["timing"]["train_time_s"] for r in sel],
                                "step": [r["best_step"] for r in sel]}[key]
                        cells.append(_ms(vals, 1 if key == "obj" else 0))
                tag = " **(base)**" if np.isclose(float(v), float(base_v)) else ""
                out.append(f"| {hp} | {v:g}{tag} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cells[5]} |")
        out.append("")
    # paired comparison
    out += ["### Paired DQN vs DDQN over all OFAT runs (identical config and seed)", "",
            "| env | pairs | mean objective DQN | mean objective DDQN | DDQN better / equal / worse | median DDQN/DQN time ratio | mean |val-return std across checkpoints| DQN / DDQN |",
            "|---|---|---|---|---|---|---|"]
    for env in ENV_IDS:
        by = {}
        for r in ofat.get(env, []):
            by[(r["config"]["algo"], r["ofat"]["label"], r["ofat"]["seed"])] = r
        pairs = [(by[("dqn", l, s)], by[("ddqn", l, s)]) for (a, l, s) in by if a == "dqn" and ("ddqn", l, s) in by]
        if not pairs:
            continue
        od = np.array([p[0]["hpo"]["objective"] for p in pairs])
        oo = np.array([p[1]["hpo"]["objective"] for p in pairs])
        tr = np.array([p[1]["timing"]["train_time_s"] / p[0]["timing"]["train_time_s"] for p in pairs])
        # instability: std of validation return over the second half of training
        def inst(r):
            v = np.asarray(r["evals"]["reward_mean"])
            return float(np.std(v[len(v) // 2:]))
        out.append(f"| {env} | {len(pairs)} | {od.mean():.1f} | {oo.mean():.1f} | {(oo > od + 1e-9).sum()} / {np.isclose(oo, od).sum()} / {(oo < od - 1e-9).sum()} | "
                   f"{np.median(tr):.3f} | {np.mean([inst(p[0]) for p in pairs]):.1f} / {np.mean([inst(p[1]) for p in pairs]):.1f} |")
    out.append("")
    return out


def benchmark_table() -> list[str]:
    p = RESULTS / "benchmark" / "benchmark.md"
    return [p.read_text(encoding="utf-8").replace("# Device", "## Device"), ""] if p.exists() else []


def build() -> str:
    final = load_final()
    summary = load_json(RESULTS / "final" / "summary.json") if (RESULTS / "final" / "summary.json").exists() else {}
    ofat = load_ofat()
    lines = ["# Summary tables (generated by `summarize.py` from results/)", ""]
    lines += benchmark_table() + config_table() + final_tables(final, summary) + optuna_tables() + ofat_tables(ofat)
    return "\n".join(lines) + "\n"
