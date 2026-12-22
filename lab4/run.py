"""Gymnasium run script for Assignment 4 (A2C / PPO / SAC on CartPole, Acrobot, MountainCar).

    uv run python run.py train --env CartPole-v1 --algo ppo --gamma 0.99 --lr 1e-3   # one run
    uv run python run.py tune                 # grid search gamma x lr, all envs x algos, seeds 0 1
    uv run python run.py final                # top-2 configs x seeds 100-102, 100 test episodes, videos
    uv run python run.py plain                # MountainCar WITHOUT reward shaping (shows the trap)
    uv run python run.py test --checkpoint checkpoints/CartPole-v1/ppo.pt --episodes 100 [--video]

Every run is logged to Weights & Biases (offline by default; see README) and to results/*.json.
"""
from __future__ import annotations

import argparse
import itertools
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import numpy as np
import torch

from ac_lab import a2c, ppo, sac
from ac_lab.common import Actor, Logger, evaluate
from ac_lab.config import (ALGOS, ENVS, GAMMAS, LRS, ROOT, TEST_EPISODES, TEST_SEED, load_json,
                           make_config, save_json)

TRAIN = {"a2c": a2c.train, "ppo": ppo.train, "sac": sac.train}
RESULTS, CKPT, VIDEOS = ROOT / "results", ROOT / "checkpoints", ROOT / "videos"


def run_one(cfg: dict, group: str, name: str, out_json: str, ckpt: str | None = None,
            test: bool = False, use_wandb: bool = True) -> dict:
    """Train one agent; optionally save its best-validation actor and run the 100-episode test."""
    torch.set_num_threads(1)
    logger = Logger(cfg, name, group, use_wandb)
    trainer = TRAIN[cfg["algo"]](cfg, logger)
    res = dict(config=cfg, group=group, name=name, **trainer.result())
    res["train_series"] = {k: v for k, v in logger.series.items()}
    actor = trainer.actor
    actor.load_state_dict(trainer.best[1])                 # best-validation weights
    if ckpt:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(dict(config=cfg, actor=actor.state_dict(), obs_dim=actor.net[0].in_features,
                        n_actions=actor.net[-1].out_features), ckpt)
        res["checkpoint"] = os.path.relpath(ckpt, ROOT)
    if test:
        t = evaluate(actor, cfg, TEST_EPISODES, TEST_SEED)
        res["test"] = t
        logger.log_test(t)
        res.update(test_mean=t["mean"], test_std=t["std"], test_len_mean=float(np.mean(t["lengths"])))
    logger.finish({k: v for k, v in res.items() if k in
                   ("objective", "auc", "best_val", "best_step", "train_seconds", "test_mean", "test_std")})
    save_json(res, out_json)
    return {k: res.get(k) for k in ("name", "objective", "train_seconds", "test_mean")}


def run_many(jobs: list[dict], workers: int) -> None:
    jobs = [j for j in jobs if not os.path.exists(j["out_json"])]   # resumable
    print(f"{len(jobs)} runs to do with {workers} workers")
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        futs = [pool.submit(run_one, **j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            print(f"[{i}/{len(jobs)} {time.time() - t0:6.0f}s] {r['name']}: objective "
                  f"{r['objective']:.1f} ({r['train_seconds']:.0f}s)"
                  + (f" test {r['test_mean']:.1f}" if r.get("test_mean") is not None else ""), flush=True)


def cmd_tune(a) -> None:
    jobs = []
    for env, algo, g, lr, seed in itertools.product(a.envs, a.algos, GAMMAS, LRS, a.seeds):
        cfg = make_config(env, algo, seed, gamma=g, lr=lr, total_steps=a.steps)
        name = f"{env}_{algo}_g{g}_lr{lr:g}_s{seed}"
        jobs.append(dict(cfg=cfg, group="tune", name=name, out_json=str(RESULTS / "tune" / f"{name}.json")))
    run_many(jobs, a.workers)
    select_best()


def select_best(top: int = 2) -> dict:
    """Rank the (gamma, lr) pairs per env x algo: highest mean objective over seeds, ties broken by
    the mean validation return over the whole run (= learned faster). Keeps the `top` best."""
    runs = [load_json(p) for p in (RESULTS / "tune").glob("*.json")]
    table: dict = {}
    for r in runs:
        c = r["config"]
        table.setdefault((c["env"], c["algo"], c["gamma"], c["lr"]), []).append((r["objective"], r["auc"]))
    ranked: dict = {}
    for (env, algo, g, lr), vals in table.items():
        ranked.setdefault(env, {}).setdefault(algo, []).append(dict(
            gamma=g, lr=lr, objective=round(float(np.mean([v[0] for v in vals])), 1),
            auc=float(np.mean([v[1] for v in vals])), seeds=len(vals)))
    best = {env: {algo: dict(sorted(c, key=lambda d: (d["objective"], d["auc"]), reverse=True)[0],
                             top=sorted(c, key=lambda d: (d["objective"], d["auc"]), reverse=True)[:top])
                  for algo, c in algos.items()} for env, algos in ranked.items()}
    save_json(best, RESULTS / "best_configs.json")
    for env in best:
        for algo, b in best[env].items():
            print(f"{env:15s} {algo}: " + " | ".join(f"gamma={c['gamma']} lr={c['lr']:g} objective={c['objective']}"
                                                   for c in b["top"]))
    return best


def final_name(env: str, algo: str, rank: int, seed: int) -> str:
    return f"{env}_{algo}_final{'' if rank == 0 else f'_c{rank + 1}'}_s{seed}"


def cmd_final(a) -> None:
    """Confirmation + final stage: each of the top-k grid configs is retrained on the final seeds and
    tested on 100 episodes. The final agent of an env x algo is the candidate with the best mean
    VALIDATION objective (the test episodes never take part in any choice)."""
    best = load_json(RESULTS / "best_configs.json")
    jobs = []
    for env, algo, seed in itertools.product(a.envs, a.algos, a.seeds):
        for rank, c in enumerate(best[env][algo]["top"][:a.top]):
            cfg = make_config(env, algo, seed, gamma=c["gamma"], lr=c["lr"], total_steps=a.steps)
            name = final_name(env, algo, rank, seed)
            jobs.append(dict(cfg=cfg, group="final", name=name, test=True,
                             out_json=str(RESULTS / "final" / f"{name}.json"),
                             ckpt=str(CKPT / env / f"{name.split('_', 1)[1]}.pt")))
    run_many(jobs, a.workers)
    chosen = load_json(RESULTS / "final_selected.json") if (RESULTS / "final_selected.json").exists() else {}
    for env, algo in itertools.product(a.envs, a.algos):
        cands = []
        for rank, c in enumerate(best[env][algo]["top"][:a.top]):
            rs = [load_json(RESULTS / "final" / f"{final_name(env, algo, rank, s)}.json") for s in a.seeds]
            cands.append(dict(rank=rank + 1, gamma=c["gamma"], lr=c["lr"],
                              objective=float(np.mean([r["objective"] for r in rs])),
                              names=[r["name"] for r in rs], runs=rs))
        win = max(cands, key=lambda d: (d["objective"], -d["rank"]))
        # agent shown in the video / checkpoints/<env>/<algo>.pt = the winner's seed with the best validation
        sel = max(win["runs"], key=lambda r: (r["objective"], r["best_val"], -r["config"]["seed"]))
        shutil.copy(ROOT / sel["checkpoint"], CKPT / env / f"{algo}.pt")
        chosen.setdefault(env, {})[algo] = dict(
            rank=win["rank"], gamma=win["gamma"], lr=win["lr"], runs=win["names"], selected_run=sel["name"],
            candidates=[{k: v for k, v in d.items() if k != "runs"} for d in cands])
        save_json(chosen, RESULTS / "final_selected.json")
        record_video(CKPT / env / f"{algo}.pt")


def cmd_plain(a) -> None:
    """MountainCar with the ORIGINAL reward only (no shaping): demonstrates why shaping is needed."""
    best = load_json(RESULTS / "final_selected.json")      # same gamma / lr as the final agents
    jobs = []
    for algo, seed in itertools.product(a.algos, a.seeds):
        b = best["MountainCar-v0"][algo]
        cfg = make_config("MountainCar-v0", algo, seed, gamma=b["gamma"], lr=b["lr"], shaping=False,
                          total_steps=a.steps)
        name = f"MountainCar-v0_{algo}_plain_s{seed}"
        jobs.append(dict(cfg=cfg, group="plain", name=name, test=True,
                         out_json=str(RESULTS / "plain" / f"{name}.json")))
    run_many(jobs, a.workers)


def load_actor(path) -> tuple[Actor, dict]:
    ck = torch.load(path, weights_only=False)
    actor = Actor(ck["obs_dim"], ck["n_actions"], ck["config"]["hidden"])
    actor.load_state_dict(ck["actor"])
    return actor, ck["config"]


def record_video(path) -> None:
    """RecordVideo of the first test episode (test seed 1,000,000) of a saved agent."""
    actor, cfg = load_actor(path)
    prefix = f"{cfg['env']}_{cfg['algo']}"
    res = evaluate(actor, cfg, 1, TEST_SEED, video_folder=str(VIDEOS), video_prefix=prefix)
    print(f"video {prefix}: return {res['mean']:.0f}, {res['lengths'][0]} steps")


def cmd_test(a) -> None:
    actor, cfg = load_actor(a.checkpoint)
    res = evaluate(actor, cfg, a.episodes, TEST_SEED)
    print(f"{cfg['env']} {cfg['algo']}: return {res['mean']:.1f} +- {res['std']:.1f}, "
          f"duration {np.mean(res['lengths']):.1f} +- {np.std(res['lengths']):.1f} steps")
    if a.video:
        record_video(a.checkpoint)


def parse_set(pairs: list[str]) -> dict:
    """--set key=value overrides of any config entry (values parsed as Python literals)."""
    import ast
    out = {}
    for kv in pairs:
        k, v = kv.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def cmd_train(a) -> None:
    extra = parse_set(a.set)
    cfg = make_config(a.env, a.algo, a.seed, gamma=a.gamma, lr=a.lr, total_steps=a.steps,
                      shaping=False if a.no_shaping else None, **extra)
    name = (f"{a.env}_{a.algo}_g{cfg['gamma']}_lr{cfg['lr']:g}_s{a.seed}"
            + ("_plain" if a.env == "MountainCar-v0" and not cfg["shaping"] else "")
            + "".join(f"_{k}{v}" for k, v in extra.items()))
    r = run_one(cfg, "single", name, str(RESULTS / "single" / f"{name}.json"),
                ckpt=str(CKPT / "single" / f"{name}.pt"), test=True, use_wandb=not a.no_wandb)
    print(r)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    workers = max(1, (os.cpu_count() or 4) - 4)

    t = sub.add_parser("train")
    t.add_argument("--env", default="CartPole-v1", choices=ENVS)
    t.add_argument("--algo", default="ppo", choices=ALGOS)
    t.add_argument("--gamma", type=float)
    t.add_argument("--lr", type=float)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, help="total env steps (default: per-algo default)")
    t.add_argument("--no-shaping", action="store_true")
    t.add_argument("--no-wandb", action="store_true")
    t.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override any config entry")

    for name, seeds in (("tune", [0, 1]), ("final", [100, 101, 102]), ("plain", [100, 101, 102])):
        s = sub.add_parser(name)
        s.add_argument("--envs", nargs="+", default=ENVS, choices=ENVS)
        s.add_argument("--algos", nargs="+", default=ALGOS, choices=ALGOS)
        s.add_argument("--seeds", nargs="+", type=int, default=seeds)
        s.add_argument("--steps", type=int, help="total env steps (default: per-algo default)")
        s.add_argument("--workers", type=int, default=workers)
        if name == "final":
            s.add_argument("--top", type=int, default=2, help="grid candidates confirmed per env x algo")

    e = sub.add_parser("test")
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--episodes", type=int, default=TEST_EPISODES)
    e.add_argument("--video", action="store_true")
    sub.add_parser("select")

    a = p.parse_args()
    {"train": cmd_train, "tune": cmd_tune, "final": cmd_final, "plain": cmd_plain,
     "test": cmd_test, "select": lambda _: select_best()}[a.cmd](a)


if __name__ == "__main__":
    main()
