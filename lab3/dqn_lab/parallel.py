"""Process-level parallelism: many independent training runs at once, one torch thread each.

These networks are tiny, so a single run cannot use a big CPU; running independent runs
(seeds / configs / trials) in separate processes scales almost linearly with cores. Workers
only compute and return results; the parent does all MLflow logging.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from typing import Any


def _init_worker(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    import torch

    torch.set_num_threads(threads)


def train_job(cfg_dict: dict, track_gpu: bool | None = None, post: Callable[[dict], dict] | None = None) -> dict:
    """Worker entry point: train from a config dict; optionally post-process (e.g. evaluate)."""
    from .config import TrainConfig
    from .trainer import train

    result = train(TrainConfig.from_dict(cfg_dict), track_gpu=track_gpu)
    if post is not None:
        result.update(post(result))
    return result


def make_pool(workers: int, threads: int = 1) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn"), initializer=_init_worker, initargs=(threads,)
    )


def run_all(
    jobs: Iterable[tuple[Any, Callable, tuple]],
    workers: int,
    on_done: Callable[[Any, Any], None],
    threads: int = 1,
) -> None:
    """Run ``(key, fn, args)`` jobs on a process pool, calling ``on_done(key, result)`` in the parent
    as each finishes (so results are logged/saved incrementally)."""
    jobs = list(jobs)
    with make_pool(workers, threads) as pool:
        futs: dict[Future, Any] = {pool.submit(fn, *args): key for key, fn, args in jobs}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                on_done(futs[f], f.result())


def default_workers() -> int:
    # leave a few logical cores for the parent process / OS
    return max(1, (os.cpu_count() or 2) - 4)
