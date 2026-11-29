"""Saving run results (JSON, without weights) and checkpoints (.pt) to disk."""
from __future__ import annotations

from pathlib import Path

import torch

from .config import load_json, save_json


def _round(x, nd=4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    return x


def result_to_json(result: dict) -> dict:
    return _round({k: v for k, v in result.items() if not k.endswith("_state")})


def save_result(result: dict, path: Path) -> Path:
    save_json(result_to_json(result), path)
    return path


def load_result(path: Path) -> dict:
    return load_json(path)


def save_checkpoint(result: dict, which: str, path: Path, extra: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algo": result["config"]["algo"],
            "obs_dim": result["obs_dim"],
            "n_actions": result["n_actions"],
            "config": result["config"],
            "q_state_dict": result[f"{which}_state"],
            "which": which,
            "best_step": result["best_step"],
            "best_val_reward": result["best_val_reward"],
            **(extra or {}),
        },
        path,
    )
    return path
