"""Record a trained agent with Gymnasium's ``RecordVideo`` wrapper (assignment step 9)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import torch

from .agents import BaseAgent
from .envs import make_video_env, run_episode


def record_agent(agent: BaseAgent, env_id: str, out_path: Path, seed: int) -> dict:
    """Record one greedy episode to ``out_path`` (mp4). Returns the episode's return/length."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        env = make_video_env(env_id, tmp, name_prefix="clip", episodes=1)
        agent.q.eval()
        with torch.inference_mode():
            ret, length = run_episode(env, agent.greedy_action, seed=seed)
        env.close()  # flushes the video file
        clips = sorted(Path(tmp).glob("*.mp4"))
        if not clips:
            raise RuntimeError("RecordVideo produced no file (is moviepy installed?)")
        shutil.move(str(clips[0]), out_path)
    return {"return": ret, "length": length, "path": str(out_path), "size_kb": out_path.stat().st_size / 1024}
