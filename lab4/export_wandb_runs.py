"""Pack / unpack the offline Weights & Biases runs (wandb/ is ~420 MB, over GitHub's 100 MB file limit).

    uv run python export_wandb_runs.py pack     # wandb/ -> wandb_runs.zip
    uv run python export_wandb_runs.py unpack   # wandb_runs.zip -> wandb/

After unpacking, upload the runs to wandb.ai and open the project charts:

    uv run wandb login
    uv run wandb sync --sync-all
"""
from __future__ import annotations

import sys
import zipfile

from ac_lab.config import ROOT

ZIP = ROOT / "wandb_runs.zip"
WANDB = ROOT / "wandb"


def pack() -> None:
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(WANDB.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(ROOT).as_posix())
    print(f"wrote {ZIP} ({ZIP.stat().st_size / 2**20:.1f} MB)")


def unpack() -> None:
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(ROOT)
    print(f"restored {WANDB}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pack":
        pack()
    elif cmd == "unpack":
        unpack()
    else:
        sys.exit("usage: python export_wandb_runs.py pack|unpack")
