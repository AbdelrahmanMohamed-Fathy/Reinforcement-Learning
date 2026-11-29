"""Pack / unpack the MLflow tracking store for GitHub (mlflow.db alone is >100 MB, GitHub's file limit).

    uv run python export_mlflow_store.py pack     # mlflow.db + mlartifacts/ -> mlflow_store.zip (~35 MB)
    uv run python export_mlflow_store.py unpack   # mlflow_store.zip -> mlflow.db + mlartifacts/

Note: MLflow stores absolute artifact paths. After unpacking on another machine or folder, metrics, params,
tags and the UI charts work everywhere; artifact links resolve only at the original location
(all artifacts are also in the repo as plain files: results/, figures/, checkpoints/, videos/).
"""
from __future__ import annotations

import sqlite3
import sys
import zipfile

from dqn_lab.config import PROJECT_ROOT

ZIP = PROJECT_ROOT / "mlflow_store.zip"
DB = PROJECT_ROOT / "mlflow.db"
ART = PROJECT_ROOT / "mlartifacts"


def pack() -> None:
    con = sqlite3.connect(DB)
    con.execute("VACUUM")
    con.close()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(DB, DB.name)
        for p in sorted(ART.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(PROJECT_ROOT).as_posix())
    print(f"wrote {ZIP} ({ZIP.stat().st_size / 2**20:.1f} MB)")


def unpack() -> None:
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(PROJECT_ROOT)
    print(f"restored {DB} and {ART}")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1] if len(sys.argv) > 1 else "pack"]()
