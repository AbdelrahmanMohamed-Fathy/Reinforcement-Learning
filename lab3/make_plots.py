"""Generate every experiment chart into figures/ and log them to MLflow (experiment "lab3-summary").

    uv run python make_plots.py
    uv run python make_plots.py --no-mlflow
"""
from __future__ import annotations

import argparse

from dqn_lab import tracking
from dqn_lab.plots import make_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    paths = make_all()
    for p in paths:
        print("figure:", p)
    if not args.no_mlflow:
        run_id = tracking.start_run("lab3-summary", "charts", {"stage": "summary"})
        client = tracking.setup_tracking()
        for p in paths:
            client.log_artifact(run_id, str(p), artifact_path="figures")
        tracking.end_run(run_id)
        print("logged", len(paths), "figures to MLflow run", run_id)


if __name__ == "__main__":
    main()
