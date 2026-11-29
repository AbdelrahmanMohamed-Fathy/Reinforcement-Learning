"""MLflow equivalent of the WandB "Quickstart" demo (assignment step 3).

The WandB quickstart initialises a run with a config, logs a simulated accuracy/loss curve
and finishes. Here we do the same against the local MLflow store, add an artifact, and then
read everything back to prove the tracking store works.

    uv run python smoke_test_mlflow.py
"""
from __future__ import annotations

import random
import tempfile
from pathlib import Path

import mlflow

from dqn_lab import tracking


def main() -> None:
    tracking.setup_tracking()
    exp_id = tracking.get_experiment_id("lab3-smoke-test")
    config = {"learning_rate": 0.02, "architecture": "CNN", "dataset": "CIFAR-100", "epochs": 10}
    with mlflow.start_run(experiment_id=exp_id, run_name="quickstart") as run:
        mlflow.log_params(config)  # == wandb.init(config=...)
        mlflow.set_tags({"purpose": "smoke-test", "replaces": "wandb-quickstart"})
        offset = random.random() / 5
        for epoch in range(2, config["epochs"]):  # == wandb.log({"acc":..., "loss":...})
            acc = 1 - 2**-epoch - random.random() / epoch - offset
            loss = 2**-epoch + random.random() / epoch + offset
            mlflow.log_metrics({"acc": acc, "loss": loss}, step=epoch)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "hello.txt"
            p.write_text("MLflow artifact store works.\n", encoding="utf-8")
            mlflow.log_artifact(str(p))
        run_id = run.info.run_id

    client = tracking.setup_tracking()
    r = client.get_run(run_id)
    hist = client.get_metric_history(run_id, "acc")
    arts = [a.path for a in client.list_artifacts(run_id)]
    assert r.data.params["learning_rate"] == "0.02"
    assert len(hist) == config["epochs"] - 2
    assert "hello.txt" in arts
    print(f"OK  run={run_id}  params={len(r.data.params)}  acc points={len(hist)}  artifacts={arts}")
    print(f"tracking URI: {tracking.TRACKING_URI}")


if __name__ == "__main__":
    main()
