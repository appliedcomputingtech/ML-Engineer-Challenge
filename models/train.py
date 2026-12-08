"""Config-driven training entrypoint.

Example:
    uv run python -m models.train --config configs/train/resnet50_cifar100.yml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.mlflow_tracking.stage_runs import log_and_register_train
from models.training.classifier_trainer import train_classifier
from models.training.config import DetectTrainConfig, TrainConfig, load_train_config
from models.training.tracking import build_train_run_spec
from models.training.yolo_trainer import train_yolo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Train a model from a YAML config (classification or YOLO)."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a training config YAML under configs/train/.",
    )
    return parser.parse_args(argv)


def _maybe_log_train_to_mlflow(config: TrainConfig, summary: dict) -> dict:
    """Register the train run in MLflow when enabled; enrich summary with URIs."""
    tracking = log_and_register_train(
        build_train_run_spec(config, summary),
        enabled=config.mlflow.enabled,
    )
    if tracking is None:
        return summary
    enriched = {
        **summary,
        "mlflow_run_id": tracking.run_id,
        "mlflow_model_uri": tracking.model_uri,
        "mlflow_registered_name": tracking.registered_name,
        "mlflow_model_version": tracking.version,
    }
    print(
        "MLflow train run registered: "
        f"run_id={tracking.run_id} model_uri={tracking.model_uri}"
    )
    return enriched


def main(argv: list[str] | None = None) -> int:
    """Load config and dispatch to the classifier or YOLO trainer."""
    args = parse_args(argv)
    config = load_train_config(args.config)

    print(f"Loaded config: {config.source_path}")
    print(f"Experiment: {config.experiment.name}")
    print(f"Architecture: {config.model.architecture} / {config.model.variant}")

    if isinstance(config, DetectTrainConfig):
        summary = train_yolo(config)
    else:
        summary = train_classifier(config)

    summary = _maybe_log_train_to_mlflow(config, summary)

    print("Training complete.")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    history = summary.get("history")
    if history:
        metrics_path = Path(summary["output_dir"]) / "metrics.json"
        print(f"Wrote metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
