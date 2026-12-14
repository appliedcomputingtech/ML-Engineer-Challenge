"""Config-driven training entrypoint.

Example:
    uv run python -m models.train --config configs/train/resnet50_cifar100.yml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.db.catalog_models import (
    attach_mlflow_mirror,
    register_trained_model,
    store_train_files,
)
from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.stage_runs import log_and_register_train
from models.training.classifier_trainer import train_classifier
from models.training.config import DetectTrainConfig, TrainConfig, load_train_config
from models.training.tracking import _final_classify_metrics, build_train_run_spec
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


def _register_catalog_model(config: TrainConfig, summary: dict) -> dict:
    """Insert a Postgres model_records row (SoT) when the catalog is enabled."""
    checkpoint = summary.get("best_checkpoint")
    if not checkpoint:
        return summary

    if isinstance(config, DetectTrainConfig):
        model_type = MODEL_TYPE_DETECTION
        dataset_id = config.data.dataset_id or None
        metrics = None
    else:
        model_type = MODEL_TYPE_CLASSIFICATION
        val = config.data.val_dataset
        dataset_id = val.dataset_id if val else None
        # Match MLflow: best.pt epoch, not history[-1] after early stopping.
        metrics = _final_classify_metrics(summary) or None

    row = register_trained_model(
        name=config.experiment.name,
        model_type=model_type,
        artifact_uri=checkpoint,
        architecture=config.model.architecture,
        variant=config.model.variant,
        dataset_id=dataset_id,
        metrics=metrics,
        stage="train",
    )
    store_train_files(
        source_config=getattr(config, "source_path", None),
        output_dir=summary.get("output_dir"),
        checkpoint=checkpoint,
    )
    if row is None:
        return summary
    enriched = {
        **summary,
        "model_id": str(row.id),
        "artifact_uri": row.artifact_uri,
    }
    print(
        "Catalog model_record created: "
        f"model_id={row.id} artifact_uri={row.artifact_uri}"
    )
    return enriched


def _log_train_to_mlflow(config: TrainConfig, summary: dict) -> dict:
    """Register the train run in MLflow and enrich the summary with URIs.

    MLflow is best-effort telemetry relative to the Postgres catalog: failures
    here do not remove an already-created ``model_records`` row.
    """
    tracking = log_and_register_train(build_train_run_spec(config, summary))
    enriched = {
        **summary,
        "mlflow_run_id": tracking.run_id,
        "mlflow_model_uri": tracking.model_uri,
        "mlflow_registered_name": tracking.registered_name,
        "mlflow_model_version": tracking.version,
    }
    model_id = summary.get("model_id")
    if model_id:
        attach_mlflow_mirror(
            model_id,
            mlflow_run_id=tracking.run_id,
            mlflow_model_uri=tracking.model_uri,
            registry_version=tracking.version,
        )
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

    summary = _register_catalog_model(config, summary)
    summary = _log_train_to_mlflow(config, summary)

    print("Training complete.")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    history = summary.get("history")
    if history:
        metrics_path = Path(summary["output_dir"]) / "metrics.json"
        print(f"Wrote metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
