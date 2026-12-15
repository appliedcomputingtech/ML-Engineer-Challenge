"""Build MLflow train-run specs from training configs and summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.stage_runs import TrainRunSpec
from models.training.config import (
    ClassifyTrainConfig,
    DetectTrainConfig,
    TrainConfig,
)


def _classify_params(config: ClassifyTrainConfig) -> dict[str, Any]:
    train = config.train
    return {
        "architecture": config.model.architecture,
        "variant": config.model.variant,
        "num_classes": config.model.num_classes,
        "pretrained": config.model.pretrained,
        "epochs": train.epochs,
        "batch_size": train.batch_size,
        "optimizer": train.optimizer.name,
        "lr": train.optimizer.lr,
        "weight_decay": train.optimizer.weight_decay,
        "scheduler": train.scheduler.name,
        "amp": train.mixed_precision.enabled,
        "amp_dtype": train.mixed_precision.dtype,
        "grad_clip": train.grad_clip.enabled,
        "grad_clip_max_norm": train.grad_clip.max_norm,
        "image_size": config.data.image_size,
        "seed": config.experiment.seed,
        "device": config.experiment.device,
        "transforms_recipe": (
            f"{config.data.transforms.name}@{config.data.transforms.version}"
        ),
    }


def _detect_params(config: DetectTrainConfig) -> dict[str, Any]:
    return {
        "architecture": config.model.architecture,
        "variant": config.model.variant,
        "pretrained": config.model.pretrained,
        "epochs": config.train.epochs,
        "batch_size": config.train.batch_size,
        "amp": config.train.amp,
        "image_size": config.data.image_size,
        "seed": config.experiment.seed,
        "device": config.experiment.device,
        "dataset_id": config.data.dataset_id,
        "yolo_data_yaml": config.data.yolo_data_yaml,
    }


def _best_history_row(
    history: list[dict[str, Any]], best_metric: float | int | None
) -> dict[str, Any]:
    """Pick the epoch row that matches the saved ``best.pt`` checkpoint.

    Training registers ``best.pt`` (best monitor value), not ``last.pt``. With
    early stopping the final history row is often worse than the best epoch, so
    catalog metrics must come from the matching best-epoch row.
    """
    if not history:
        return {}
    if best_metric is None:
        return history[-1]

    best_f = float(best_metric)
    # Prefer validation monitors (typical early-stopping targets), then train.
    for key in ("val_accuracy", "val_loss", "train_accuracy", "train_loss"):
        for row in history:
            value = row.get(key)
            if value is not None and float(value) == best_f:
                return row
    return history[-1]


def _final_classify_metrics(summary: dict[str, Any]) -> dict[str, float | int]:
    history = summary.get("history") or []
    best_metric = summary.get("best_metric")
    if not history:
        metrics: dict[str, float | int] = {}
        if best_metric is not None:
            metrics["best_metric"] = float(best_metric)
        return metrics

    row = _best_history_row(history, best_metric)
    metrics = {}
    for key in (
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "lr",
        "epoch",
    ):
        if key in row and row[key] is not None:
            metrics[key] = float(row[key]) if key != "epoch" else int(row[key])
    # Catalog-aligned aliases for later validate/regression jobs.
    if "val_accuracy" in metrics:
        metrics["top1"] = float(metrics["val_accuracy"])
        metrics["accuracy"] = float(metrics["val_accuracy"])
    if best_metric is not None:
        metrics["best_metric"] = float(best_metric)
    return metrics


def _artifact_pairs(output_dir: Path) -> list[tuple[Path, str | None]]:
    pairs: list[tuple[Path, str | None]] = []
    for name, subdir in (
        ("config.yml", "configs"),
        ("submitted_config.yml", "configs"),
        ("resolved_config.yml", "configs"),
        ("transforms_recipe.yml", "configs"),
        ("data.yaml", "configs"),
        ("metrics.json", "metrics"),
    ):
        path = output_dir / name
        if path.is_file():
            pairs.append((path, subdir))
    return pairs


def build_train_run_spec(config: TrainConfig, summary: dict[str, Any]) -> TrainRunSpec:
    """Create a ``TrainRunSpec`` from a finished train config + summary dict."""
    output_dir = Path(summary["output_dir"])
    checkpoint = Path(summary["best_checkpoint"])

    if isinstance(config, DetectTrainConfig):
        return TrainRunSpec(
            experiment_name=config.experiment.name,
            model_type=MODEL_TYPE_DETECTION,
            architecture=config.model.architecture,
            variant=config.model.variant,
            checkpoint_path=checkpoint,
            params=_detect_params(config),
            metrics={},
            dataset_name="yolo",
            dataset_root=config.data.dataset_root or config.data.yolo_data_yaml,
            dataset_split="ultralytics",
            dataset_id=config.data.dataset_id or None,
            config_path=config.source_path,
            artifacts=_artifact_pairs(output_dir),
        )

    assert isinstance(config, ClassifyTrainConfig)
    val = config.data.val_dataset
    return TrainRunSpec(
        experiment_name=config.experiment.name,
        model_type=MODEL_TYPE_CLASSIFICATION,
        architecture=config.model.architecture,
        variant=config.model.variant,
        checkpoint_path=checkpoint,
        params=_classify_params(config),
        metrics=_final_classify_metrics(summary),
        dataset_name=val.name if val else None,
        dataset_root=val.root if val else None,
        dataset_split=val.split if val else None,
        dataset_id=val.dataset_id if val else None,
        config_path=config.source_path,
        artifacts=_artifact_pairs(output_dir),
    )
