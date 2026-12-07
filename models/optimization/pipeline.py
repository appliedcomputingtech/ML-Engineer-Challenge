"""Orchestrate model optimization / export runs."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from models.optimization.classify_export import export_classifier
from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    OptimizeConfig,
    load_optimize_config,
)
from models.optimization.formats import ExportResult, write_json
from models.optimization.yolo_export import export_yolo


def _calibration_manifest(config: OptimizeConfig) -> dict[str, Any]:
    if isinstance(config, ClassifyOptimizeConfig):
        dataset = config.calibration.dataset
        return {
            "dataset": (
                {
                    "name": dataset.name,
                    "root": dataset.root,
                    "split": dataset.split,
                }
                if dataset is not None
                else None
            ),
            "transforms_recipe": config.calibration.transforms_recipe,
            "max_batches": config.calibration.max_batches,
            "batch_size": config.export.batch_size,
        }
    return {
        "yolo_data_yaml": config.calibration.yolo_data_yaml,
        "max_batches": config.calibration.max_batches,
    }


def _write_manifest(
    export_dir: Path, config: OptimizeConfig, result: ExportResult
) -> Path:
    """Write ``manifest.json`` describing produced / skipped artifacts."""
    manifest = {
        "experiment": config.experiment.name,
        "source_checkpoint": result.source_checkpoint,
        "source_config": str(config.source_path) if config.source_path else None,
        "model_type": result.model_type,
        "variant": config.model.variant,
        "image_size": result.image_size,
        "batch_size": result.batch_size,
        "requested_formats": list(config.export.formats),
        "artifacts": result.to_manifest_artifacts(),
        "skipped": result.skipped,
        "tensorrt": result.tensorrt,
        "calibration": _calibration_manifest(config),
    }
    path = export_dir / "manifest.json"
    write_json(path, manifest)
    return path


def run_optimize(config: OptimizeConfig) -> dict[str, Any]:
    """Execute an optimize config and write export artifacts.

    Args:
        config: Validated classify or detect optimize configuration.

    Returns:
        Summary dict including artifact paths and skipped formats.
    """
    output_dir = Path(config.experiment.output_dir)
    export_dir = output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    if config.source_path is not None and config.source_path.exists():
        shutil.copy2(config.source_path, export_dir / "optimize_config.yml")

    if isinstance(config, DetectOptimizeConfig):
        result = export_yolo(config)
    else:
        result = export_classifier(config)

    manifest_path = _write_manifest(export_dir, config, result)
    metrics_path = export_dir / "export_metrics.json"
    write_json(metrics_path, result.metrics)

    return {
        "output_dir": str(output_dir),
        "export_dir": str(export_dir),
        "manifest": str(manifest_path),
        "export_metrics": str(metrics_path),
        "metrics": result.metrics,
        "artifacts": result.artifacts,
        "skipped": result.skipped,
    }


def optimize_from_path(config_path: str | Path) -> dict[str, Any]:
    """Load ``config_path`` and run optimization."""
    config = load_optimize_config(config_path)
    return run_optimize(config)
