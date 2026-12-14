"""YOLO training via Ultralytics, driven by ``DetectTrainConfig``."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from models.architectures.yolo import YoloModel
from models.training.config import DetectTrainConfig

_RESERVED_YOLO_TRAIN_KEYS = frozenset(
    {
        "data",
        "data_yaml",
        "epochs",
        "imgsz",
        "batch",
        "project",
        "name",
        "exist_ok",
        "seed",
        "device",
        "workers",
        "amp",
    }
)


def _yolo_metrics(results: object) -> dict[str, float]:
    """Extract numeric metrics from an Ultralytics train result."""
    raw = getattr(results, "results_dict", None) or {}
    metrics: dict[str, float] = {}
    if not isinstance(raw, dict):
        return metrics
    for key, value in raw.items():
        try:
            metrics[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return metrics


def reserved_yolo_kwargs(kwargs: dict) -> list[str]:
    """Return reserved Ultralytics keys present in ``yolo_kwargs``."""
    return sorted(key for key in kwargs if key in _RESERVED_YOLO_TRAIN_KEYS)


def resolve_yolo_device(device: str) -> str | int | None:
    """Map config device strings to Ultralytics device args."""
    if device == "auto":
        return 0 if __import__("torch").cuda.is_available() else "cpu"
    if device.startswith("cuda:"):
        return int(device.split(":", 1)[1])
    if device == "cuda":
        return 0
    return device


def train_yolo(config: DetectTrainConfig) -> dict:
    """Train a YOLO model using the catalog-resolved Ultralytics data YAML.

    ``load_train_config`` resolves ``data.dataset_id`` to ``data.yaml`` under
    the registered dataset root. The experiment config still controls epochs,
    image size, seed, and output directory.

    Args:
        config: Parsed detection training config.

    Returns:
        Summary dict with Ultralytics result metadata and artifact paths.
    """
    if not config.data.yolo_data_yaml:
        raise ValueError("YOLO training requires data.yolo_data_yaml")
    blocked = reserved_yolo_kwargs(config.train.yolo_kwargs)
    if blocked:
        raise ValueError(
            "train.yolo_kwargs cannot override catalog/runtime keys: "
            + ", ".join(blocked)
        )

    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "config.yml")
        shutil.copy2(config.data.yolo_data_yaml, output_dir / "data.yaml")

    device = resolve_yolo_device(config.experiment.device)
    model = YoloModel(
        variant=config.model.variant,
        weights_path=config.model.weights_path,
        device=device,
    )

    train_kwargs = {
        "data_yaml": str(Path(config.data.yolo_data_yaml).resolve()),
        "epochs": config.train.epochs,
        "imgsz": config.data.image_size,
        "batch": config.train.batch_size,
        "project": str(output_dir),
        "name": "yolo",
        "exist_ok": True,
        "seed": config.experiment.seed,
        "device": device,
        "workers": config.data.num_workers,
        "amp": config.train.amp,
        **config.train.yolo_kwargs,
    }

    print(f"Starting YOLO training with data={train_kwargs['data_yaml']}")
    results = model.train(**train_kwargs)

    # Ultralytics writes weights under project/name/weights/
    weights_dir = output_dir / "yolo" / "weights"
    summary = {
        "output_dir": str(output_dir),
        "data_yaml": config.data.yolo_data_yaml,
        "train_kwargs": {k: v for k, v in train_kwargs.items() if k != "data_yaml"},
        "best_checkpoint": str(weights_dir / "best.pt"),
        "last_checkpoint": str(weights_dir / "last.pt"),
        "ultralytics_results": str(results),
        "metrics": _yolo_metrics(results),
    }
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
