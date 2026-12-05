"""Config-driven training entrypoint.

Example:
    uv run python -m models.train --config configs/train/resnet50_cifar100.yml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from models.training.classifier_trainer import train_classifier
from models.training.config import DetectTrainConfig, load_train_config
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

    print("Training complete.")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    history = summary.get("history")
    if history:
        metrics_path = Path(summary["output_dir"]) / "metrics.json"
        print(f"Wrote metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
