"""Serialize a loaded train config into a fully resolved mapping."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from models.data.transforms import resolve_recipe_version
from models.training.config import ClassifyTrainConfig, DetectTrainConfig, TrainConfig


def _jsonable(value: Any) -> Any:
    """Convert paths and nested dataclasses into YAML/JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def dump_resolved_train_config(config: TrainConfig) -> dict[str, Any]:
    """Return the fully resolved train config, including dataset roots.

    Args:
        config: Loaded classification or YOLO config.

    Returns:
        Mapping suitable for ``resolved_config.yml`` and the training-run row.
    """
    payload = _jsonable(config)
    payload.pop("source_path", None)
    if isinstance(config, ClassifyTrainConfig):
        try:
            recipe_path = str(
                resolve_recipe_version(
                    config.data.transforms.name,
                    config.data.transforms.version,
                )
            )
        except (FileNotFoundError, ValueError):
            recipe_path = config.data.transforms.recipe
        payload.setdefault("data", {})
        if isinstance(payload["data"], dict):
            payload["data"]["transforms"] = {
                "name": config.data.transforms.name,
                "version": config.data.transforms.version,
                "recipe_path": recipe_path,
            }
    elif isinstance(config, DetectTrainConfig):
        payload.setdefault("data", {})
        if isinstance(payload["data"], dict):
            payload["data"]["dataset_id"] = config.data.dataset_id
            payload["data"]["dataset_root"] = config.data.dataset_root
            payload["data"]["yolo_data_yaml"] = config.data.yolo_data_yaml
    return payload
