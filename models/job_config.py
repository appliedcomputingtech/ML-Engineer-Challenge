"""Shared YAML contract helpers for optimize / validate / A-B / drift / regression."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.data.resolve import materialize_dataset_spec, parse_dataset_mapping
from models.data.specs import DatasetSpec

JOB_DATASET_KEYS = frozenset({"dataset_id", "split"})
_MLFLOW_MODEL_KEYS = frozenset(
    {
        "architecture",
        "variant",
        "num_classes",
        "weights_path",
        "model_id",
        "mlflow_model_uri",
        "mlflow_model_name",
        "mlflow_model_version",
        "mlflow_model_alias",
    }
)
MLFLOW_MODEL_KEYS = _MLFLOW_MODEL_KEYS
AB_SIDE_KEYS = frozenset(
    {
        "model_id",
        "mlflow_model_uri",
        "mlflow_model_name",
        "mlflow_model_version",
        "mlflow_model_alias",
        "weights_path",
    }
)
GATE_KEYS = frozenset(
    {
        "min_top1",
        "min_top5",
        "min_macro_f1",
        "max_log_loss",
        "max_ece",
        "min_min_per_class_recall",
        "max_top1_drop",
        "max_latency_ms_cpu",
        "max_size_mb",
        "min_map50_95",
        "max_map50_95_drop",
    }
)
CLASSIFY_EVAL_KEYS = frozenset(
    {
        "dataset",
        "transforms",
        "image_size",
        "batch_size",
        "num_workers",
        "max_batches",
    }
)
DETECT_EVAL_KEYS = frozenset(
    {"dataset", "image_size", "batch_size", "num_workers", "max_batches"}
)


def reject_unknown_keys(
    raw: dict[str, Any], allowed: frozenset[str], *, path: str
) -> None:
    """Raise when ``raw`` contains keys outside ``allowed``."""
    extra = sorted(set(raw) - allowed)
    if extra:
        allowed_txt = ", ".join(sorted(allowed))
        extra_txt = ", ".join(extra)
        raise ValueError(
            f"Unknown config key(s) under {path}: {extra_txt}. Allowed: {allowed_txt}"
        )


def optional_mapping(
    raw: dict[str, Any], key: str, *, path: str
) -> dict[str, Any] | None:
    """Return a nested mapping, or ``None`` when the key is omitted."""
    if key not in raw or raw[key] in (None, ""):
        return None
    value = raw[key]
    if not isinstance(value, dict):
        raise ValueError(f"{path}.{key} must be a mapping")
    return value


def require_job_dataset(
    raw: Any, *, role: str, default_split: str = "val"
) -> DatasetSpec:
    """Parse a job dataset mapping that must pin catalog ``dataset_id`` only.

    Checks run before catalog lookup when the mapping itself is invalid.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{role} must be a mapping with dataset_id")
    reject_unknown_keys(raw, JOB_DATASET_KEYS, path=role)
    try:
        spec = parse_dataset_mapping(raw, default_split)
    except ValueError as exc:
        raise ValueError(f"{role}: {exc}") from exc
    if not spec.dataset_id:
        raise ValueError(
            f"{role} requires dataset_id. Register the dataset in Postgres "
            "(make dataset-seed or models.dataset_cli register) and pin that UUID."
        )
    return spec


def materialize_job_dataset(
    spec: DatasetSpec, *, require_exists: bool = True
) -> DatasetSpec:
    """Resolve a required catalog dataset spec."""
    return materialize_dataset_spec(spec, require_exists=require_exists)


def resolve_yolo_dataset(
    spec: DatasetSpec, *, role: str, require_exists: bool = True
) -> tuple[DatasetSpec, str]:
    """Resolve a YOLO catalog row to ``(dataset, data.yaml path)``."""
    resolved = materialize_job_dataset(spec, require_exists=require_exists)
    if (resolved.name or "").lower() != "yolo":
        raise ValueError(f"{role} must resolve to format=yolo, got {resolved.name!r}")
    root = Path(resolved.root or "")
    yaml_path = root if root.suffix.lower() in {".yml", ".yaml"} else root / "data.yaml"
    if require_exists and not yaml_path.exists():
        raise FileNotFoundError(
            f"YOLO data YAML not found under catalog root {resolved.root}: {yaml_path}"
        )
    return resolved, str(yaml_path.resolve() if yaml_path.exists() else yaml_path)


def reject_eval_keys(raw: dict[str, Any], *, detection: bool, path: str) -> None:
    """Reject unknown keys on an eval / current.eval mapping."""
    allowed = DETECT_EVAL_KEYS if detection else CLASSIFY_EVAL_KEYS
    reject_unknown_keys(raw, allowed, path=path)
    dataset = raw.get("dataset")
    if isinstance(dataset, dict):
        reject_unknown_keys(dataset, JOB_DATASET_KEYS, path=f"{path}.dataset")
    transforms = raw.get("transforms")
    if transforms is not None and not isinstance(transforms, dict):
        raise ValueError(f"{path}.transforms must be a mapping")
    if isinstance(transforms, dict):
        reject_unknown_keys(
            transforms, frozenset({"name", "version"}), path=f"{path}.transforms"
        )
