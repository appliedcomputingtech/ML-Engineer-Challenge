"""Load A/B test YAML configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.architectures.yolo import _YOLO_VARIANTS
from models.data.transforms import resolve_config_recipe_pin
from models.job_config import (
    AB_SIDE_KEYS,
    GATE_KEYS,
    materialize_job_dataset,
    optional_mapping,
    reject_eval_keys,
    reject_unknown_keys,
    require_job_dataset,
    resolve_yolo_dataset,
)
from models.training.config import _reject_disabled_mlflow
from models.validation.config import (
    ValidateEvalConfig,
    _parse_dataset_spec,
    _parse_gates,
)
from models.validation.gates import GateThresholds

_CLASSIFY = frozenset({"resnet", "efficientnet"})
_DETECT = frozenset({"yolo"})
_TOP_LEVEL_KEYS = frozenset(
    {
        "experiment",
        "model",
        "baseline",
        "candidate",
        "eval",
        "gates",
        "alpha",
        "bootstrap_resamples",
        "promote",
        "mlflow",
    }
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir", "device"})
_MODEL_KEYS = frozenset({"architecture", "variant", "num_classes", "mlflow_model_name"})
_MLFLOW_KEYS = frozenset({"enabled"})


def _reject_ab_keys(raw: dict[str, Any], *, detection: bool) -> None:
    """Reject unknown A/B YAML keys before catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    model = optional_mapping(raw, "model", path="config") or {}
    reject_unknown_keys(model, _MODEL_KEYS, path="model")
    for side in ("baseline", "candidate"):
        mapping = optional_mapping(raw, side, path="config") or {}
        reject_unknown_keys(mapping, AB_SIDE_KEYS, path=side)
    eval_raw = optional_mapping(raw, "eval", path="config")
    if eval_raw is not None:
        reject_eval_keys(eval_raw, detection=detection, path="eval")
    gates = optional_mapping(raw, "gates", path="config")
    if gates is not None:
        reject_unknown_keys(gates, GATE_KEYS, path="gates")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


@dataclass
class ABExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str
    device: str = "auto"


@dataclass
class ABModelSide:
    """One side of the A/B comparison (baseline or candidate)."""

    model_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
    mlflow_model_alias: str | None = None
    weights_path: str | None = None


@dataclass
class ABTestConfig:
    """Parsed A/B test configuration."""

    experiment: ABExperimentConfig
    architecture: str
    variant: str
    num_classes: int | None
    baseline: ABModelSide
    candidate: ABModelSide
    eval: ValidateEvalConfig
    gates: GateThresholds = field(default_factory=GateThresholds)
    alpha: float = 0.05
    bootstrap_resamples: int = 1000
    promote: bool = False
    source_path: Path | None = None

    @property
    def is_detection(self) -> bool:
        """True when architecture is YOLO / detection."""
        return self.architecture in _DETECT


def _require_mapping(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return raw


def _int_with_default(raw: Any, default: int) -> int:
    """Parse an int, preserving ``0`` (unlike ``raw or default``)."""
    if raw is None:
        return default
    return int(raw)


def _side_with_shared_name(
    side_raw: dict[str, Any],
    *,
    shared_name: str,
    default_alias: str,
) -> dict[str, Any]:
    """Fill ``mlflow_model_name``; default alias only when version/URI absent."""
    uri = side_raw.get("mlflow_model_uri")
    version = side_raw.get("mlflow_model_version")
    explicit_alias = side_raw.get("mlflow_model_alias")
    # Default alias only for the bare shared-name case. Version or URI alone
    # must not also get an alias (resolve rejects version+alias together).
    if explicit_alias:
        alias: str | None = str(explicit_alias)
    elif uri or version is not None:
        alias = None
    else:
        alias = default_alias
    return {
        "model_id": side_raw.get("model_id"),
        "mlflow_model_name": shared_name,
        "mlflow_model_alias": alias,
        "mlflow_model_uri": uri,
        "mlflow_model_version": version,
        "weights_path": side_raw.get("weights_path"),
    }


def _parse_side(raw: Any, label: str) -> ABModelSide:
    data = _require_mapping(raw, label)
    model_id = data.get("model_id")
    uri = data.get("mlflow_model_uri")
    name = data.get("mlflow_model_name")
    if not uri and not name and not model_id:
        raise ValueError(
            f"{label} requires model_id, mlflow_model_uri, or mlflow_model_name "
            f"(e.g. catalog alias production_ready / challenger)"
        )
    version = data.get("mlflow_model_version")
    alias = data.get("mlflow_model_alias")
    weights = data.get("weights_path")
    return ABModelSide(
        model_id=str(model_id) if model_id else None,
        mlflow_model_uri=str(uri) if uri else None,
        mlflow_model_name=str(name) if name else None,
        mlflow_model_version=str(version) if version is not None else None,
        mlflow_model_alias=str(alias) if alias else None,
        weights_path=str(weights) if weights else None,
    )


def _parse_eval(raw: Any, *, detection: bool) -> ValidateEvalConfig:
    data = _require_mapping(raw, "eval")
    max_batches = data.get("max_batches")
    if detection:
        spec = require_job_dataset(data.get("dataset"), role="eval.dataset")
        dataset, yolo_yaml = resolve_yolo_dataset(spec, role="eval.dataset")
        return ValidateEvalConfig(
            dataset=dataset,
            image_size=int(data.get("image_size") or 640),
            batch_size=int(data.get("batch_size") or 16),
            num_workers=_int_with_default(data.get("num_workers"), 4),
            max_batches=int(max_batches) if max_batches is not None else None,
            yolo_data_yaml=yolo_yaml,
        )

    dataset = materialize_job_dataset(_parse_dataset_spec(data.get("dataset"), "eval"))
    name, version, recipe_path = resolve_config_recipe_pin(data, field="eval")
    return ValidateEvalConfig(
        dataset=dataset,
        transforms_recipe=recipe_path,
        transforms_name=name,
        transforms_version=version,
        image_size=int(data.get("image_size") or 224),
        batch_size=int(data.get("batch_size") or 64),
        num_workers=_int_with_default(data.get("num_workers"), 4),
        max_batches=int(max_batches) if max_batches is not None else None,
        yolo_data_yaml=None,
    )


def load_ab_test_config(path: str | Path) -> ABTestConfig:
    """Load an A/B test YAML."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    data = _require_mapping(raw, "ab_test config")
    _reject_disabled_mlflow(data)

    exp_raw = _require_mapping(data.get("experiment"), "experiment")
    experiment = ABExperimentConfig(
        name=str(exp_raw.get("name") or path.stem),
        output_dir=str(exp_raw.get("output_dir") or f"models/artifacts/{path.stem}"),
        device=str(exp_raw.get("device") or "auto"),
    )

    model_raw = _require_mapping(data.get("model"), "model")
    architecture = str(model_raw.get("architecture") or "").strip().lower()
    _reject_ab_keys(data, detection=architecture in _DETECT)
    variant = str(model_raw.get("variant") or "").strip()
    if architecture in _CLASSIFY:
        if architecture == "resnet" and variant not in _RESNET_BUILDERS:
            raise ValueError(f"Unsupported resnet variant {variant!r}")
        if architecture == "efficientnet" and variant not in _EFFICIENTNET_BUILDERS:
            raise ValueError(f"Unsupported efficientnet variant {variant!r}")
    elif architecture in _DETECT:
        if variant not in _YOLO_VARIANTS:
            raise ValueError(f"Unsupported yolo variant {variant!r}")
    else:
        raise ValueError(f"Unsupported model.architecture {architecture!r}")

    num_classes = model_raw.get("num_classes")
    if architecture in _CLASSIFY and num_classes is None:
        raise ValueError("Classification A/B configs require model.num_classes")

    # Convenience: model.mlflow_model_name + baseline/candidate aliases
    shared_name = model_raw.get("mlflow_model_name")
    baseline_raw = data.get("baseline") or {}
    candidate_raw = data.get("candidate") or {}
    if not isinstance(baseline_raw, dict):
        raise ValueError("baseline must be a mapping")
    if not isinstance(candidate_raw, dict):
        raise ValueError("candidate must be a mapping")

    if shared_name:
        baseline_raw = _side_with_shared_name(
            baseline_raw,
            shared_name=str(shared_name),
            default_alias="production_ready",
        )
        candidate_raw = _side_with_shared_name(
            candidate_raw,
            shared_name=str(shared_name),
            default_alias="challenger",
        )

    baseline = _parse_side(baseline_raw, "baseline")
    candidate = _parse_side(candidate_raw, "candidate")
    detection = architecture in _DETECT
    eval_cfg = _parse_eval(data.get("eval"), detection=detection)
    gates = _parse_gates(data.get("gates"))
    alpha = float(data.get("alpha", 0.05))
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    n_boot = int(data.get("bootstrap_resamples", 1000))
    promote = bool(data.get("promote", False))

    return ABTestConfig(
        experiment=experiment,
        architecture=architecture,
        variant=variant,
        num_classes=int(num_classes) if num_classes is not None else None,
        baseline=baseline,
        candidate=candidate,
        eval=eval_cfg,
        gates=gates,
        alpha=alpha,
        bootstrap_resamples=n_boot,
        promote=promote,
        source_path=path,
    )
