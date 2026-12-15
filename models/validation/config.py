"""Load and validate YAML release-gate (validate) configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.architectures.yolo import _YOLO_VARIANTS
from models.data.specs import DatasetSpec
from models.data.transforms import resolve_config_recipe_pin
from models.job_config import (
    GATE_KEYS,
    MLFLOW_MODEL_KEYS,
    materialize_job_dataset,
    optional_mapping,
    reject_eval_keys,
    reject_unknown_keys,
    require_job_dataset,
    resolve_yolo_dataset,
)
from models.training.config import _reject_disabled_mlflow
from models.validation.gates import GateThresholds

_CLASSIFY_ARCHITECTURES = frozenset({"resnet", "efficientnet"})
_DETECT_ARCHITECTURES = frozenset({"yolo"})
_SUPPORTED_ARCHITECTURES = _CLASSIFY_ARCHITECTURES | _DETECT_ARCHITECTURES
_SUPPORTED_DATASET_NAMES = frozenset({"cifar100", "tiny_imagenet", "image_folder"})
_SUPPORTED_ARTIFACTS = frozenset({"pytorch", "onnx", "onnx_int8"})
_TOP_LEVEL_KEYS = frozenset(
    {
        "experiment",
        "model",
        "artifacts",
        "eval",
        "gates",
        "embedding_reference",
        "promote_production_ready",
        "mlflow",
    }
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir", "device"})
_EMBEDDING_KEYS = frozenset(
    {
        "enabled",
        "n_components",
        "max_ref_embeddings",
        "n_bins",
        "n_clusters",
        "random_state",
    }
)
_MLFLOW_KEYS = frozenset({"enabled"})

_ARTIFACT_TO_EXPORT_FILE = {
    "onnx": "model.onnx",
    "onnx_int8": "model_int8.onnx",
}


@dataclass
class ValidateExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str
    device: str = "auto"


@dataclass
class ValidateModelConfig:
    """Checkpoint identity to validate."""

    architecture: str
    variant: str
    num_classes: int | None = None
    weights_path: str | None = None
    model_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
    mlflow_model_alias: str | None = None


@dataclass
class ValidateEvalConfig:
    """Locked eval dataset + loader knobs."""

    dataset: DatasetSpec
    transforms_recipe: str = ""
    transforms_name: str = ""
    transforms_version: str = ""
    image_size: int = 224
    batch_size: int = 64
    num_workers: int = 4
    max_batches: int | None = None
    yolo_data_yaml: str | None = None


@dataclass
class EmbeddingReferenceConfig:
    """Lock penultimate embeddings + PCA on the validate eval split."""

    enabled: bool = True
    n_components: int = 32
    max_ref_embeddings: int = 5000
    n_bins: int = 10
    n_clusters: int = 8
    random_state: int = 0


@dataclass
class ClassifyValidateConfig:
    """Validate config for ResNet / EfficientNet."""

    experiment: ValidateExperimentConfig
    model: ValidateModelConfig
    eval: ValidateEvalConfig
    artifacts: list[str] = field(default_factory=lambda: ["pytorch"])
    gates: GateThresholds = field(default_factory=GateThresholds)
    promote_production_ready: bool = True
    embedding_reference: EmbeddingReferenceConfig = field(
        default_factory=EmbeddingReferenceConfig
    )
    source_path: Path | None = None


@dataclass
class DetectValidateConfig:
    """Validate config for YOLO."""

    experiment: ValidateExperimentConfig
    model: ValidateModelConfig
    eval: ValidateEvalConfig
    artifacts: list[str] = field(default_factory=lambda: ["pytorch"])
    gates: GateThresholds = field(default_factory=GateThresholds)
    promote_production_ready: bool = True
    source_path: Path | None = None


ValidateConfig = ClassifyValidateConfig | DetectValidateConfig


def artifact_export_filename(artifact: str) -> str | None:
    """Map validate artifact name to optimize export filename (if any)."""
    return _ARTIFACT_TO_EXPORT_FILE.get(artifact)


def _require_mapping(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return raw


def _int_with_default(raw: Any, default: int) -> int:
    """Parse an int, preserving ``0`` (unlike ``raw or default``)."""
    if raw is None:
        return default
    return int(raw)


def _parse_dataset_spec(raw: Any, role: str) -> DatasetSpec:
    default_split = "val" if role == "eval" else "train"
    return require_job_dataset(raw, role=f"{role}.dataset", default_split=default_split)


def _reject_validate_keys(raw: dict[str, Any], *, detection: bool) -> None:
    """Reject unknown validate YAML keys before catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    model = optional_mapping(raw, "model", path="config") or {}
    reject_unknown_keys(model, MLFLOW_MODEL_KEYS, path="model")
    eval_raw = optional_mapping(raw, "eval", path="config")
    if eval_raw is not None:
        reject_eval_keys(eval_raw, detection=detection, path="eval")
    gates = optional_mapping(raw, "gates", path="config")
    if gates is not None:
        reject_unknown_keys(gates, GATE_KEYS, path="gates")
    embedding = optional_mapping(raw, "embedding_reference", path="config")
    if embedding is not None:
        reject_unknown_keys(embedding, _EMBEDDING_KEYS, path="embedding_reference")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


def _parse_gates(raw: Any) -> GateThresholds:
    if raw is None:
        return GateThresholds()
    data = _require_mapping(raw, "gates")

    def _opt_float(key: str) -> float | None:
        if key not in data or data[key] is None:
            return None
        return float(data[key])

    return GateThresholds(
        min_top1=_opt_float("min_top1"),
        min_top5=_opt_float("min_top5"),
        min_macro_f1=_opt_float("min_macro_f1"),
        max_log_loss=_opt_float("max_log_loss"),
        max_ece=_opt_float("max_ece"),
        min_min_per_class_recall=_opt_float("min_min_per_class_recall"),
        max_top1_drop=_opt_float("max_top1_drop"),
        max_latency_ms_cpu=_opt_float("max_latency_ms_cpu"),
        max_size_mb=_opt_float("max_size_mb"),
        min_map50_95=_opt_float("min_map50_95"),
        max_map50_95_drop=_opt_float("max_map50_95_drop"),
    )


def _parse_model(raw: Any) -> ValidateModelConfig:
    data = _require_mapping(raw, "model")
    architecture = str(data.get("architecture") or "").strip().lower()
    variant = str(data.get("variant") or "").strip()
    if architecture not in _SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported model.architecture {architecture!r}")
    if architecture == "resnet" and variant not in _RESNET_BUILDERS:
        raise ValueError(f"Unsupported resnet variant {variant!r}")
    if architecture == "efficientnet" and variant not in _EFFICIENTNET_BUILDERS:
        raise ValueError(f"Unsupported efficientnet variant {variant!r}")
    if architecture == "yolo" and variant not in _YOLO_VARIANTS:
        raise ValueError(f"Unsupported yolo variant {variant!r}")

    num_classes = data.get("num_classes")
    weights_path = data.get("weights_path")
    model_id = data.get("model_id")
    mlflow_model_uri = data.get("mlflow_model_uri")
    mlflow_model_name = data.get("mlflow_model_name")
    mlflow_model_version = data.get("mlflow_model_version")
    mlflow_model_alias = data.get("mlflow_model_alias")
    return ValidateModelConfig(
        architecture=architecture,
        variant=variant,
        num_classes=int(num_classes) if num_classes is not None else None,
        weights_path=str(weights_path) if weights_path else None,
        model_id=str(model_id) if model_id else None,
        mlflow_model_uri=str(mlflow_model_uri) if mlflow_model_uri else None,
        mlflow_model_name=str(mlflow_model_name) if mlflow_model_name else None,
        mlflow_model_version=(
            str(mlflow_model_version) if mlflow_model_version is not None else None
        ),
        mlflow_model_alias=str(mlflow_model_alias) if mlflow_model_alias else None,
    )


def _has_pinned_model_identity(model: ValidateModelConfig) -> bool:
    """True when validate can resolve a specific checkpoint, not latest-by-name."""
    if model.model_id or model.mlflow_model_version or model.mlflow_model_alias:
        return True
    uri = model.mlflow_model_uri
    if not uri:
        return False
    from models.mlflow_tracking.resolve import parse_catalog_uri, parse_models_uri

    if parse_catalog_uri(uri) is not None:
        return True
    try:
        _name, version, alias = parse_models_uri(uri)
    except ValueError:
        return False
    return version is not None or alias is not None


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


def _parse_embedding_reference(raw: Any) -> EmbeddingReferenceConfig:
    if raw is None:
        return EmbeddingReferenceConfig()
    data = _require_mapping(raw, "embedding_reference")
    n_components = int(data.get("n_components", 32))
    max_ref = int(data.get("max_ref_embeddings", 5000))
    n_bins = int(data.get("n_bins", 10))
    n_clusters = int(data.get("n_clusters", 8))
    if n_components < 1:
        raise ValueError("embedding_reference.n_components must be >= 1")
    if max_ref < 1:
        raise ValueError("embedding_reference.max_ref_embeddings must be >= 1")
    if n_bins < 1:
        raise ValueError("embedding_reference.n_bins must be >= 1")
    if n_clusters < 1:
        raise ValueError("embedding_reference.n_clusters must be >= 1")
    return EmbeddingReferenceConfig(
        enabled=bool(data.get("enabled", True)),
        n_components=n_components,
        max_ref_embeddings=max_ref,
        n_bins=n_bins,
        n_clusters=n_clusters,
        random_state=int(data.get("random_state", 0)),
    )


def _parse_artifacts(raw: Any) -> list[str]:
    if raw is None:
        return ["pytorch"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("artifacts must be a non-empty list")
    artifacts: list[str] = []
    for item in raw:
        name = str(item).strip().lower()
        if name not in _SUPPORTED_ARTIFACTS:
            raise ValueError(
                f"Unsupported artifact {name!r}; "
                f"expected one of {sorted(_SUPPORTED_ARTIFACTS)}"
            )
        if name not in artifacts:
            artifacts.append(name)
    if "pytorch" not in artifacts:
        # PyTorch is the parity baseline; always evaluate it.
        artifacts.insert(0, "pytorch")
    return artifacts


def load_validate_config(
    path: str | Path, *, model_uri: str | None = None
) -> ValidateConfig:
    """Load a classify or detect validate YAML.

    Args:
        path: Path to a validate YAML file.
        model_uri: Optional ``models:/name/version`` override applied before
            identity checks so CLI ``--model-uri`` can supply a missing pin.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    data = _require_mapping(raw, "validate config")
    _reject_disabled_mlflow(data)

    if model_uri:
        model_raw = data.get("model")
        if not isinstance(model_raw, dict):
            model_raw = {}
        data = {
            **data,
            "model": {
                **model_raw,
                "weights_path": None,
                "model_id": None,
                "mlflow_model_uri": model_uri,
                "mlflow_model_name": None,
                "mlflow_model_version": None,
                "mlflow_model_alias": None,
            },
        }

    exp_raw = _require_mapping(data.get("experiment"), "experiment")
    experiment = ValidateExperimentConfig(
        name=str(exp_raw.get("name") or path.stem),
        output_dir=str(exp_raw.get("output_dir") or f"models/artifacts/{path.stem}"),
        device=str(exp_raw.get("device") or "auto"),
    )
    model = _parse_model(data.get("model"))
    _reject_validate_keys(data, detection=model.architecture in _DETECT_ARCHITECTURES)
    if not (model.mlflow_model_uri or model.mlflow_model_name or model.model_id):
        raise ValueError(
            "Validate requires model.model_id, model.mlflow_model_uri, or "
            "model.mlflow_model_name (or CLI --model-uri)"
        )

    detection = model.architecture in _DETECT_ARCHITECTURES
    eval_cfg = _parse_eval(data.get("eval"), detection=detection)
    artifacts = _parse_artifacts(data.get("artifacts"))
    gates = _parse_gates(data.get("gates"))
    promote = bool(data.get("promote_production_ready", True))
    if promote and not _has_pinned_model_identity(model):
        raise ValueError(
            "promote_production_ready requires a pinned model identity: "
            "model.model_id, model.mlflow_model_version, model.mlflow_model_alias, "
            "or a concrete models:/name/version URI"
        )

    if detection:
        return DetectValidateConfig(
            experiment=experiment,
            model=model,
            eval=eval_cfg,
            artifacts=artifacts,
            gates=gates,
            promote_production_ready=promote,
            source_path=path,
        )
    if model.num_classes is None:
        raise ValueError("Classification validate configs require model.num_classes")
    return ClassifyValidateConfig(
        experiment=experiment,
        model=model,
        eval=eval_cfg,
        artifacts=artifacts,
        gates=gates,
        promote_production_ready=promote,
        embedding_reference=_parse_embedding_reference(data.get("embedding_reference")),
        source_path=path,
    )


def apply_model_uri_override(
    config: ValidateConfig, model_uri: str | None
) -> ValidateConfig:
    """Return config with ``model.mlflow_model_uri`` replaced when override set."""
    if not model_uri:
        return config
    model = ValidateModelConfig(
        architecture=config.model.architecture,
        variant=config.model.variant,
        num_classes=config.model.num_classes,
        weights_path=config.model.weights_path,
        model_id=None,
        mlflow_model_uri=model_uri,
        mlflow_model_name=None,
        mlflow_model_version=None,
        mlflow_model_alias=None,
    )
    if isinstance(config, DetectValidateConfig):
        return DetectValidateConfig(
            experiment=config.experiment,
            model=model,
            eval=config.eval,
            artifacts=list(config.artifacts),
            gates=config.gates,
            promote_production_ready=config.promote_production_ready,
            source_path=config.source_path,
        )
    return ClassifyValidateConfig(
        experiment=config.experiment,
        model=model,
        eval=config.eval,
        artifacts=list(config.artifacts),
        gates=config.gates,
        promote_production_ready=config.promote_production_ready,
        embedding_reference=config.embedding_reference,
        source_path=config.source_path,
    )
