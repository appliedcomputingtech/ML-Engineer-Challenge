"""Load drift-detection YAML configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.data.transforms import resolve_config_recipe_pin
from models.job_config import (
    materialize_job_dataset,
    optional_mapping,
    reject_eval_keys,
    reject_unknown_keys,
)
from models.training.config import _reject_disabled_mlflow
from models.validation.config import ValidateEvalConfig, _parse_dataset_spec
from models.validation.drift import DriftThresholds

_TOP_LEVEL_KEYS = frozenset(
    {
        "experiment",
        "embedding_model",
        "prediction_model",
        "model",
        "reference",
        "current",
        "reference_run_id",
        "include_prediction_drift",
        "gate_on_prediction_drift",
        "thresholds",
        "mlflow",
    }
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir", "device"})
_MODEL_KEYS = frozenset(
    {
        "architecture",
        "variant",
        "num_classes",
        "model_id",
        "mlflow_model_uri",
        "mlflow_model_name",
        "mlflow_model_version",
        "mlflow_model_alias",
        "weights_path",
        "pretrained",
    }
)
_CURRENT_KEYS = frozenset(
    {
        "eval",
        "embeddings_path",
        "embeddings_projected",
        "scores_path",
        "predictions_path",
    }
)
_REFERENCE_KEYS = frozenset({"eval"})
_THRESHOLD_KEYS = frozenset({"max_psi", "alpha", "max_ks_frac_failed"})
_MLFLOW_KEYS = frozenset({"enabled"})


def _reject_drift_keys(raw: dict[str, Any]) -> None:
    """Reject unknown drift YAML keys before catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    for label in ("embedding_model", "prediction_model", "model"):
        mapping = optional_mapping(raw, label, path="config")
        if mapping is not None:
            reject_unknown_keys(mapping, _MODEL_KEYS, path=label)
    current = optional_mapping(raw, "current", path="config")
    if current is not None:
        reject_unknown_keys(current, _CURRENT_KEYS, path="current")
        eval_raw = current.get("eval")
        if isinstance(eval_raw, dict):
            reject_eval_keys(eval_raw, detection=False, path="current.eval")
    reference = optional_mapping(raw, "reference", path="config")
    if reference is not None:
        reject_unknown_keys(reference, _REFERENCE_KEYS, path="reference")
        eval_raw = reference.get("eval")
        if isinstance(eval_raw, dict):
            reject_eval_keys(eval_raw, detection=False, path="reference.eval")
    thresholds = optional_mapping(raw, "thresholds", path="config")
    if thresholds is not None:
        reject_unknown_keys(thresholds, _THRESHOLD_KEYS, path="thresholds")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


@dataclass
class DriftExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str
    device: str = "auto"


@dataclass
class DriftModelConfig:
    """A catalog / path / pretrained encoder used by drift.

    For ``embedding_model``, the head is unused (penultimate avgpool).
    ``pretrained: true`` loads ImageNet weights without a registry pin.
    Aliases resolve via the Postgres catalog.
    """

    architecture: str
    variant: str
    num_classes: int = 1000
    model_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
    mlflow_model_alias: str | None = None
    weights_path: str | None = None
    pretrained: bool = False


@dataclass
class DriftCurrentConfig:
    """Current monitoring window."""

    eval: ValidateEvalConfig | None = None
    embeddings_path: str | None = None
    embeddings_projected: bool = False
    scores_path: str | None = None
    predictions_path: str | None = None


@dataclass
class DriftReferenceConfig:
    """Optional on-the-fly reference bootstrap when no MLflow ref exists."""

    eval: ValidateEvalConfig | None = None


@dataclass
class DriftConfig:
    """Parsed drift job configuration."""

    experiment: DriftExperimentConfig
    current: DriftCurrentConfig
    embedding_model: DriftModelConfig | None = None
    prediction_model: DriftModelConfig | None = None
    reference: DriftReferenceConfig = field(default_factory=DriftReferenceConfig)
    thresholds: DriftThresholds = field(default_factory=DriftThresholds)
    reference_run_id: str | None = None
    include_prediction_drift: bool = False
    gate_on_prediction_drift: bool = False
    source_path: Path | None = None

    @property
    def model(self) -> DriftModelConfig | None:
        """Backward-compat alias for ``prediction_model``."""
        return self.prediction_model


def embedding_model_identity(model: DriftModelConfig) -> str:
    """Stable string identity for tags / reference matching."""
    if model.model_id:
        return f"catalog_id:{model.model_id}"
    if model.mlflow_model_uri:
        return model.mlflow_model_uri.strip()
    if model.mlflow_model_name:
        if model.mlflow_model_version is not None:
            return f"models:/{model.mlflow_model_name}/{model.mlflow_model_version}"
        alias = model.mlflow_model_alias or "production_ready"
        # Catalog SoT for aliases (not an MLflow registry alias URI).
        return f"catalog:{model.mlflow_model_name}/{alias}"
    if model.weights_path:
        return f"weights:{Path(model.weights_path).resolve()}"
    if model.pretrained:
        return f"pretrained:{model.architecture}/{model.variant}"
    raise ValueError(
        "embedding_model needs model_id / mlflow identity, weights_path, "
        "or pretrained: true"
    )


def _require_mapping(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return raw


def _parse_thresholds(raw: Any) -> DriftThresholds:
    if raw is None:
        return DriftThresholds()
    data = _require_mapping(raw, "thresholds")
    max_psi = float(data.get("max_psi", 0.25))
    alpha = float(data.get("alpha", 0.05))
    max_ks_frac = float(data.get("max_ks_frac_failed", 0.1))
    if max_psi <= 0:
        raise ValueError("thresholds.max_psi must be > 0")
    if not (0.0 < alpha < 1.0):
        raise ValueError("thresholds.alpha must be in (0, 1)")
    if not (0.0 <= max_ks_frac <= 1.0):
        raise ValueError("thresholds.max_ks_frac_failed must be in [0, 1]")
    return DriftThresholds(
        max_psi=max_psi,
        alpha=alpha,
        max_ks_frac_failed=max_ks_frac,
    )


def _parse_model(raw: Any, *, label: str, default_alias: bool) -> DriftModelConfig:
    data = _require_mapping(raw, label)
    architecture = str(data.get("architecture") or "").strip().lower()
    variant = str(data.get("variant") or "").strip()
    if architecture == "resnet" and variant not in _RESNET_BUILDERS:
        raise ValueError(f"Unsupported resnet variant {variant!r}")
    if architecture == "efficientnet" and variant not in _EFFICIENTNET_BUILDERS:
        raise ValueError(f"Unsupported efficientnet variant {variant!r}")
    if architecture not in {"resnet", "efficientnet"}:
        raise ValueError(
            f"Unsupported {label}.architecture {architecture!r} "
            "(supports resnet/efficientnet)"
        )
    num_classes = int(data.get("num_classes") or 1000)
    model_id = data.get("model_id")
    uri = data.get("mlflow_model_uri")
    name = data.get("mlflow_model_name")
    alias = data.get("mlflow_model_alias")
    version = data.get("mlflow_model_version")
    weights = data.get("weights_path")
    pretrained = bool(data.get("pretrained", False))
    if (
        default_alias
        and name
        and not uri
        and not alias
        and version is None
        and not weights
        and not pretrained
        and not model_id
    ):
        alias = "production_ready"
    if not (uri or name or weights or pretrained or model_id):
        raise ValueError(
            f"{label} requires model_id, mlflow_model_uri/name, weights_path, "
            "or pretrained: true"
        )
    return DriftModelConfig(
        architecture=architecture,
        variant=variant,
        num_classes=num_classes,
        model_id=str(model_id) if model_id else None,
        mlflow_model_uri=str(uri) if uri else None,
        mlflow_model_name=str(name) if name else None,
        mlflow_model_version=str(version) if version is not None else None,
        mlflow_model_alias=str(alias) if alias else None,
        weights_path=str(weights) if weights else None,
        pretrained=pretrained,
    )


def _parse_eval(raw: Any, label: str) -> ValidateEvalConfig:
    data = _require_mapping(raw, label)
    dataset = materialize_job_dataset(_parse_dataset_spec(data.get("dataset"), "eval"))
    name, version, recipe_path = resolve_config_recipe_pin(data, field=label)
    max_batches = data.get("max_batches")
    return ValidateEvalConfig(
        dataset=dataset,
        transforms_recipe=recipe_path,
        transforms_name=name,
        transforms_version=version,
        image_size=int(data.get("image_size") or 224),
        batch_size=int(data.get("batch_size") or 64),
        num_workers=int(data.get("num_workers") or 4),
        max_batches=int(max_batches) if max_batches is not None else None,
        yolo_data_yaml=None,
    )


def load_drift_config(path: str | Path) -> DriftConfig:
    """Load a drift YAML."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    data = _require_mapping(raw, "drift config")
    _reject_disabled_mlflow(data)
    _reject_drift_keys(data)

    exp_raw = _require_mapping(data.get("experiment"), "experiment")
    experiment = DriftExperimentConfig(
        name=str(exp_raw.get("name") or path.stem),
        output_dir=str(exp_raw.get("output_dir") or f"models/artifacts/{path.stem}"),
        device=str(exp_raw.get("device") or "auto"),
    )

    embedding_model = None
    if data.get("embedding_model") is not None:
        embedding_model = _parse_model(
            data.get("embedding_model"),
            label="embedding_model",
            default_alias=True,
        )

    prediction_raw = data.get("prediction_model")
    if prediction_raw is None and data.get("model") is not None:
        prediction_raw = data.get("model")
    prediction_model = None
    if prediction_raw is not None:
        prediction_model = _parse_model(
            prediction_raw,
            label="prediction_model",
            default_alias=True,
        )

    current_raw = _require_mapping(data.get("current"), "current")
    scores_path = current_raw.get("scores_path")
    predictions_path = current_raw.get("predictions_path")
    embeddings_path = current_raw.get("embeddings_path")
    embeddings_projected = bool(current_raw.get("embeddings_projected", False))
    eval_cfg = None
    if current_raw.get("eval") is not None:
        eval_cfg = _parse_eval(current_raw.get("eval"), "current.eval")
    if scores_path is None and eval_cfg is None and embeddings_path is None:
        raise ValueError(
            "current requires eval, embeddings_path, or scores_path/predictions_path"
        )
    if (scores_path is None) ^ (predictions_path is None):
        raise ValueError("scores_path and predictions_path must be set together")

    current = DriftCurrentConfig(
        eval=eval_cfg,
        embeddings_path=str(embeddings_path) if embeddings_path else None,
        embeddings_projected=embeddings_projected,
        scores_path=str(scores_path) if scores_path else None,
        predictions_path=str(predictions_path) if predictions_path else None,
    )

    ref_cfg = DriftReferenceConfig()
    if data.get("reference") is not None:
        ref_raw = _require_mapping(data.get("reference"), "reference")
        ref_eval = None
        if ref_raw.get("eval") is not None:
            ref_eval = _parse_eval(ref_raw.get("eval"), "reference.eval")
        ref_cfg = DriftReferenceConfig(eval=ref_eval)

    # Embedding-from-images needs an embedder unless only npy dumps are used.
    needs_embedder = bool(eval_cfg) and embeddings_path is None
    needs_embedder = needs_embedder or ref_cfg.eval is not None
    if needs_embedder and embedding_model is None and prediction_model is not None:
        # Legacy: single ``model`` block used as the embedder.
        embedding_model = prediction_model
    if needs_embedder and embedding_model is None:
        raise ValueError(
            "embedding_model is required when current.eval / reference.eval "
            "must be embedded (or provide current.embeddings_path)"
        )

    ref = data.get("reference_run_id")
    return DriftConfig(
        experiment=experiment,
        current=current,
        embedding_model=embedding_model,
        prediction_model=prediction_model,
        reference=ref_cfg,
        thresholds=_parse_thresholds(data.get("thresholds")),
        reference_run_id=str(ref) if ref else None,
        include_prediction_drift=bool(data.get("include_prediction_drift", False)),
        gate_on_prediction_drift=bool(data.get("gate_on_prediction_drift", False)),
        source_path=path,
    )
