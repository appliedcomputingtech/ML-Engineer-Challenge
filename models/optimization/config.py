"""Load and validate YAML optimization / export configs.

Mirrors training: architecture selects ``ClassifyOptimizeConfig`` or
``DetectOptimizeConfig``.
"""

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
    JOB_DATASET_KEYS,
    MLFLOW_MODEL_KEYS,
    materialize_job_dataset,
    optional_mapping,
    reject_unknown_keys,
    require_job_dataset,
    resolve_yolo_dataset,
)
from models.optimization.formats import (
    DEFAULT_FORMATS,
    INT8_FORMATS,
    SUPPORTED_FORMATS,
)
from models.training.config import _reject_disabled_mlflow

_CLASSIFY_ARCHITECTURES = frozenset({"resnet", "efficientnet"})
_DETECT_ARCHITECTURES = frozenset({"yolo"})
_SUPPORTED_ARCHITECTURES = _CLASSIFY_ARCHITECTURES | _DETECT_ARCHITECTURES
_TOP_LEVEL_KEYS = frozenset(
    {"experiment", "model", "export", "calibration", "tensorrt", "mlflow"}
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir"})
_EXPORT_KEYS = frozenset({"formats", "image_size", "batch_size", "opset"})
_CLASSIFY_CALIB_KEYS = frozenset(
    {"dataset", "transforms", "max_batches", "num_workers"}
)
_DETECT_CALIB_KEYS = frozenset({"dataset", "max_batches"})
_TENSORRT_KEYS = frozenset({"workspace_gb"})
_MLFLOW_KEYS = frozenset({"enabled"})


@dataclass
class OptimizeExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str


@dataclass
class OptimizeModelConfig:
    """Model to export.

    Requires a catalog/MLflow identity (``model_id``, ``mlflow_model_uri``,
    ``mlflow_model_name``, or CLI ``--model-uri``). Aliases resolve via
    Postgres. Optional ``weights_path`` overrides the checkpoint file.
    """

    architecture: str
    variant: str
    weights_path: str | None = None
    num_classes: int | None = None
    model_id: str | None = None
    mlflow_model_uri: str | None = None
    mlflow_model_name: str | None = None
    mlflow_model_version: str | None = None
    mlflow_model_alias: str | None = None


@dataclass
class ExportConfig:
    """Requested export formats and tensor shapes."""

    formats: list[str] = field(default_factory=lambda: list(DEFAULT_FORMATS))
    image_size: int = 224
    batch_size: int = 1
    opset: int = 18


@dataclass
class ClassifyCalibrationConfig:
    """Calibration data for classifier static int8.

    The calibration DataLoader uses ``export.batch_size`` so feeds match the
    static ONNX graph.
    """

    dataset: DatasetSpec | None = None
    transforms_recipe: str = ""
    transforms_name: str = ""
    transforms_version: str = ""
    max_batches: int = 50
    num_workers: int = 4


@dataclass
class DetectCalibrationConfig:
    """Calibration data for YOLO int8 exports, resolved from ``dataset_id``."""

    dataset: DatasetSpec | None = None
    dataset_id: str | None = None
    yolo_data_yaml: str | None = None
    max_batches: int = 50


@dataclass
class TensorRTConfig:
    """TensorRT builder knobs (used when engines are requested)."""

    workspace_gb: float = 4.0


@dataclass
class ClassifyOptimizeConfig:
    """Optimize config for ResNet / EfficientNet."""

    experiment: OptimizeExperimentConfig
    model: OptimizeModelConfig
    export: ExportConfig
    calibration: ClassifyCalibrationConfig
    tensorrt: TensorRTConfig = field(default_factory=TensorRTConfig)
    source_path: Path | None = None


@dataclass
class DetectOptimizeConfig:
    """Optimize config for YOLO."""

    experiment: OptimizeExperimentConfig
    model: OptimizeModelConfig
    export: ExportConfig
    calibration: DetectCalibrationConfig
    tensorrt: TensorRTConfig = field(default_factory=TensorRTConfig)
    source_path: Path | None = None


OptimizeConfig = ClassifyOptimizeConfig | DetectOptimizeConfig


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if value is None:
        raise ValueError(f"Missing required config section: {key}")
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a mapping")
    return value


def _parse_experiment(
    exp_raw: dict[str, Any], config_path: Path
) -> OptimizeExperimentConfig:
    name = str(exp_raw.get("name") or config_path.stem)
    output_dir = str(exp_raw.get("output_dir") or f"models/artifacts/{name}")
    return OptimizeExperimentConfig(name=name, output_dir=output_dir)


def _parse_export(export_raw: dict[str, Any]) -> ExportConfig:
    formats_raw = export_raw.get("formats", list(DEFAULT_FORMATS))
    if not isinstance(formats_raw, list) or not formats_raw:
        raise ValueError("export.formats must be a non-empty list")
    formats = [str(item).lower() for item in formats_raw]
    unknown = set(formats) - SUPPORTED_FORMATS
    if unknown:
        raise ValueError(
            f"Unsupported export formats {sorted(unknown)}. "
            f"Choose from {sorted(SUPPORTED_FORMATS)}"
        )

    image_size = int(export_raw.get("image_size", 224))
    batch_size = int(export_raw.get("batch_size", 1))
    opset = int(export_raw.get("opset", 18))
    if image_size <= 0:
        raise ValueError("export.image_size must be > 0")
    if batch_size <= 0:
        raise ValueError("export.batch_size must be > 0")
    if opset <= 0:
        raise ValueError("export.opset must be > 0")
    return ExportConfig(
        formats=formats,
        image_size=image_size,
        batch_size=batch_size,
        opset=opset,
    )


def _parse_tensorrt(trt_raw: dict[str, Any]) -> TensorRTConfig:
    return TensorRTConfig(workspace_gb=float(trt_raw.get("workspace_gb", 4.0)))


def _parse_weights(model_raw: dict[str, Any]) -> str | None:
    """Return an explicit checkpoint path, or ``None`` if omitted.

    Auto ``<output_dir>/best.pt`` and MLflow downloads are resolved at
    optimize runtime (see ``resolve_optimize_checkpoint``).
    """
    weights_path = model_raw.get("weights_path")
    if weights_path is None or weights_path == "":
        return None
    weights = Path(str(weights_path))
    if not weights.exists():
        raise FileNotFoundError(f"model.weights_path not found: {weights}")
    return str(weights.resolve())


def _parse_mlflow_model_fields(model_raw: dict[str, Any]) -> dict[str, str | None]:
    """Parse catalog / MLflow identity fields from ``model:``."""
    model_id = model_raw.get("model_id")
    uri = model_raw.get("mlflow_model_uri")
    name = model_raw.get("mlflow_model_name")
    version = model_raw.get("mlflow_model_version")
    alias = model_raw.get("mlflow_model_alias")
    model_id_s = str(model_id).strip() if model_id not in (None, "") else None
    uri_s = str(uri).strip() if uri not in (None, "") else None
    name_s = str(name).strip() if name not in (None, "") else None
    version_s = str(version).strip() if version not in (None, "") else None
    alias_s = str(alias).strip() if alias not in (None, "") else None
    if uri_s and name_s:
        raise ValueError(
            "Provide only one of model.mlflow_model_uri or model.mlflow_model_name"
        )
    if version_s and alias_s:
        raise ValueError(
            "Provide only one of model.mlflow_model_version or model.mlflow_model_alias"
        )
    if (version_s or alias_s) and not name_s and not uri_s and not model_id_s:
        raise ValueError(
            "model.mlflow_model_version/alias require model.mlflow_model_name, "
            "model.mlflow_model_uri, or model.model_id"
        )
    if not uri_s and not name_s and not model_id_s:
        raise ValueError(
            "Optimize requires model.model_id, model.mlflow_model_uri, or "
            "model.mlflow_model_name (or CLI --model-uri)"
        )
    return {
        "model_id": model_id_s,
        "mlflow_model_uri": uri_s,
        "mlflow_model_name": name_s,
        "mlflow_model_version": version_s,
        "mlflow_model_alias": alias_s,
    }


def _reject_optimize_keys(raw: dict[str, Any], *, detect: bool) -> None:
    """Reject unknown optimize YAML keys before catalog lookup."""
    reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    model = optional_mapping(raw, "model", path="config") or {}
    reject_unknown_keys(model, MLFLOW_MODEL_KEYS, path="model")
    export = optional_mapping(raw, "export", path="config")
    if export is not None:
        reject_unknown_keys(export, _EXPORT_KEYS, path="export")
    calib = optional_mapping(raw, "calibration", path="config") or {}
    reject_unknown_keys(
        calib,
        _DETECT_CALIB_KEYS if detect else _CLASSIFY_CALIB_KEYS,
        path="calibration",
    )
    dataset = calib.get("dataset")
    if isinstance(dataset, dict):
        reject_unknown_keys(dataset, JOB_DATASET_KEYS, path="calibration.dataset")
    transforms = calib.get("transforms")
    if isinstance(transforms, dict):
        reject_unknown_keys(
            transforms, frozenset({"name", "version"}), path="calibration.transforms"
        )
    trt = optional_mapping(raw, "tensorrt", path="config")
    if trt is not None:
        reject_unknown_keys(trt, _TENSORRT_KEYS, path="tensorrt")
    mlflow = optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")


def _parse_classify_calibration(
    calib_raw: dict[str, Any], formats: list[str]
) -> ClassifyCalibrationConfig:
    needs_calib = bool(set(formats) & INT8_FORMATS)
    dataset_spec: DatasetSpec | None = None
    transforms_name = ""
    transforms_version = ""
    transforms_recipe = ""

    if needs_calib:
        ds_raw = calib_raw.get("dataset")
        spec = require_job_dataset(ds_raw, role="calibration.dataset")
        dataset_spec = materialize_job_dataset(spec, require_exists=True)
        transforms_name, transforms_version, transforms_recipe = (
            resolve_config_recipe_pin(calib_raw, field="calibration")
        )

    return ClassifyCalibrationConfig(
        dataset=dataset_spec,
        transforms_recipe=transforms_recipe,
        transforms_name=transforms_name,
        transforms_version=transforms_version,
        max_batches=int(calib_raw.get("max_batches", 50)),
        num_workers=int(calib_raw.get("num_workers", 4)),
    )


def _parse_detect_calibration(
    calib_raw: dict[str, Any], formats: list[str]
) -> DetectCalibrationConfig:
    needs_calib = bool(set(formats) & INT8_FORMATS)
    yolo_data_yaml: str | None = None

    dataset_spec: DatasetSpec | None = None
    dataset_id: str | None = None
    if needs_calib:
        spec = require_job_dataset(calib_raw.get("dataset"), role="calibration.dataset")
        dataset_spec, yolo_data_yaml = resolve_yolo_dataset(
            spec, role="calibration.dataset"
        )
        dataset_id = dataset_spec.dataset_id

    return DetectCalibrationConfig(
        dataset=dataset_spec,
        dataset_id=dataset_id,
        yolo_data_yaml=yolo_data_yaml,
        max_batches=int(calib_raw.get("max_batches", 50)),
    )


def load_optimize_config(
    path: str | Path,
    *,
    model_uri: str | None = None,
) -> OptimizeConfig:
    """Load an optimize YAML into a classify or detect config.

    Args:
        path: Path to a YAML file under ``configs/optimize/``.
        model_uri: Optional ``models:/name/version`` override (CLI ``--model-uri``).
            Applied before ``weights_path`` existence checks so a stale local
            checkpoint cannot block the override.

    Returns:
        ``ClassifyOptimizeConfig`` or ``DetectOptimizeConfig``.
    """
    config_path = Path(path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Optimize config not found: {config_path}")

    with config_path.open() as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Optimize config root must be a mapping")

    _reject_disabled_mlflow(raw)

    exp_raw = _require_mapping(raw, "experiment")
    model_raw = _require_mapping(raw, "model")
    export_raw = raw.get("export") or {}
    if export_raw is not None and not isinstance(export_raw, dict):
        raise ValueError("export must be a mapping")
    calib_raw = raw.get("calibration") or {}
    if not isinstance(calib_raw, dict):
        raise ValueError("calibration must be a mapping")
    trt_raw = raw.get("tensorrt") or {}
    if not isinstance(trt_raw, dict):
        raise ValueError("tensorrt must be a mapping")

    if model_uri:
        # CLI override wins over YAML weights / catalog identity fields.
        model_raw = {
            **model_raw,
            "weights_path": None,
            "model_id": None,
            "mlflow_model_uri": model_uri,
            "mlflow_model_name": None,
            "mlflow_model_version": None,
            "mlflow_model_alias": None,
        }

    architecture = str(model_raw.get("architecture", "")).lower()
    _reject_optimize_keys(raw, detect=architecture in _DETECT_ARCHITECTURES)
    if architecture not in _SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Choose from {sorted(_SUPPORTED_ARCHITECTURES)}"
        )

    variant = str(model_raw.get("variant", ""))
    if architecture == "resnet" and variant not in _RESNET_BUILDERS:
        raise ValueError(f"Unknown ResNet variant '{variant}'")
    if architecture == "efficientnet" and variant not in _EFFICIENTNET_BUILDERS:
        raise ValueError(f"Unknown EfficientNet variant '{variant}'")
    if architecture == "yolo" and variant not in _YOLO_VARIANTS:
        if not variant.endswith(".pt"):
            raise ValueError(f"Unknown YOLO variant '{variant}'")

    export = _parse_export(export_raw)
    experiment = _parse_experiment(exp_raw, config_path)
    weights_path = _parse_weights(model_raw)
    mlflow_fields = _parse_mlflow_model_fields(model_raw)
    tensorrt = _parse_tensorrt(trt_raw)

    if architecture in _CLASSIFY_ARCHITECTURES:
        num_classes = model_raw.get("num_classes")
        if num_classes is None:
            raise ValueError("model.num_classes is required for classifiers")
        num_classes = int(num_classes)
        if num_classes <= 0:
            raise ValueError("model.num_classes must be > 0")
        return ClassifyOptimizeConfig(
            experiment=experiment,
            model=OptimizeModelConfig(
                architecture=architecture,
                variant=variant,
                weights_path=weights_path,
                num_classes=num_classes,
                **mlflow_fields,
            ),
            export=export,
            calibration=_parse_classify_calibration(calib_raw, export.formats),
            tensorrt=tensorrt,
            source_path=config_path,
        )

    return DetectOptimizeConfig(
        experiment=experiment,
        model=OptimizeModelConfig(
            architecture=architecture,
            variant=variant,
            weights_path=weights_path,
            num_classes=(
                int(model_raw["num_classes"])
                if model_raw.get("num_classes") is not None
                else None
            ),
            **mlflow_fields,
        ),
        export=export,
        calibration=_parse_detect_calibration(calib_raw, export.formats),
        tensorrt=tensorrt,
        source_path=config_path,
    )
