"""Load and validate YAML training configs.

Classification and detection use separate config types that share only
experiment identity / logging. ``load_train_config`` peeks at
``model.architecture`` and returns the matching type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.architectures.yolo import _YOLO_VARIANTS
from models.data.resolve import materialize_dataset_spec, parse_dataset_mapping
from models.data.specs import DatasetSpec
from models.data.transforms import load_transform_recipe, parse_recipe_pin

_CLASSIFY_ARCHITECTURES = frozenset({"resnet", "efficientnet"})
_DETECT_ARCHITECTURES = frozenset({"yolo"})
_SUPPORTED_ARCHITECTURES = _CLASSIFY_ARCHITECTURES | _DETECT_ARCHITECTURES
_SUPPORTED_OPTIMIZERS = frozenset({"adamw", "sgd"})
_SUPPORTED_LOSSES = frozenset({"cross_entropy"})
_SUPPORTED_SCHEDULERS = frozenset({"cosine", "step", "plateau", "none", "null", ""})
_SUPPORTED_DATASET_NAMES = frozenset({"cifar100", "tiny_imagenet", "image_folder"})
_CIFAR_SPLITS = frozenset({"train", "test", "val"})
_TINY_SPLITS = frozenset({"train", "val", "test"})
_METRIC_KEYS = frozenset({"train_loss", "train_accuracy", "val_loss", "val_accuracy"})
_MONITOR_MODES = frozenset({"min", "max"})


# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Run identity and reproducibility."""

    name: str = "experiment"
    output_dir: str = "models/artifacts/experiment"
    seed: int = 42
    device: str = "auto"
    deterministic: bool = True


@dataclass
class LoggingConfig:
    """Checkpoint / logging preferences."""

    log_every_n_steps: int = 50
    save_best_only: bool = True


def _reject_disabled_mlflow(raw: dict[str, Any]) -> None:
    """Train/optimize always log to MLflow; reject an explicit opt-out."""
    section = raw.get("mlflow")
    if section in (None, ""):
        return
    if not isinstance(section, dict):
        raise ValueError("mlflow must be a mapping")
    if "enabled" in section and not bool(section["enabled"]):
        raise ValueError(
            "mlflow.enabled cannot be false; train/optimize always log to MLflow"
        )


_TOP_LEVEL_KEYS = frozenset(
    {"experiment", "model", "data", "train", "logging", "mlflow"}
)
_EXPERIMENT_KEYS = frozenset({"name", "output_dir", "seed", "device", "deterministic"})
_LOGGING_KEYS = frozenset({"log_every_n_steps", "save_best_only"})
_MLFLOW_KEYS = frozenset({"enabled"})
_CLASSIFY_MODEL_KEYS = frozenset(
    {"architecture", "variant", "num_classes", "pretrained", "weights_path", "freeze"}
)
_FREEZE_KEYS = frozenset({"backbone", "except_last_n", "unfreeze_modules"})
_CLASSIFY_DATA_KEYS = frozenset(
    {"train_dataset", "val_dataset", "image_size", "num_workers", "transforms"}
)
_DATASET_KEYS = frozenset({"dataset_id", "split"})
_TRANSFORMS_KEYS = frozenset({"name", "version"})
_CLASSIFY_TRAIN_KEYS = frozenset(
    {
        "epochs",
        "batch_size",
        "optimizer",
        "scheduler",
        "mixed_precision",
        "amp",
        "grad_clip",
        "loss",
        "early_stopping",
    }
)
_OPTIMIZER_KEYS = frozenset({"name", "lr", "weight_decay", "momentum"})
_SCHEDULER_KEYS = frozenset(
    {
        "name",
        "warmup_epochs",
        "eta_min",
        "step_size",
        "gamma",
        "factor",
        "patience",
        "monitor",
        "mode",
    }
)
_MIXED_PRECISION_KEYS = frozenset({"enabled", "dtype"})
_GRAD_CLIP_KEYS = frozenset({"enabled", "max_norm"})
_EARLY_STOPPING_KEYS = frozenset({"patience", "monitor", "mode"})
_DETECT_MODEL_KEYS = frozenset(
    {"architecture", "variant", "pretrained", "weights_path"}
)
_DETECT_DATA_KEYS = frozenset({"dataset_id", "image_size", "num_workers"})
_DETECT_TRAIN_KEYS = frozenset(
    {"epochs", "batch_size", "amp", "mixed_precision", "yolo_kwargs"}
)


def _reject_unknown_keys(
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


def _optional_mapping(
    raw: dict[str, Any], key: str, *, path: str
) -> dict[str, Any] | None:
    """Return a nested mapping, or ``None`` when the key is omitted."""
    if key not in raw or raw[key] in (None, ""):
        return None
    value = raw[key]
    if not isinstance(value, dict):
        raise ValueError(f"{path}.{key} must be a mapping")
    return value


def _reject_unknown_train_keys(raw: dict[str, Any], *, detect: bool) -> None:
    """Reject unknown keys in a classification or YOLO train YAML.

    Checks run before dataset catalog lookup so typos fail without I/O.
    ``train.yolo_kwargs`` stays an open mapping because it is forwarded to
    Ultralytics.
    """
    _reject_unknown_keys(raw, _TOP_LEVEL_KEYS, path="config")
    experiment = _optional_mapping(raw, "experiment", path="config")
    if experiment is not None:
        _reject_unknown_keys(experiment, _EXPERIMENT_KEYS, path="experiment")
    logging = _optional_mapping(raw, "logging", path="config")
    if logging is not None:
        _reject_unknown_keys(logging, _LOGGING_KEYS, path="logging")
    mlflow = _optional_mapping(raw, "mlflow", path="config")
    if mlflow is not None:
        _reject_unknown_keys(mlflow, _MLFLOW_KEYS, path="mlflow")

    model = _optional_mapping(raw, "model", path="config") or {}
    data = _optional_mapping(raw, "data", path="config") or {}
    train = _optional_mapping(raw, "train", path="config") or {}

    if detect:
        _reject_unknown_keys(model, _DETECT_MODEL_KEYS, path="model")
        _reject_unknown_keys(data, _DETECT_DATA_KEYS, path="data")
        _reject_unknown_keys(train, _DETECT_TRAIN_KEYS, path="train")
        mixed = train.get("mixed_precision")
        if isinstance(mixed, dict):
            _reject_unknown_keys(
                mixed, _MIXED_PRECISION_KEYS, path="train.mixed_precision"
            )
        yolo_kwargs = train.get("yolo_kwargs")
        if yolo_kwargs is not None and not isinstance(yolo_kwargs, dict):
            raise ValueError("train.yolo_kwargs must be a mapping")
        if isinstance(yolo_kwargs, dict):
            from models.training.yolo_trainer import reserved_yolo_kwargs

            blocked = reserved_yolo_kwargs(yolo_kwargs)
            if blocked:
                raise ValueError(
                    "train.yolo_kwargs cannot override catalog/runtime keys: "
                    + ", ".join(blocked)
                )
        return

    _reject_unknown_keys(model, _CLASSIFY_MODEL_KEYS, path="model")
    freeze = model.get("freeze")
    if isinstance(freeze, dict):
        _reject_unknown_keys(freeze, _FREEZE_KEYS, path="model.freeze")
    elif freeze is not None:
        raise ValueError("model.freeze must be a mapping")

    _reject_unknown_keys(data, _CLASSIFY_DATA_KEYS, path="data")
    for dataset_key in ("train_dataset", "val_dataset"):
        dataset = data.get(dataset_key)
        if isinstance(dataset, dict):
            _reject_unknown_keys(dataset, _DATASET_KEYS, path=f"data.{dataset_key}")
    transforms = data.get("transforms")
    if isinstance(transforms, dict):
        _reject_unknown_keys(transforms, _TRANSFORMS_KEYS, path="data.transforms")

    _reject_unknown_keys(train, _CLASSIFY_TRAIN_KEYS, path="train")
    optimizer = train.get("optimizer")
    if isinstance(optimizer, dict):
        _reject_unknown_keys(optimizer, _OPTIMIZER_KEYS, path="train.optimizer")
    scheduler = train.get("scheduler")
    if isinstance(scheduler, dict):
        _reject_unknown_keys(scheduler, _SCHEDULER_KEYS, path="train.scheduler")
    mixed = train.get("mixed_precision")
    if isinstance(mixed, dict):
        _reject_unknown_keys(mixed, _MIXED_PRECISION_KEYS, path="train.mixed_precision")
    grad_clip = train.get("grad_clip")
    if isinstance(grad_clip, dict):
        _reject_unknown_keys(grad_clip, _GRAD_CLIP_KEYS, path="train.grad_clip")
    early = train.get("early_stopping")
    if isinstance(early, dict):
        _reject_unknown_keys(early, _EARLY_STOPPING_KEYS, path="train.early_stopping")
    elif early is not None:
        raise ValueError("train.early_stopping must be a mapping")


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


@dataclass
class FreezeConfig:
    """Layer-freeze policy for classification models."""

    backbone: bool = False
    except_last_n: int | None = None
    unfreeze_modules: list[str] = field(default_factory=list)


@dataclass
class ClassifyModelConfig:
    """Classifier model selection and init options."""

    architecture: str = "resnet"
    variant: str = "resnet50"
    num_classes: int | None = None
    pretrained: bool = True
    weights_path: str | None = None
    freeze: FreezeConfig = field(default_factory=FreezeConfig)


@dataclass
class TransformsConfig:
    """Versioned Albumentations recipe reference for classification training."""

    name: str = "imagenet_classify"
    version: str = "1"
    recipe: str = "imagenet_classify"


@dataclass
class ClassifyDataConfig:
    """Classification data sources and loader settings."""

    train_dataset: DatasetSpec | None = None
    val_dataset: DatasetSpec | None = None
    image_size: int = 224
    num_workers: int = 4
    transforms: TransformsConfig = field(default_factory=TransformsConfig)


@dataclass
class OptimizerConfig:
    """Optimizer hyperparameters."""

    name: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-2
    momentum: float = 0.9


@dataclass
class MixedPrecisionConfig:
    """Automatic mixed precision (AMP) settings."""

    enabled: bool = True
    # float16 uses GradScaler; bfloat16 does not.
    dtype: str = "float16"


@dataclass
class GradClipConfig:
    """Gradient clipping settings."""

    enabled: bool = True
    max_norm: float = 1.0


@dataclass
class SchedulerConfig:
    """LR scheduler hyperparameters.

    Supported ``name`` values:
      - ``cosine``: CosineAnnealingLR (optional linear warmup)
      - ``step``: StepLR
      - ``plateau``: ReduceLROnPlateau (steps on a monitored metric)
      - ``none``: constant learning rate
    """

    name: str = "cosine"
    warmup_epochs: int = 0
    eta_min: float = 0.0
    step_size: int = 10
    gamma: float = 0.1
    # ReduceLROnPlateau
    factor: float = 0.1
    patience: int = 3
    monitor: str = "val_loss"
    mode: str = "min"


@dataclass
class EarlyStoppingConfig:
    """Optional early stopping."""

    patience: int = 10
    monitor: str = "val_accuracy"
    mode: str = "max"


@dataclass
class ClassifyTrainHyperParams:
    """Classification optimization loop settings."""

    epochs: int = 20
    batch_size: int = 64
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    mixed_precision: MixedPrecisionConfig = field(default_factory=MixedPrecisionConfig)
    grad_clip: GradClipConfig = field(default_factory=GradClipConfig)
    loss: str = "cross_entropy"
    early_stopping: EarlyStoppingConfig | None = None

    @property
    def amp(self) -> bool:
        """Backward-compatible alias for ``mixed_precision.enabled``."""
        return self.mixed_precision.enabled


@dataclass
class ClassifyTrainConfig:
    """Top-level classification training configuration."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ClassifyModelConfig = field(default_factory=ClassifyModelConfig)
    data: ClassifyDataConfig = field(default_factory=ClassifyDataConfig)
    train: ClassifyTrainHyperParams = field(default_factory=ClassifyTrainHyperParams)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    source_path: Path | None = None

    @property
    def is_yolo(self) -> bool:
        """Classification configs are never YOLO."""
        return False


# ---------------------------------------------------------------------------
# Detection (YOLO / Ultralytics)
# ---------------------------------------------------------------------------


@dataclass
class DetectModelConfig:
    """Detector model selection (Ultralytics YOLO)."""

    architecture: str = "yolo"
    variant: str = "yolov8n"
    pretrained: bool = True
    weights_path: str | None = None


@dataclass
class DetectDataConfig:
    """Detection data resolved from a catalog ``dataset_id``."""

    dataset_id: str
    yolo_data_yaml: str
    image_size: int = 640
    num_workers: int = 4
    dataset_root: str | None = None


@dataclass
class DetectTrainHyperParams:
    """YOLO train settings forwarded to Ultralytics."""

    epochs: int = 50
    batch_size: int = 16
    amp: bool = True
    yolo_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectTrainConfig:
    """Top-level YOLO detection training configuration."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: DetectModelConfig = field(default_factory=DetectModelConfig)
    data: DetectDataConfig = field(
        default_factory=lambda: DetectDataConfig(dataset_id="", yolo_data_yaml="")
    )
    train: DetectTrainHyperParams = field(default_factory=DetectTrainHyperParams)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    source_path: Path | None = None

    @property
    def is_yolo(self) -> bool:
        """Detection configs always use the YOLO trainer."""
        return True


TrainConfig = ClassifyTrainConfig | DetectTrainConfig


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _require_mapping(raw: Any, key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Config key '{key}' must be a mapping")
    return value


def _parse_dataset_spec(raw: Any, default_split: str) -> DatasetSpec | None:
    if raw is None:
        return None
    try:
        spec = parse_dataset_mapping(raw, default_split)
    except ValueError as exc:
        raise ValueError(f"train_dataset/val_dataset: {exc}") from exc
    _require_train_dataset_id(spec, role="train_dataset/val_dataset")
    return spec


def _require_train_dataset_id(spec: DatasetSpec, *, role: str) -> None:
    """Training jobs must reference a Postgres catalog ``dataset_id``."""
    if not spec.dataset_id:
        raise ValueError(
            f"{role} requires dataset_id. Register the dataset in Postgres "
            "(make dataset-seed or models.dataset_cli register) and pin that UUID."
        )
    extras = [
        name
        for name, value in (
            ("slug", spec.slug),
            ("name", spec.name),
            ("root", spec.root),
        )
        if value
    ]
    if extras:
        raise ValueError(
            f"{role} must reference dataset_id only; remove {', '.join(extras)}."
        )


def _parse_mixed_precision_config(train_raw: dict[str, Any]) -> MixedPrecisionConfig:
    """Parse ``mixed_precision`` block or legacy ``amp: bool``."""
    mp_raw = train_raw.get("mixed_precision")
    if mp_raw is None:
        return MixedPrecisionConfig(enabled=bool(train_raw.get("amp", True)))
    if isinstance(mp_raw, bool):
        return MixedPrecisionConfig(enabled=mp_raw)
    if not isinstance(mp_raw, dict):
        raise ValueError("train.mixed_precision must be a bool or mapping")
    dtype = str(mp_raw.get("dtype", "float16")).lower()
    if dtype in {"fp16", "float16", "half"}:
        dtype = "float16"
    elif dtype in {"bf16", "bfloat16"}:
        dtype = "bfloat16"
    else:
        raise ValueError("mixed_precision.dtype must be float16 or bfloat16")
    return MixedPrecisionConfig(
        enabled=bool(mp_raw.get("enabled", True)),
        dtype=dtype,
    )


def _parse_detect_amp(train_raw: dict[str, Any]) -> bool:
    """Parse AMP for detection from ``amp``, ``mixed_precision``, or default True."""
    if "amp" in train_raw:
        return bool(train_raw["amp"])
    mp_raw = train_raw.get("mixed_precision")
    if mp_raw is None:
        return True
    if isinstance(mp_raw, bool):
        return mp_raw
    if isinstance(mp_raw, dict):
        return bool(mp_raw.get("enabled", True))
    raise ValueError("train.mixed_precision must be a bool or mapping")


def _parse_grad_clip_config(train_raw: dict[str, Any]) -> GradClipConfig:
    """Parse ``grad_clip`` block or legacy ``grad_clip: float|null``."""
    gc_raw = train_raw.get("grad_clip", 1.0)
    if gc_raw is None:
        return GradClipConfig(enabled=False, max_norm=1.0)
    if isinstance(gc_raw, (int, float)):
        return GradClipConfig(enabled=True, max_norm=float(gc_raw))
    if isinstance(gc_raw, bool):
        return GradClipConfig(enabled=gc_raw, max_norm=1.0)
    if not isinstance(gc_raw, dict):
        raise ValueError("train.grad_clip must be a number, bool, null, or mapping")
    return GradClipConfig(
        enabled=bool(gc_raw.get("enabled", True)),
        max_norm=float(gc_raw.get("max_norm", 1.0)),
    )


def _parse_scheduler_config(sched_raw: dict[str, Any]) -> SchedulerConfig:
    """Parse the ``scheduler`` mapping."""
    if not isinstance(sched_raw, dict):
        raise ValueError("train.scheduler must be a mapping")
    return SchedulerConfig(
        name=str(sched_raw.get("name", "cosine")).lower(),
        warmup_epochs=int(sched_raw.get("warmup_epochs", 0)),
        eta_min=float(sched_raw.get("eta_min", 0.0)),
        step_size=int(sched_raw.get("step_size", 10)),
        gamma=float(sched_raw.get("gamma", 0.1)),
        factor=float(sched_raw.get("factor", 0.1)),
        patience=int(sched_raw.get("patience", 3)),
        monitor=str(sched_raw.get("monitor", "val_loss")),
        mode=str(sched_raw.get("mode", "min")),
    )


def _parse_experiment(exp_raw: dict[str, Any], config_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        name=str(exp_raw.get("name", config_path.stem)),
        output_dir=str(
            exp_raw.get("output_dir", f"models/artifacts/{config_path.stem}")
        ),
        seed=int(exp_raw.get("seed", 42)),
        device=str(exp_raw.get("device", "auto")),
        deterministic=bool(exp_raw.get("deterministic", True)),
    )


def _parse_logging(log_raw: dict[str, Any]) -> LoggingConfig:
    return LoggingConfig(
        log_every_n_steps=int(log_raw.get("log_every_n_steps", 50)),
        save_best_only=bool(log_raw.get("save_best_only", True)),
    )


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------


def load_train_config(path: str | Path) -> TrainConfig:
    """Load a training YAML into ``ClassifyTrainConfig`` or ``DetectTrainConfig``.

    Dispatch is based on ``model.architecture`` (``yolo`` → detect; otherwise
    classify). Unknown YAML keys are rejected before dataset lookup.

    Args:
        path: Path to a ``.yml`` / ``.yaml`` file.

    Returns:
        Parsed and validated config.

    Raises:
        FileNotFoundError: Missing config, dataset root, weights, or recipe.
        ValueError: Invalid or inconsistent configuration values.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with config_path.open() as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Training config root must be a mapping")

    _reject_disabled_mlflow(raw)

    model_raw = _require_mapping(raw, "model")
    architecture = str(model_raw.get("architecture", "resnet")).lower()

    if architecture in _DETECT_ARCHITECTURES:
        _reject_unknown_train_keys(raw, detect=True)
        config = _load_detect_config(raw, config_path, architecture)
        _validate_detect_config(config)
        return config
    if architecture in _CLASSIFY_ARCHITECTURES:
        _reject_unknown_train_keys(raw, detect=False)
        config = _load_classify_config(raw, config_path, architecture)
        _validate_classify_config(config)
        return config

    raise ValueError(
        f"Unsupported architecture '{architecture}'. "
        f"Use one of {sorted(_SUPPORTED_ARCHITECTURES)}."
    )


def _load_classify_config(
    raw: dict[str, Any], config_path: Path, architecture: str
) -> ClassifyTrainConfig:
    exp_raw = _require_mapping(raw, "experiment")
    model_raw = _require_mapping(raw, "model")
    data_raw = _require_mapping(raw, "data")
    train_raw = _require_mapping(raw, "train")
    log_raw = _require_mapping(raw, "logging")
    freeze_raw = model_raw.get("freeze") or {}
    opt_raw = train_raw.get("optimizer") or {}
    sched_raw = train_raw.get("scheduler") or {}
    early_raw = train_raw.get("early_stopping")

    freeze = FreezeConfig(
        backbone=bool(freeze_raw.get("backbone", False)),
        except_last_n=freeze_raw.get("except_last_n"),
        unfreeze_modules=list(freeze_raw.get("unfreeze_modules") or []),
    )
    model = ClassifyModelConfig(
        architecture=architecture,
        variant=str(model_raw.get("variant", "resnet50")),
        num_classes=model_raw.get("num_classes"),
        pretrained=bool(model_raw.get("pretrained", True)),
        weights_path=model_raw.get("weights_path"),
        freeze=freeze,
    )

    name, version, _recipe_path = parse_recipe_pin(
        data_raw.get("transforms"), field="data.transforms"
    )
    transforms_cfg = TransformsConfig(name=name, version=version, recipe=name)

    data = ClassifyDataConfig(
        train_dataset=_parse_dataset_spec(data_raw.get("train_dataset"), "train"),
        val_dataset=_parse_dataset_spec(data_raw.get("val_dataset"), "val"),
        image_size=int(data_raw.get("image_size", 224)),
        num_workers=int(data_raw.get("num_workers", 4)),
        transforms=transforms_cfg,
    )

    early = None
    if early_raw:
        early = EarlyStoppingConfig(
            patience=int(early_raw.get("patience", 10)),
            monitor=str(early_raw.get("monitor", "val_accuracy")),
            mode=str(early_raw.get("mode", "max")),
        )

    train = ClassifyTrainHyperParams(
        epochs=int(train_raw.get("epochs", 20)),
        batch_size=int(train_raw.get("batch_size", 64)),
        optimizer=OptimizerConfig(
            name=str(opt_raw.get("name", "adamw")).lower(),
            lr=float(opt_raw.get("lr", 1e-3)),
            weight_decay=float(opt_raw.get("weight_decay", 1e-2)),
            momentum=float(opt_raw.get("momentum", 0.9)),
        ),
        scheduler=_parse_scheduler_config(sched_raw),
        mixed_precision=_parse_mixed_precision_config(train_raw),
        grad_clip=_parse_grad_clip_config(train_raw),
        loss=str(train_raw.get("loss", "cross_entropy")),
        early_stopping=early,
    )

    return ClassifyTrainConfig(
        experiment=_parse_experiment(exp_raw, config_path),
        model=model,
        data=data,
        train=train,
        logging=_parse_logging(log_raw),
        source_path=config_path.resolve(),
    )


def _load_detect_config(
    raw: dict[str, Any], config_path: Path, architecture: str
) -> DetectTrainConfig:
    exp_raw = _require_mapping(raw, "experiment")
    model_raw = _require_mapping(raw, "model")
    data_raw = _require_mapping(raw, "data")
    train_raw = _require_mapping(raw, "train")
    log_raw = _require_mapping(raw, "logging")

    dataset_id = data_raw.get("dataset_id")
    if dataset_id in (None, ""):
        raise ValueError(
            "YOLO configs require data.dataset_id. Register the YOLO dataset "
            "in Postgres and pin that UUID."
        )

    model = DetectModelConfig(
        architecture=architecture,
        variant=str(model_raw.get("variant", "yolov8n")),
        pretrained=bool(model_raw.get("pretrained", True)),
        weights_path=model_raw.get("weights_path"),
    )
    data = DetectDataConfig(
        dataset_id=str(dataset_id).strip(),
        yolo_data_yaml="",
        image_size=int(data_raw.get("image_size", 640)),
        num_workers=int(data_raw.get("num_workers", 4)),
    )
    train = DetectTrainHyperParams(
        epochs=int(train_raw.get("epochs", 50)),
        batch_size=int(train_raw.get("batch_size", 16)),
        amp=_parse_detect_amp(train_raw),
        yolo_kwargs=dict(train_raw.get("yolo_kwargs") or {}),
    )

    return DetectTrainConfig(
        experiment=_parse_experiment(exp_raw, config_path),
        model=model,
        data=data,
        train=train,
        logging=_parse_logging(log_raw),
        source_path=config_path.resolve(),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_device(device: str) -> None:
    """Validate experiment.device strings."""
    if device in {"auto", "cpu", "cuda"}:
        return
    if device.startswith("cuda:"):
        index = device.split(":", 1)[1]
        if index.isdigit():
            return
    raise ValueError(
        f"Unsupported device '{device}'. Use auto, cpu, cuda, or cuda:<index>."
    )


def _validate_classify_variant(architecture: str, variant: str) -> None:
    if architecture == "resnet":
        if variant not in _RESNET_BUILDERS:
            raise ValueError(
                f"Unknown ResNet variant '{variant}'. "
                f"Choose from {sorted(_RESNET_BUILDERS)}"
            )
        return
    if architecture == "efficientnet":
        if variant not in _EFFICIENTNET_BUILDERS:
            raise ValueError(
                f"Unknown EfficientNet variant '{variant}'. "
                f"Choose from {sorted(_EFFICIENTNET_BUILDERS)}"
            )
        return
    raise ValueError(f"Not a classifier architecture: {architecture}")


def _validate_detect_variant(variant: str) -> None:
    if variant in _YOLO_VARIANTS or variant.endswith(".pt"):
        return
    raise ValueError(
        f"Unknown YOLO variant '{variant}'. "
        f"Choose from {sorted(_YOLO_VARIANTS)} or pass a .pt path."
    )


def _validate_dataset_spec(spec: DatasetSpec, *, role: str) -> DatasetSpec:
    """Materialize and validate one train/val dataset spec."""
    try:
        materialized = materialize_dataset_spec(spec, require_exists=True)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise type(exc)(f"{role} dataset: {exc}") from exc
    name = (materialized.name or "").lower()
    split = materialized.split.lower()
    if name not in _SUPPORTED_DATASET_NAMES:
        raise ValueError(
            f"Unsupported {role} dataset '{materialized.name}'. "
            f"Use one of {sorted(_SUPPORTED_DATASET_NAMES)}."
        )
    if name == "cifar100" and split not in _CIFAR_SPLITS:
        raise ValueError(
            f"cifar100 {role} split must be one of {sorted(_CIFAR_SPLITS)}, "
            f"got '{split}'"
        )
    if name == "tiny_imagenet" and split not in _TINY_SPLITS:
        raise ValueError(
            f"tiny_imagenet {role} split must be one of {sorted(_TINY_SPLITS)}, "
            f"got '{split}'"
        )
    return materialized


def _validate_monitor(value: str, *, field: str) -> None:
    """Validate a metric monitor name used by early stopping / plateau."""
    if value not in _METRIC_KEYS:
        raise ValueError(
            f"{field} must be one of {sorted(_METRIC_KEYS)}, got '{value}'"
        )


def _validate_shared(
    experiment: ExperimentConfig,
    logging: LoggingConfig,
    *,
    weights_path: str | None,
    epochs: int,
    batch_size: int,
    image_size: int,
    num_workers: int,
) -> None:
    _validate_device(experiment.device)
    if weights_path:
        weights = Path(weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"model.weights_path not found: {weights}")
    if epochs <= 0:
        raise ValueError("train.epochs must be > 0")
    if batch_size <= 0:
        raise ValueError("train.batch_size must be > 0")
    if image_size <= 0:
        raise ValueError("data.image_size must be > 0")
    if num_workers < 0:
        raise ValueError("data.num_workers must be >= 0")
    if logging.log_every_n_steps <= 0:
        raise ValueError("logging.log_every_n_steps must be > 0")


def _validate_classify_config(config: ClassifyTrainConfig) -> None:
    """Raise if the classification config is invalid."""
    _validate_classify_variant(config.model.architecture, config.model.variant)
    _validate_shared(
        config.experiment,
        config.logging,
        weights_path=config.model.weights_path,
        epochs=config.train.epochs,
        batch_size=config.train.batch_size,
        image_size=config.data.image_size,
        num_workers=config.data.num_workers,
    )

    if config.model.num_classes is not None and int(config.model.num_classes) <= 0:
        raise ValueError("model.num_classes must be > 0 when set")

    if config.model.freeze.backbone and config.model.freeze.except_last_n is not None:
        raise ValueError("Pass only one of freeze.backbone or freeze.except_last_n")
    if config.model.freeze.except_last_n is not None:
        if not isinstance(config.model.freeze.except_last_n, int):
            raise ValueError("freeze.except_last_n must be an int")
        if config.model.freeze.except_last_n < 0:
            raise ValueError("freeze.except_last_n must be >= 0")

    if config.train.optimizer.lr <= 0:
        raise ValueError("optimizer.lr must be > 0")
    if config.train.optimizer.weight_decay < 0:
        raise ValueError("optimizer.weight_decay must be >= 0")
    if config.train.optimizer.name not in _SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer '{config.train.optimizer.name}'. "
            f"Use one of {sorted(_SUPPORTED_OPTIMIZERS)}."
        )
    if config.train.loss not in _SUPPORTED_LOSSES:
        raise ValueError(
            f"Unsupported loss '{config.train.loss}'. "
            f"Use one of {sorted(_SUPPORTED_LOSSES)}."
        )

    sched = config.train.scheduler
    if sched.name not in _SUPPORTED_SCHEDULERS:
        raise ValueError(
            f"Unsupported scheduler '{sched.name}'. Use cosine, step, plateau, or none."
        )
    if sched.warmup_epochs < 0:
        raise ValueError("scheduler.warmup_epochs must be >= 0")
    if sched.name == "cosine" and sched.warmup_epochs >= config.train.epochs:
        raise ValueError("scheduler.warmup_epochs must be < train.epochs")
    if sched.name == "step" and sched.step_size <= 0:
        raise ValueError("scheduler.step_size must be > 0")
    if sched.name == "plateau":
        _validate_monitor(sched.monitor, field="scheduler.monitor")
        if sched.mode not in _MONITOR_MODES:
            raise ValueError("scheduler.mode must be 'min' or 'max'")
        if sched.patience < 0:
            raise ValueError("scheduler.patience must be >= 0")
        if not (0 < sched.factor <= 1):
            raise ValueError("scheduler.factor must be in (0, 1]")
    if sched.eta_min < 0:
        raise ValueError("scheduler.eta_min must be >= 0")
    if sched.gamma <= 0:
        raise ValueError("scheduler.gamma must be > 0")

    if config.train.grad_clip.max_norm <= 0:
        raise ValueError("grad_clip.max_norm must be > 0")

    if config.train.early_stopping is not None:
        early = config.train.early_stopping
        if early.patience < 0:
            raise ValueError("early_stopping.patience must be >= 0")
        _validate_monitor(early.monitor, field="early_stopping.monitor")
        if early.mode not in _MONITOR_MODES:
            raise ValueError("early_stopping.mode must be 'min' or 'max'")

    if config.data.train_dataset is None or config.data.val_dataset is None:
        raise ValueError(
            "Classification configs require data.train_dataset and data.val_dataset"
        )
    config.data.train_dataset = _validate_dataset_spec(
        config.data.train_dataset, role="train"
    )
    config.data.val_dataset = _validate_dataset_spec(
        config.data.val_dataset, role="val"
    )

    _name, _version, recipe_path = parse_recipe_pin(
        {
            "name": config.data.transforms.name,
            "version": config.data.transforms.version,
        },
        field="data.transforms",
    )
    config.data.transforms.recipe = str(recipe_path)
    load_transform_recipe(
        recipe_path,
        image_size=config.data.image_size,
    )


def _validate_detect_config(config: DetectTrainConfig) -> None:
    """Raise if the detection config is invalid."""
    _validate_detect_variant(config.model.variant)
    _validate_shared(
        config.experiment,
        config.logging,
        weights_path=config.model.weights_path,
        epochs=config.train.epochs,
        batch_size=config.train.batch_size,
        image_size=config.data.image_size,
        num_workers=config.data.num_workers,
    )

    resolved = materialize_dataset_spec(
        DatasetSpec(dataset_id=config.data.dataset_id, split="train"),
        require_exists=True,
    )
    if (resolved.name or "").lower() != "yolo":
        raise ValueError(
            f"YOLO train dataset_id must resolve to format=yolo, got {resolved.name!r}"
        )
    root = Path(resolved.root or "")
    yaml_path = root if root.suffix.lower() in {".yml", ".yaml"} else root / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"YOLO data YAML not found under catalog root {resolved.root}: {yaml_path}"
        )
    config.data.dataset_id = resolved.dataset_id or config.data.dataset_id
    config.data.dataset_root = resolved.root
    config.data.yolo_data_yaml = str(yaml_path.resolve())
