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
from models.data.datasets import resolve_dataset_root
from models.data.transforms import load_transform_recipe, resolve_recipe_path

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


@dataclass
class MlflowJobConfig:
    """Per-job MLflow tracking toggle.

    Connection settings live in ``configs/mlflow.yml``.
    """

    enabled: bool = True


def _parse_mlflow_job(raw: dict[str, Any]) -> MlflowJobConfig:
    """Parse optional top-level ``mlflow:`` mapping from a train YAML."""
    section = raw.get("mlflow") or {}
    if section in (None, ""):
        return MlflowJobConfig()
    if not isinstance(section, dict):
        raise ValueError("mlflow must be a mapping")
    return MlflowJobConfig(enabled=bool(section.get("enabled", True)))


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
class DatasetSpec:
    """One train or val dataset specification."""

    name: str
    root: str | None = None
    split: str = "train"


@dataclass
class TransformsConfig:
    """Albumentations recipe reference for classification training."""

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
    mlflow: MlflowJobConfig = field(default_factory=MlflowJobConfig)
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
    """Detection data via Ultralytics data YAML."""

    yolo_data_yaml: str
    image_size: int = 640
    num_workers: int = 4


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
        default_factory=lambda: DetectDataConfig(yolo_data_yaml="")
    )
    train: DetectTrainHyperParams = field(default_factory=DetectTrainHyperParams)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    mlflow: MlflowJobConfig = field(default_factory=MlflowJobConfig)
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
    if not isinstance(raw, dict):
        raise ValueError("train_dataset/val_dataset must be a mapping")
    if "name" not in raw:
        raise ValueError("Dataset spec requires 'name'")
    return DatasetSpec(
        name=str(raw["name"]),
        root=raw.get("root"),
        split=str(raw.get("split", default_split)),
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
    classify). Existing YAML layouts are unchanged.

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

    model_raw = _require_mapping(raw, "model")
    architecture = str(model_raw.get("architecture", "resnet")).lower()

    if architecture in _DETECT_ARCHITECTURES:
        config = _load_detect_config(raw, config_path, architecture)
        _validate_detect_config(config)
        return config
    if architecture in _CLASSIFY_ARCHITECTURES:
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

    transforms_raw = data_raw.get("transforms") or {}
    if isinstance(transforms_raw, str):
        transforms_cfg = TransformsConfig(recipe=transforms_raw)
    elif isinstance(transforms_raw, dict):
        transforms_cfg = TransformsConfig(
            recipe=str(transforms_raw.get("recipe", "imagenet_classify"))
        )
    else:
        raise ValueError("data.transforms must be a recipe name string or mapping")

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
        mlflow=_parse_mlflow_job(raw),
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

    yolo_data_yaml = data_raw.get("yolo_data_yaml")
    if not yolo_data_yaml:
        raise ValueError(
            "YOLO configs require data.yolo_data_yaml "
            "(Ultralytics YAML defining train/val paths)."
        )

    model = DetectModelConfig(
        architecture=architecture,
        variant=str(model_raw.get("variant", "yolov8n")),
        pretrained=bool(model_raw.get("pretrained", True)),
        weights_path=model_raw.get("weights_path"),
    )
    data = DetectDataConfig(
        yolo_data_yaml=str(yolo_data_yaml),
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
        mlflow=_parse_mlflow_job(raw),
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


def _validate_dataset_spec(spec: DatasetSpec, *, role: str) -> None:
    """Validate one train/val dataset spec and that its root exists."""
    name = spec.name.lower()
    split = spec.split.lower()
    if name not in _SUPPORTED_DATASET_NAMES:
        raise ValueError(
            f"Unsupported {role} dataset '{spec.name}'. "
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
    resolve_dataset_root(name, spec.root)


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
    _validate_dataset_spec(config.data.train_dataset, role="train")
    _validate_dataset_spec(config.data.val_dataset, role="val")

    resolve_recipe_path(config.data.transforms.recipe)
    load_transform_recipe(
        config.data.transforms.recipe,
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

    yaml_path = Path(config.data.yolo_data_yaml)
    if not yaml_path.exists():
        raise FileNotFoundError(f"YOLO data YAML not found: {yaml_path}")
