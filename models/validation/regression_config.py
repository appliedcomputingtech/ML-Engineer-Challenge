"""Load performance-regression YAML configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from models.architectures.efficientnet import _EFFICIENTNET_BUILDERS
from models.architectures.resnet import _RESNET_BUILDERS
from models.architectures.yolo import _YOLO_VARIANTS
from models.data.resolve import materialize_dataset_spec
from models.data.transforms import resolve_recipe_path
from models.training.config import _reject_disabled_mlflow
from models.validation.ab_config import ABModelSide, _parse_side, _side_with_shared_name
from models.validation.config import (
    ValidateEvalConfig,
    _int_with_default,
    _parse_dataset_spec,
)
from models.validation.regression import RegressionBudgets

_CLASSIFY = frozenset({"resnet", "efficientnet"})
_DETECT = frozenset({"yolo"})


@dataclass
class RegressionExperimentConfig:
    """Run identity and output location."""

    name: str
    output_dir: str
    device: str = "auto"


@dataclass
class RegressionConfig:
    """Parsed regression job configuration."""

    experiment: RegressionExperimentConfig
    architecture: str
    variant: str
    num_classes: int | None
    baseline: ABModelSide
    candidate: ABModelSide
    eval: ValidateEvalConfig
    budgets: RegressionBudgets = field(default_factory=RegressionBudgets)
    source_path: Path | None = None

    @property
    def is_detection(self) -> bool:
        """True when architecture is YOLO / detection."""
        return self.architecture in _DETECT


def _require_mapping(raw: Any, label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a mapping")
    return raw


def _parse_budgets(raw: Any) -> RegressionBudgets:
    if raw is None:
        return RegressionBudgets()
    data = _require_mapping(raw, "budgets")

    def _opt(key: str) -> float | None:
        if key not in data or data[key] is None:
            return None
        value = float(data[key])
        if value < 0:
            raise ValueError(f"budgets.{key} must be >= 0")
        return value

    return RegressionBudgets(
        max_top1_drop=_opt("max_top1_drop"),
        max_macro_f1_drop=_opt("max_macro_f1_drop"),
        max_map50_95_drop=_opt("max_map50_95_drop"),
        max_ece_increase=_opt("max_ece_increase"),
        max_latency_ratio=_opt("max_latency_ratio"),
        max_size_mb_increase=_opt("max_size_mb_increase"),
    )


def _parse_eval(raw: Any, *, detection: bool) -> ValidateEvalConfig:
    data = _require_mapping(raw, "eval")
    if detection:
        yolo_yaml = data.get("yolo_data_yaml")
        if not yolo_yaml:
            raise ValueError("Detection regression requires eval.yolo_data_yaml")
        default_ds = {"name": "image_folder", "root": ".", "split": "val"}
        dataset = materialize_dataset_spec(
            _parse_dataset_spec(data.get("dataset") or default_ds, "eval"),
            require_exists=False,
        )
        max_batches = data.get("max_batches")
        return ValidateEvalConfig(
            dataset=dataset,
            transforms_recipe=str(data.get("transforms_recipe") or "imagenet_classify"),
            image_size=int(data.get("image_size") or 640),
            batch_size=int(data.get("batch_size") or 16),
            num_workers=_int_with_default(data.get("num_workers"), 4),
            max_batches=int(max_batches) if max_batches is not None else None,
            yolo_data_yaml=str(yolo_yaml),
        )
    dataset = materialize_dataset_spec(_parse_dataset_spec(data.get("dataset"), "eval"))
    recipe = str(data.get("transforms_recipe") or "imagenet_classify")
    resolve_recipe_path(recipe)
    return ValidateEvalConfig(
        dataset=dataset,
        transforms_recipe=recipe,
        image_size=int(data.get("image_size") or 224),
        batch_size=int(data.get("batch_size") or 64),
        num_workers=_int_with_default(data.get("num_workers"), 4),
        max_batches=(
            int(data["max_batches"]) if data.get("max_batches") is not None else None
        ),
        yolo_data_yaml=None,
    )


def load_regression_config(path: str | Path) -> RegressionConfig:
    """Load a regression YAML."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    data = _require_mapping(raw, "regression config")
    _reject_disabled_mlflow(data)

    exp_raw = _require_mapping(data.get("experiment"), "experiment")
    experiment = RegressionExperimentConfig(
        name=str(exp_raw.get("name") or path.stem),
        output_dir=str(exp_raw.get("output_dir") or f"models/artifacts/{path.stem}"),
        device=str(exp_raw.get("device") or "auto"),
    )

    model_raw = _require_mapping(data.get("model"), "model")
    architecture = str(model_raw.get("architecture") or "").strip().lower()
    variant = str(model_raw.get("variant") or "").strip()
    if architecture in _CLASSIFY:
        if architecture == "resnet":
            builders = _RESNET_BUILDERS
        else:
            builders = _EFFICIENTNET_BUILDERS
        if variant not in builders:
            raise ValueError(f"Unsupported {architecture} variant {variant!r}")
    elif architecture in _DETECT:
        if variant not in _YOLO_VARIANTS:
            raise ValueError(f"Unsupported yolo variant {variant!r}")
    else:
        raise ValueError(f"Unsupported model.architecture {architecture!r}")

    num_classes = model_raw.get("num_classes")
    if architecture in _CLASSIFY and num_classes is None:
        raise ValueError("Classification regression requires model.num_classes")
    shared_name = str(model_raw.get("mlflow_model_name") or "").strip() or None

    baseline_raw = data.get("baseline") or {}
    candidate_raw = data.get("candidate") or {}
    if not isinstance(baseline_raw, dict):
        raise ValueError("baseline must be a mapping")
    if not isinstance(candidate_raw, dict):
        raise ValueError("candidate must be a mapping")

    if shared_name:
        baseline_raw = _side_with_shared_name(
            baseline_raw, shared_name=shared_name, default_alias="production_ready"
        )
        candidate_raw = _side_with_shared_name(
            candidate_raw, shared_name=shared_name, default_alias="challenger"
        )

    baseline = _parse_side(baseline_raw, "baseline")
    candidate = _parse_side(candidate_raw, "candidate")
    detection = architecture in _DETECT
    eval_cfg = _parse_eval(data.get("eval"), detection=detection)
    budgets = _parse_budgets(data.get("budgets"))

    return RegressionConfig(
        experiment=experiment,
        architecture=architecture,
        variant=variant,
        num_classes=int(num_classes) if num_classes is not None else None,
        baseline=baseline,
        candidate=candidate,
        eval=eval_cfg,
        budgets=budgets,
        source_path=path,
    )
