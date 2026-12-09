"""Detection inference for the validate release gate (Ultralytics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.architectures.yolo import YoloModel
from models.training.yolo_trainer import resolve_yolo_device
from models.validation.config import DetectValidateConfig
from models.validation.metrics import (
    MAP50,
    MAP50_95,
    MIN_PER_CLASS_AP50,
    PRECISION,
    RECALL,
)


def _metric_from_results(results: Any, *names: str) -> float | None:
    box = getattr(results, "box", None)
    if box is None:
        return None
    for name in names:
        value = getattr(box, name, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def evaluate_detector(
    config: DetectValidateConfig,
    weights_path: str | Path,
) -> dict[str, Any]:
    """Run Ultralytics ``val`` for a ``.pt`` / ``.onnx`` weights path."""
    if not config.eval.yolo_data_yaml:
        raise ValueError("eval.yolo_data_yaml is required for detection validate")
    device = resolve_yolo_device(config.experiment.device)
    model = YoloModel(
        variant=config.model.variant,
        weights_path=str(weights_path),
        device=device,
    )
    results = model.val(
        data=str(Path(config.eval.yolo_data_yaml).resolve()),
        imgsz=config.eval.image_size,
        batch=config.eval.batch_size,
        device=device,
        workers=config.eval.num_workers,
        split="val",
        verbose=False,
    )
    map50 = _metric_from_results(results, "map50", "map_50")
    map50_95 = _metric_from_results(results, "map", "map50_95")
    precision = _metric_from_results(results, "mp", "precision")
    recall = _metric_from_results(results, "mr", "recall")

    ap_per_class: list[float] = []
    box = getattr(results, "box", None)
    if box is not None and getattr(box, "ap50", None) is not None:
        try:
            ap_per_class = [float(x) for x in list(box.ap50)]
        except (TypeError, ValueError):
            ap_per_class = []

    min_ap = float(min(ap_per_class)) if ap_per_class else None
    payload: dict[str, Any] = {
        MAP50: map50 if map50 is not None else 0.0,
        MAP50_95: map50_95 if map50_95 is not None else 0.0,
        PRECISION: precision if precision is not None else 0.0,
        RECALL: recall if recall is not None else 0.0,
        "map_per_class": ap_per_class,
        "score_histogram": {
            "n_bins": 0,
            "bin_edges": [],
            "counts": [],
            "n_samples": 0,
            "note": "Detection validate stores Ultralytics scalars; "
            "classification-style score histograms come from classify eval.",
        },
    }
    if min_ap is not None:
        payload[MIN_PER_CLASS_AP50] = min_ap
    return payload


def evaluate_pytorch_detector(
    config: DetectValidateConfig,
    weights_path: str | Path,
) -> dict[str, Any]:
    """Score a PyTorch YOLO checkpoint (alias of ``evaluate_detector``)."""
    return evaluate_detector(config, weights_path)


def evaluate_onnx_detector(
    config: DetectValidateConfig,
    onnx_path: str | Path,
) -> dict[str, Any]:
    """Score an ONNX YOLO export via Ultralytics ``val``."""
    return evaluate_detector(config, onnx_path)
