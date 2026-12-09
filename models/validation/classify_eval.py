"""Classification inference for the validate release gate (PyTorch + ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.data.datasets import build_dataset
from models.data.transforms import load_transform_recipe
from models.validation.config import ClassifyValidateConfig, ValidateEvalConfig
from models.validation.metrics import compute_classification_metrics


def resolve_device(device: str) -> torch.device:
    """Map config device strings to a ``torch.device``."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def build_eval_loader(eval_cfg: ValidateEvalConfig) -> DataLoader:
    """Build a locked eval DataLoader (val transforms, no shuffle)."""
    transforms = load_transform_recipe(
        eval_cfg.transforms_recipe,
        image_size=eval_cfg.image_size,
    )
    dataset = build_dataset(
        name=eval_cfg.dataset.name,
        split=eval_cfg.dataset.split,
        root=eval_cfg.dataset.root,
        transform=transforms.val,
    )
    return DataLoader(
        dataset,
        batch_size=eval_cfg.batch_size,
        shuffle=False,
        num_workers=eval_cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def load_classifier_from_checkpoint(
    *,
    architecture: str,
    variant: str,
    num_classes: int,
    weights_path: str | Path,
    device: torch.device,
) -> torch.nn.Module:
    """Construct ResNet/EfficientNet and load ``weights_path``."""
    common = {
        "variant": variant,
        "num_classes": int(num_classes),
        "pretrained": False,
        "weights_path": str(weights_path),
        "device": device,
    }
    if architecture == "resnet":
        return ResNetModel(**common)
    if architecture == "efficientnet":
        return EfficientNetModel(**common)
    raise ValueError(f"Not a classifier architecture: {architecture}")


@torch.inference_mode()
def collect_pytorch_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``model`` over ``loader``; return ``(y_true, logits)``."""
    model.eval()
    labels: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        out = model(images)
        logits_list.append(out.detach().cpu().numpy())
        labels.append(targets.detach().cpu().numpy())
    if not labels:
        raise RuntimeError("Eval loader produced no batches")
    return np.concatenate(labels), np.concatenate(logits_list)


def _static_onnx_batch_size(session: Any) -> int | None:
    """Return a fixed batch dim when the ONNX graph is not dynamic, else None."""
    shape = list(session.get_inputs()[0].shape)
    if not shape:
        return None
    dim0 = shape[0]
    if isinstance(dim0, int) and dim0 > 0:
        return int(dim0)
    return None


def _run_onnx_batch(
    session: Any,
    input_name: str,
    images: np.ndarray,
    *,
    static_batch: int | None,
) -> np.ndarray:
    """Run one loader batch through ORT, chunking/padding for static graphs."""
    if static_batch is None:
        outputs = session.run(None, {input_name: images})
        return np.asarray(outputs[0], dtype=np.float64)

    n = int(images.shape[0])
    chunks: list[np.ndarray] = []
    for start in range(0, n, static_batch):
        piece = images[start : start + static_batch]
        valid = int(piece.shape[0])
        if valid < static_batch:
            pad = np.zeros(
                (static_batch - valid, *piece.shape[1:]),
                dtype=piece.dtype,
            )
            piece = np.concatenate([piece, pad], axis=0)
        outputs = session.run(None, {input_name: piece})
        logits = np.asarray(outputs[0], dtype=np.float64)
        chunks.append(logits[:valid])
    return np.concatenate(chunks, axis=0)


def collect_onnx_logits(
    onnx_path: Path,
    loader: DataLoader,
    *,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run an ONNX classifier with ORT CPU; return ``(y_true, logits)``.

    Handles graphs exported with a fixed batch (no ``dynamic_axes``) by
    chunking/padding each DataLoader batch to the model's batch dimension.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    static_batch = _static_onnx_batch_size(session)
    labels: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        array = images.detach().cpu().numpy().astype(np.float32)
        logits_list.append(
            _run_onnx_batch(
                session,
                input_name,
                array,
                static_batch=static_batch,
            )
        )
        labels.append(targets.detach().cpu().numpy())
    if not labels:
        raise RuntimeError("Eval loader produced no batches")
    return np.concatenate(labels), np.concatenate(logits_list)


def evaluate_pytorch_classifier(
    config: ClassifyValidateConfig,
    weights_path: str | Path,
    *,
    loader: DataLoader | None = None,
) -> dict[str, Any]:
    """Score a PyTorch checkpoint on the locked eval set."""
    device = resolve_device(config.experiment.device)
    model = load_classifier_from_checkpoint(
        architecture=config.model.architecture,
        variant=config.model.variant,
        num_classes=int(config.model.num_classes),
        weights_path=weights_path,
        device=device,
    )
    eval_loader = loader or build_eval_loader(config.eval)
    y_true, logits = collect_pytorch_logits(
        model,
        eval_loader,
        device,
        max_batches=config.eval.max_batches,
    )
    return compute_classification_metrics(y_true, logits)


def evaluate_onnx_classifier(
    config: ClassifyValidateConfig,
    onnx_path: str | Path,
    *,
    loader: DataLoader | None = None,
) -> dict[str, Any]:
    """Score an ONNX export on the locked eval set."""
    eval_loader = loader or build_eval_loader(config.eval)
    y_true, logits = collect_onnx_logits(
        Path(onnx_path),
        eval_loader,
        max_batches=config.eval.max_batches,
    )
    return compute_classification_metrics(y_true, logits)
