"""Classifier ONNX export helpers."""

from __future__ import annotations

from pathlib import Path

import torch

# Re-export timing helpers so existing imports keep working.
from models.optimization.benchmark import (  # noqa: F401
    benchmark_onnx_cpu,
    onnx_file_metrics,
)


def export_classifier_onnx(
    model: torch.nn.Module,
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    opset: int,
    device: torch.device,
) -> Path:
    """Export a classifier backbone to ONNX."""
    model.eval()
    backbone = model.backbone if hasattr(model, "backbone") else model
    backbone = backbone.to(device)
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Use the torch.export-based ONNX exporter (default since PyTorch 2.9).
    # Prefer opset >= 18 (config default) to avoid version-conversion fallbacks.
    # Dynamic batch so validate/calibrate loaders need not match export batch_size.
    batch_dim = torch.export.Dim("batch", min=1)
    torch.onnx.export(
        backbone,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        dynamic_shapes=({0: batch_dim},),
    )
    return onnx_path
