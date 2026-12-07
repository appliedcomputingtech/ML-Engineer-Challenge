"""Classifier ONNX export helpers."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from models.optimization.formats import file_size_mb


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
    torch.onnx.export(
        backbone,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
    )
    return onnx_path


def benchmark_onnx_cpu(
    onnx_path: Path,
    *,
    image_size: int,
    batch_size: int,
    runs: int = 20,
) -> float:
    """Return median CPU ORT latency in milliseconds."""
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    feed = {
        "input": np.random.randn(batch_size, 3, image_size, image_size).astype(
            np.float32
        )
    }
    for _ in range(5):
        session.run(None, feed)
    times: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def onnx_file_metrics(
    path: Path, *, image_size: int, batch_size: int, benchmark: bool = True
) -> dict[str, float]:
    """Size (+ optional CPU latency) metrics for an ONNX file."""
    metrics: dict[str, float] = {"size_mb": file_size_mb(path)}
    if benchmark:
        metrics["latency_ms_cpu"] = benchmark_onnx_cpu(
            path, image_size=image_size, batch_size=batch_size
        )
    return metrics
