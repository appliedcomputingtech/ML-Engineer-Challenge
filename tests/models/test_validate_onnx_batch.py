"""ONNX validate must tolerate static-batch graphs vs larger DataLoader batches."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from models.architectures.efficientnet import EfficientNetModel
from models.optimization.onnx_export import export_classifier_onnx
from models.validation.classify_eval import _run_onnx_batch, collect_onnx_logits


def _loader(n: int, batch_size: int, image_size: int = 32) -> DataLoader:
    images = torch.randn(n, 3, image_size, image_size)
    labels = torch.randint(0, 5, (n,))
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size)


def test_collect_onnx_logits_handles_static_batch_mismatch(tmp_path: Path):
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        device=torch.device("cpu"),
    )
    # Export with the torch.export-based path and no dynamic_shapes so batch=1
    # is static (avoids the deprecated TorchScript exporter).
    onnx_path = tmp_path / "static.onnx"
    model.eval()
    backbone = model.backbone if hasattr(model, "backbone") else model
    backbone.eval()
    dummy = torch.randn(1, 3, 32, 32)
    torch.onnx.export(
        backbone,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
    )

    y_true, logits = collect_onnx_logits(onnx_path, _loader(n=5, batch_size=3))
    assert y_true.shape == (5,)
    assert logits.shape == (5, 5)


def test_export_classifier_onnx_uses_dynamic_batch(tmp_path: Path):
    model = EfficientNetModel(
        variant="efficientnet_b0",
        num_classes=5,
        pretrained=False,
        device=torch.device("cpu"),
    )
    onnx_path = tmp_path / "dynamic.onnx"
    export_classifier_onnx(
        model,
        onnx_path,
        image_size=32,
        batch_size=1,
        opset=18,
        device=torch.device("cpu"),
    )

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    dim0 = session.get_inputs()[0].shape[0]
    assert not (isinstance(dim0, int) and dim0 > 0)

    y_true, logits = collect_onnx_logits(onnx_path, _loader(n=5, batch_size=3))
    assert y_true.shape == (5,)
    assert logits.shape == (5, 5)


def test_run_onnx_batch_helper_pads_and_truncates():
    session = MagicMock()
    session.run.side_effect = lambda _outs, feed: [
        np.arange(feed["input"].shape[0] * 2, dtype=np.float32).reshape(
            feed["input"].shape[0], 2
        )
    ]
    images = np.ones((3, 3, 4, 4), dtype=np.float32)
    out = _run_onnx_batch(session, "input", images, static_batch=2)
    assert out.shape == (3, 2)
    assert session.run.call_count == 2
