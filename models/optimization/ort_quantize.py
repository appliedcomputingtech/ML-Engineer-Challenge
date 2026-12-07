"""ONNX Runtime static INT8 quantization for classifiers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.data.datasets import build_dataset
from models.data.transforms import load_transform_recipe
from models.optimization.config import ClassifyOptimizeConfig


class OrtCalibrationReader:
    """ONNX Runtime calibration data reader over a PyTorch loader."""

    def __init__(
        self,
        loader: DataLoader,
        input_name: str,
        max_batches: int,
    ):
        """Store loader settings for sequential calibration reads."""
        self.loader = loader
        self.input_name = input_name
        self.max_batches = max_batches
        self._iter: Iterator[Any] | None = None
        self._count = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration batch or ``None`` when finished."""
        if self._iter is None:
            self._iter = iter(self.loader)
            self._count = 0
        if self._count >= self.max_batches:
            return None
        try:
            images, _targets = next(self._iter)
        except StopIteration:
            return None
        self._count += 1
        array = images.detach().cpu().numpy().astype(np.float32)
        return {self.input_name: array}


def build_calibration_loader(config: ClassifyOptimizeConfig) -> DataLoader:
    """Build a val-style DataLoader for classifier int8 calibration.

    Batch size matches ``export.batch_size`` so calibration feeds match the
    static ONNX graph.
    """
    spec = config.calibration.dataset
    if spec is None:
        raise ValueError("calibration.dataset is required for classifier int8")

    transforms = load_transform_recipe(
        config.calibration.transforms_recipe,
        image_size=config.export.image_size,
    )
    dataset = build_dataset(
        name=spec.name,
        split=spec.split,
        root=spec.root,
        transform=transforms.val,
    )
    return DataLoader(
        dataset,
        batch_size=config.export.batch_size,
        shuffle=False,
        num_workers=config.calibration.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def quantize_onnx_static(
    fp32_onnx: Path,
    int8_onnx: Path,
    loader: DataLoader,
    *,
    max_batches: int,
) -> Path:
    """Static INT8 quantization with ONNX Runtime."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.calibrate import CalibrationDataReader
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        """Adapter around ``OrtCalibrationReader``."""

        def __init__(self) -> None:
            self._inner = OrtCalibrationReader(
                loader=loader,
                input_name="input",
                max_batches=max_batches,
            )

        def get_next(self) -> dict[str, np.ndarray] | None:
            return self._inner.get_next()

    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    preprocessed = fp32_onnx.with_name(fp32_onnx.stem + "_preprocessed.onnx")
    quant_pre_process(
        input_model_path=str(fp32_onnx),
        output_model_path=str(preprocessed),
    )
    try:
        quantize_static(
            model_input=str(preprocessed),
            model_output=str(int8_onnx),
            calibration_data_reader=Reader(),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
    finally:
        if preprocessed.exists() and preprocessed != fp32_onnx:
            preprocessed.unlink(missing_ok=True)
    return int8_onnx
