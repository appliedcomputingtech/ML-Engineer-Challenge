"""Export and quantize ResNet / EfficientNet classifiers."""

from __future__ import annotations

from pathlib import Path

import torch

from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.optimization.benchmark import engine_file_metrics, onnx_file_metrics
from models.optimization.config import ClassifyOptimizeConfig
from models.optimization.formats import (
    ENGINE_FORMATS,
    ENGINE_FP16,
    ENGINE_INT8,
    ONNX,
    ONNX_FP32,
    ONNX_INT8,
    ExportResult,
)
from models.optimization.onnx_export import export_classifier_onnx
from models.optimization.ort_quantize import (
    build_calibration_loader,
    quantize_onnx_static,
)
from models.optimization.tensorrt_utils import (
    attempt_engines,
    build_engine_with_trtexec,
)


def load_classifier(config: ClassifyOptimizeConfig, device: torch.device):
    """Load a classifier checkpoint, or ImageNet pretrained when unset.

    When ``config.model.weights_path`` is ``None``, builds the architecture with
    torchvision ImageNet weights and a fresh head of size ``num_classes``.
    """
    weights_path = config.model.weights_path
    common = {
        "variant": config.model.variant,
        "num_classes": int(config.model.num_classes),
        "pretrained": weights_path is None,
        "weights_path": weights_path,
        "device": device,
    }
    if config.model.architecture == "resnet":
        return ResNetModel(**common)
    if config.model.architecture == "efficientnet":
        return EfficientNetModel(**common)
    raise ValueError(f"Not a classifier architecture: {config.model.architecture}")


def _resolve_int8_engine_inputs(
    *,
    formats: set[str],
    onnx_path: Path,
    int8_path: Path,
    calib_cache: Path,
    config: ClassifyOptimizeConfig,
) -> tuple[Path, Path | None]:
    """Choose ONNX source + optional TRT calib cache for ``engine_int8``.

    Preference order:
    1. QDQ ``model_int8.onnx`` (from ORT static quant / calibration dataset)
    2. FP32 ONNX + existing ``calib.cache``
    3. Otherwise raise with a clear skip reason
    """
    if int8_path.exists():
        return int8_path, None
    if calib_cache.exists():
        return onnx_path, calib_cache
    # Ensure calibration data was configured when int8 engine is requested.
    if config.calibration.dataset is None and ONNX_INT8 not in formats:
        raise RuntimeError(
            "Classifier engine_int8 needs either onnx_int8 in export.formats "
            "(preferred: ORT QDQ from calibration.dataset) or a precomputed "
            f"TensorRT cache at {calib_cache}."
        )
    raise RuntimeError(
        "Classifier engine_int8 has no INT8 ONNX and no calib.cache. "
        "Include onnx_int8 in export.formats so calibration.dataset can produce "
        f"model_int8.onnx, or place a TensorRT cache at {calib_cache}."
    )


def export_classifier(config: ClassifyOptimizeConfig) -> ExportResult:
    """Run classifier ONNX / INT8 / optional TensorRT builds.

    Engine formats are skipped (not fatal) when CUDA/``trtexec`` is missing.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(config, device)
    model.eval()

    export_dir = Path(config.experiment.output_dir) / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    formats = set(config.export.formats)
    artifacts: dict[str, str | None] = {}
    skipped: dict[str, str] = {}
    metrics: dict = {"files": {}}

    onnx_path = export_dir / "model.onnx"
    int8_path = export_dir / "model_int8.onnx"
    engine_fp16 = export_dir / "model_fp16.engine"
    engine_int8 = export_dir / "model_int8.engine"
    calib_cache = export_dir / "calib.cache"

    # If engine_int8 is requested without onnx_int8, still run ORT quantize when
    # calibration data is present so TRT can consume the QDQ ONNX.
    need_ort_int8 = ONNX_INT8 in formats or (
        ENGINE_INT8 in formats and config.calibration.dataset is not None
    )

    needs_onnx = bool({ONNX, ONNX_INT8} & formats or formats & ENGINE_FORMATS)
    if needs_onnx:
        export_classifier_onnx(
            model,
            onnx_path,
            image_size=config.export.image_size,
            batch_size=config.export.batch_size,
            opset=config.export.opset,
            device=device,
        )
        artifacts[ONNX_FP32] = str(onnx_path)
        metrics["files"]["model.onnx"] = onnx_file_metrics(
            onnx_path,
            image_size=config.export.image_size,
            batch_size=config.export.batch_size,
        )

    if need_ort_int8:
        loader = build_calibration_loader(config)
        quantize_onnx_static(
            onnx_path,
            int8_path,
            loader,
            max_batches=config.calibration.max_batches,
        )
        if ONNX_INT8 in formats:
            artifacts[ONNX_INT8] = str(int8_path)
            metrics["files"]["model_int8.onnx"] = onnx_file_metrics(
                int8_path,
                image_size=config.export.image_size,
                batch_size=config.export.batch_size,
            )

    def build_fp16() -> Path:
        status_path = build_engine_with_trtexec(
            onnx_path,
            engine_fp16,
            fp16=True,
            int8=False,
            workspace_gb=config.tensorrt.workspace_gb,
        )
        path = Path(status_path["engine_path"])
        metrics["files"]["model_fp16.engine"] = engine_file_metrics(path)
        return path

    def build_int8() -> Path:
        source, cache = _resolve_int8_engine_inputs(
            formats=formats,
            onnx_path=onnx_path,
            int8_path=int8_path,
            calib_cache=calib_cache,
            config=config,
        )
        status_path = build_engine_with_trtexec(
            source,
            engine_int8,
            fp16=True,
            int8=True,
            workspace_gb=config.tensorrt.workspace_gb,
            calib_cache=cache,
        )
        path = Path(status_path["engine_path"])
        metrics["files"]["model_int8.engine"] = engine_file_metrics(path)
        return path

    engine_artifacts, engine_skipped, trt_meta = attempt_engines(
        formats,
        build_fp16=build_fp16 if ENGINE_FP16 in formats else None,
        build_int8=build_int8 if ENGINE_INT8 in formats else None,
        require_trtexec=True,
    )
    artifacts.update(engine_artifacts)
    skipped.update(engine_skipped)

    return ExportResult(
        artifacts=artifacts,
        skipped=skipped,
        metrics=metrics,
        tensorrt=trt_meta,
        source_checkpoint=(
            config.model.weights_path or f"pretrained:{config.model.variant}"
        ),
        model_type=config.model.architecture,
        image_size=config.export.image_size,
        batch_size=config.export.batch_size,
        export_dir=str(export_dir),
    )
