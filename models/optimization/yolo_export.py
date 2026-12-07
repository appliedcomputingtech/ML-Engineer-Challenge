"""Export and quantize YOLO models via Ultralytics."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from models.architectures.yolo import YoloModel
from models.optimization.benchmark import engine_file_metrics, onnx_file_metrics
from models.optimization.config import DetectOptimizeConfig
from models.optimization.formats import (
    ENGINE_FP16,
    ENGINE_INT8,
    ONNX,
    ONNX_FP32,
    ONNX_INT8,
    ExportResult,
)
from models.optimization.tensorrt_utils import attempt_engines


def _copy_if_needed(src: Path, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def _filter_export_matches(
    matches: list[Path],
    *,
    name_includes: str | None,
    name_excludes: tuple[str, ...],
) -> list[Path]:
    """Filter candidate export files by basename substrings."""
    filtered: list[Path] = []
    for path in matches:
        name = path.name.lower()
        if name_includes is not None and name_includes.lower() not in name:
            continue
        if any(token.lower() in name for token in name_excludes):
            continue
        filtered.append(path)
    return filtered


def resolve_export_path(
    result: Any,
    fallback_dirs: Path | list[Path],
    suffixes: tuple[str, ...],
    *,
    name_includes: str | None = None,
    name_excludes: tuple[str, ...] = (),
) -> Path:
    """Normalize Ultralytics export return value to an existing path.

    When Ultralytics returns a missing/relative path, search ``fallback_dirs``
    for matching suffixes. Use ``name_includes`` / ``name_excludes`` so FP32
    ONNX does not pick up ``*int8*.onnx`` left in the working directory.
    """
    dirs = (
        [fallback_dirs] if isinstance(fallback_dirs, Path) else list(fallback_dirs)
    )
    candidates: list[Path] = []
    if isinstance(result, (str, Path)):
        candidates.append(Path(result))
    elif isinstance(result, list):
        candidates.extend(Path(item) for item in result)

    for path in candidates:
        if not path.exists():
            continue
        matched = _filter_export_matches(
            [path],
            name_includes=name_includes,
            name_excludes=name_excludes,
        )
        if matched:
            return matched[0]

    for directory in dirs:
        for suffix in suffixes:
            matches = _filter_export_matches(
                sorted(directory.glob(f"*{suffix}")),
                name_includes=name_includes,
                name_excludes=name_excludes,
            )
            if matches:
                # Prefer newest mtime when several exports share a directory.
                return max(matches, key=lambda path: path.stat().st_mtime)

    searched = ", ".join(str(path) for path in dirs) or "(none)"
    raise FileNotFoundError(
        f"Ultralytics export finished but no file with suffixes {suffixes} "
        f"was found under {searched}"
    )


def export_yolo(config: DetectOptimizeConfig) -> ExportResult:
    """Export YOLO to ONNX / INT8 ONNX / TensorRT engines.

    Engine formats are skipped when CUDA/TensorRT tooling is unavailable.
    """
    export_dir = Path(config.experiment.output_dir) / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    model = YoloModel(
        variant=config.model.variant,
        weights_path=config.model.weights_path,
    )

    formats = set(config.export.formats)
    artifacts: dict[str, str | None] = {}
    skipped: dict[str, str] = {}
    metrics: dict = {"files": {}}

    # Ultralytics writes exports next to the checkpoint; pretrained defaults land
    # in CWD. Search both locations, and exclude int8 names for FP32 picks.
    search_dirs: list[Path] = [export_dir, Path.cwd()]
    if config.model.weights_path:
        search_dirs.insert(
            0, Path(config.model.weights_path).resolve().parent
        )
    # Deduplicate while preserving order.
    seen: set[Path] = set()
    fallback_dirs: list[Path] = []
    for directory in search_dirs:
        resolved = directory.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        fallback_dirs.append(directory)

    imgsz = config.export.image_size
    data_yaml = config.calibration.yolo_data_yaml

    if ONNX in formats:
        result = model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=True,
            opset=config.export.opset,
        )
        src = resolve_export_path(
            result,
            fallback_dirs,
            (".onnx",),
            name_excludes=("int8",),
        )
        dest = _copy_if_needed(src, export_dir / "model.onnx")
        artifacts[ONNX_FP32] = str(dest)
        metrics["files"]["model.onnx"] = onnx_file_metrics(
            dest,
            image_size=imgsz,
            batch_size=config.export.batch_size,
        )

    if ONNX_INT8 in formats:
        if not data_yaml:
            raise ValueError("calibration.yolo_data_yaml required for onnx_int8")
        try:
            result = model.export(
                format="onnx",
                imgsz=imgsz,
                int8=True,
                data=data_yaml,
                simplify=True,
                opset=config.export.opset,
            )
            src = resolve_export_path(
                result,
                fallback_dirs,
                (".onnx",),
                name_includes="int8",
            )
            dest = _copy_if_needed(src, export_dir / "model_int8.onnx")
            artifacts[ONNX_INT8] = str(dest)
            metrics["files"]["model_int8.onnx"] = onnx_file_metrics(
                dest,
                image_size=imgsz,
                batch_size=config.export.batch_size,
            )
        except Exception as exc:  # noqa: BLE001
            skipped[ONNX_INT8] = str(exc)
            artifacts[ONNX_INT8] = None

    def build_fp16() -> Path:
        result = model.export(
            format="engine",
            imgsz=imgsz,
            half=True,
            device=0,
        )
        src = resolve_export_path(
            result,
            fallback_dirs,
            (".engine",),
            name_excludes=("int8",),
        )
        dest = _copy_if_needed(src, export_dir / "model_fp16.engine")
        # Pass image_size so timing can fall back to Ultralytics when trtexec
        # is absent (YOLO engines may be built via the tensorrt Python package).
        metrics["files"]["model_fp16.engine"] = engine_file_metrics(
            dest, image_size=imgsz
        )
        return dest

    def build_int8() -> Path:
        if not data_yaml:
            raise ValueError("calibration.yolo_data_yaml required for engine_int8")
        result = model.export(
            format="engine",
            imgsz=imgsz,
            int8=True,
            data=data_yaml,
            device=0,
        )
        src = resolve_export_path(
            result,
            fallback_dirs,
            (".engine",),
            name_includes="int8",
        )
        dest = _copy_if_needed(src, export_dir / "model_int8.engine")
        metrics["files"]["model_int8.engine"] = engine_file_metrics(
            dest, image_size=imgsz
        )
        return dest

    engine_artifacts, engine_skipped, trt_meta = attempt_engines(
        formats,
        build_fp16=build_fp16 if ENGINE_FP16 in formats else None,
        build_int8=build_int8 if ENGINE_INT8 in formats else None,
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
        model_type="yolo",
        image_size=config.export.image_size,
        batch_size=config.export.batch_size,
        export_dir=str(export_dir),
    )
