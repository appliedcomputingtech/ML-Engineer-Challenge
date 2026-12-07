"""Export format constants, result type, and small filesystem helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ONNX = "onnx"
ONNX_INT8 = "onnx_int8"
ENGINE_FP16 = "engine_fp16"
ENGINE_INT8 = "engine_int8"

# Artifact key for fp32 ONNX (format name is ``onnx``, key is ``onnx_fp32``).
ONNX_FP32 = "onnx_fp32"

DEFAULT_FORMATS: list[str] = [ONNX, ONNX_INT8, ENGINE_FP16, ENGINE_INT8]
SUPPORTED_FORMATS = frozenset(DEFAULT_FORMATS)
ENGINE_FORMATS = frozenset({ENGINE_FP16, ENGINE_INT8})
INT8_FORMATS = frozenset({ONNX_INT8, ENGINE_INT8})


@dataclass
class ExportResult:
    """Normalized exporter output consumed by the optimize pipeline."""

    artifacts: dict[str, str | None] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=lambda: {"files": {}})
    tensorrt: dict[str, Any] = field(default_factory=dict)
    source_checkpoint: str = ""
    model_type: str = ""
    image_size: int = 0
    batch_size: int = 0
    export_dir: str = ""

    def to_manifest_artifacts(self) -> dict[str, str | None]:
        """Map internal artifact keys to stable manifest names."""
        return {
            "onnx_fp32": self.artifacts.get(ONNX_FP32),
            "onnx_int8": self.artifacts.get(ONNX_INT8),
            "trt_fp16": self.artifacts.get(ENGINE_FP16),
            "trt_int8": self.artifacts.get(ENGINE_INT8),
        }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def file_size_mb(path: Path) -> float:
    """Return file size in mebibytes."""
    return path.stat().st_size / (1024 * 1024)
