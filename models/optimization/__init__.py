"""Model export, quantization, and TensorRT packaging.

Heavy pipeline imports are lazy so ``import models.optimization`` stays light
(important for pytest-cov early package tracing).
"""

from __future__ import annotations

from typing import Any

from models.optimization.config import (
    ClassifyOptimizeConfig,
    DetectOptimizeConfig,
    OptimizeConfig,
    load_optimize_config,
)
from models.optimization.formats import ExportResult

__all__ = [
    "ClassifyOptimizeConfig",
    "DetectOptimizeConfig",
    "ExportResult",
    "OptimizeConfig",
    "load_optimize_config",
    "optimize_from_path",
    "run_optimize",
]


def __getattr__(name: str) -> Any:
    """Lazily expose pipeline entrypoints."""
    if name in {"optimize_from_path", "run_optimize"}:
        from models.optimization.pipeline import optimize_from_path, run_optimize

        mapping = {
            "optimize_from_path": optimize_from_path,
            "run_optimize": run_optimize,
        }
        return mapping[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
