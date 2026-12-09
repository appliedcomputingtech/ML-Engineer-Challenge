"""Release-gate model validation (metrics, gates, eval, pipeline)."""

from models.validation.gates import GateResult, GateThresholds, evaluate_gates
from models.validation.metrics import (
    CLASSIFICATION_SCALAR_KEYS,
    DETECTION_SCALAR_KEYS,
    VALIDATION_PASSED,
)

__all__ = [
    "CLASSIFICATION_SCALAR_KEYS",
    "DETECTION_SCALAR_KEYS",
    "GateResult",
    "GateThresholds",
    "VALIDATION_PASSED",
    "evaluate_gates",
]
