"""Pure release-gate evaluation against catalog metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GateThresholds:
    """Optional thresholds; ``None`` means the gate is skipped."""

    min_top1: float | None = None
    min_top5: float | None = None
    min_macro_f1: float | None = None
    max_log_loss: float | None = None
    max_ece: float | None = None
    min_min_per_class_recall: float | None = None
    max_top1_drop: float | None = None
    max_latency_ms_cpu: float | None = None
    max_size_mb: float | None = None
    min_map50_95: float | None = None
    max_map50_95_drop: float | None = None


@dataclass(frozen=True)
class GateResult:
    """Outcome of ``evaluate_gates``."""

    passed: bool
    failures: list[str] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)


def _require_min(
    failures: list[str],
    checked: list[str],
    *,
    name: str,
    value: float | None,
    threshold: float | None,
) -> None:
    if threshold is None:
        return
    checked.append(name)
    if value is None:
        failures.append(f"{name}: missing metric (need >= {threshold})")
        return
    if value < threshold:
        failures.append(f"{name}: {value:.6g} < min {threshold}")


def _require_max(
    failures: list[str],
    checked: list[str],
    *,
    name: str,
    value: float | None,
    threshold: float | None,
) -> None:
    if threshold is None:
        return
    checked.append(name)
    if value is None:
        failures.append(f"{name}: missing metric (need <= {threshold})")
        return
    if value > threshold:
        failures.append(f"{name}: {value:.6g} > max {threshold}")


def _as_float(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def evaluate_gates(
    metrics: dict[str, Any],
    thresholds: GateThresholds,
) -> GateResult:
    """Compare ``metrics`` to ``thresholds``; return pass/fail + failure reasons.

    Absolute quality gates use primary (usually PyTorch) scalars. Parity /
    efficiency keys (``top1_drop``, ``latency_ms_cpu``, ``size_mb``, …) are
    checked when present on the same flat metrics dict.
    """
    failures: list[str] = []
    checked: list[str] = []

    _require_min(
        failures,
        checked,
        name="top1",
        value=_as_float(metrics, "top1"),
        threshold=thresholds.min_top1,
    )
    _require_min(
        failures,
        checked,
        name="top5",
        value=_as_float(metrics, "top5"),
        threshold=thresholds.min_top5,
    )
    _require_min(
        failures,
        checked,
        name="macro_f1",
        value=_as_float(metrics, "macro_f1"),
        threshold=thresholds.min_macro_f1,
    )
    _require_max(
        failures,
        checked,
        name="log_loss",
        value=_as_float(metrics, "log_loss"),
        threshold=thresholds.max_log_loss,
    )
    _require_max(
        failures,
        checked,
        name="ece",
        value=_as_float(metrics, "ece"),
        threshold=thresholds.max_ece,
    )
    _require_min(
        failures,
        checked,
        name="min_per_class_recall",
        value=_as_float(metrics, "min_per_class_recall"),
        threshold=thresholds.min_min_per_class_recall,
    )
    _require_max(
        failures,
        checked,
        name="top1_drop",
        value=_as_float(metrics, "top1_drop"),
        threshold=thresholds.max_top1_drop,
    )
    _require_max(
        failures,
        checked,
        name="latency_ms_cpu",
        value=_as_float(metrics, "latency_ms_cpu"),
        threshold=thresholds.max_latency_ms_cpu,
    )
    _require_max(
        failures,
        checked,
        name="size_mb",
        value=_as_float(metrics, "size_mb"),
        threshold=thresholds.max_size_mb,
    )
    _require_min(
        failures,
        checked,
        name="map50_95",
        value=_as_float(metrics, "map50_95"),
        threshold=thresholds.min_map50_95,
    )
    _require_max(
        failures,
        checked,
        name="map50_95_drop",
        value=_as_float(metrics, "map50_95_drop"),
        threshold=thresholds.max_map50_95_drop,
    )

    return GateResult(passed=not failures, failures=failures, checked=checked)
