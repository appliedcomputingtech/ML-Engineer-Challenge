"""Pure performance-regression budgets vs a production baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RegressionBudgets:
    """Fail when any configured delta exceeds its budget."""

    max_top1_drop: float | None = None
    max_macro_f1_drop: float | None = None
    max_map50_95_drop: float | None = None
    max_ece_increase: float | None = None
    max_latency_ratio: float | None = None
    max_size_mb_increase: float | None = None


@dataclass(frozen=True)
class RegressionCheck:
    """One budget comparison."""

    name: str
    baseline: float | None
    candidate: float | None
    value: float | None
    budget: float | None
    failed: bool
    detail: str = ""


@dataclass(frozen=True)
class RegressionResult:
    """Combined regression gate outcome."""

    regression_passed: bool
    checks: list[RegressionCheck] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable summary."""
        return {
            "regression_passed": self.regression_passed,
            "checks": [
                {
                    "name": c.name,
                    "baseline": c.baseline,
                    "candidate": c.candidate,
                    "value": c.value,
                    "budget": c.budget,
                    "failed": c.failed,
                    "detail": c.detail,
                }
                for c in self.checks
            ],
        }


def _require_float(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    return float(value)


def evaluate_regression(
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    budgets: RegressionBudgets,
) -> RegressionResult:
    """Compare candidate vs baseline; ``regression_passed`` if no budget fails.

    Drop budgets use ``baseline - candidate`` (positive = candidate worse).
    ECE / size use ``candidate - baseline`` (positive = candidate worse).
    Latency uses ``candidate / baseline`` ratio.
    Unset budgets are skipped. Missing metrics for a set budget fail that check.
    """
    checks: list[RegressionCheck] = []

    def _drop(name: str, key: str, budget: float | None) -> None:
        if budget is None:
            return
        base = _require_float(baseline_metrics, key)
        cand = _require_float(candidate_metrics, key)
        if base is None or cand is None:
            checks.append(
                RegressionCheck(
                    name=name,
                    baseline=base,
                    candidate=cand,
                    value=None,
                    budget=budget,
                    failed=True,
                    detail=f"missing {key} on baseline or candidate",
                )
            )
            return
        drop = base - cand
        failed = drop > budget
        checks.append(
            RegressionCheck(
                name=name,
                baseline=base,
                candidate=cand,
                value=drop,
                budget=budget,
                failed=failed,
                detail=f"drop={drop:.6g} budget={budget}",
            )
        )

    def _increase(name: str, key: str, budget: float | None) -> None:
        if budget is None:
            return
        base = _require_float(baseline_metrics, key)
        cand = _require_float(candidate_metrics, key)
        if base is None or cand is None:
            checks.append(
                RegressionCheck(
                    name=name,
                    baseline=base,
                    candidate=cand,
                    value=None,
                    budget=budget,
                    failed=True,
                    detail=f"missing {key} on baseline or candidate",
                )
            )
            return
        inc = cand - base
        failed = inc > budget
        checks.append(
            RegressionCheck(
                name=name,
                baseline=base,
                candidate=cand,
                value=inc,
                budget=budget,
                failed=failed,
                detail=f"increase={inc:.6g} budget={budget}",
            )
        )

    _drop("top1_drop", "top1", budgets.max_top1_drop)
    _drop("macro_f1_drop", "macro_f1", budgets.max_macro_f1_drop)
    _drop("map50_95_drop", "map50_95", budgets.max_map50_95_drop)
    _increase("ece_increase", "ece", budgets.max_ece_increase)
    _increase("size_mb_increase", "size_mb", budgets.max_size_mb_increase)

    if budgets.max_latency_ratio is not None:
        base = _require_float(baseline_metrics, "latency_ms_cpu")
        cand = _require_float(candidate_metrics, "latency_ms_cpu")
        if base is None or cand is None or base <= 0:
            checks.append(
                RegressionCheck(
                    name="latency_ratio",
                    baseline=base,
                    candidate=cand,
                    value=None,
                    budget=budgets.max_latency_ratio,
                    failed=True,
                    detail="missing/invalid latency_ms_cpu on baseline or candidate",
                )
            )
        else:
            ratio = cand / base
            failed = ratio > budgets.max_latency_ratio
            checks.append(
                RegressionCheck(
                    name="latency_ratio",
                    baseline=base,
                    candidate=cand,
                    value=ratio,
                    budget=budgets.max_latency_ratio,
                    failed=failed,
                    detail=f"ratio={ratio:.6g} budget={budgets.max_latency_ratio}",
                )
            )

    if not checks:
        return RegressionResult(regression_passed=True, checks=[])

    return RegressionResult(
        regression_passed=not any(c.failed for c in checks),
        checks=checks,
    )
