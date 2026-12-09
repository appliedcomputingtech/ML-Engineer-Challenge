"""Pure A/B statistics: McNemar, bootstrap CIs, and the locked winner rule."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from models.validation.gates import GateResult, GateThresholds, evaluate_gates
from models.validation.metrics import MAP50_95, TOP1


@dataclass(frozen=True)
class McNemarResult:
    """McNemar exact test on paired binary outcomes."""

    n01: int  # baseline wrong, candidate right
    n10: int  # baseline right, candidate wrong
    pvalue: float


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap confidence interval for a scalar statistic."""

    estimate: float
    low: float
    high: float
    n_resamples: int


@dataclass(frozen=True)
class ABDecision:
    """Locked winner-rule outcome for an A/B comparison."""

    challenger_wins: bool
    primary_metric: str
    baseline_primary: float
    candidate_primary: float
    delta_primary: float
    pvalue_primary: float
    alpha: float
    gates_passed: bool
    gate_failures: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def mcnemar_pvalue(
    baseline_correct: np.ndarray,
    candidate_correct: np.ndarray,
    *,
    alternative: str = "greater",
) -> McNemarResult:
    """Exact McNemar test via SciPy ``binomtest`` on discordant pairs.

    ``alternative='greater'`` tests whether the candidate is more often correct
    on examples the baseline misses (candidate better).
    """
    base = np.asarray(baseline_correct, dtype=bool).reshape(-1)
    cand = np.asarray(candidate_correct, dtype=bool).reshape(-1)
    if base.shape != cand.shape:
        raise ValueError("Paired correctness vectors must have the same shape")
    n01 = int((~base & cand).sum())
    n10 = int((base & ~cand).sum())
    n = n01 + n10
    if n == 0:
        return McNemarResult(n01=n01, n10=n10, pvalue=1.0)
    pvalue = float(binomtest(n01, n=n, p=0.5, alternative=alternative).pvalue)
    return McNemarResult(n01=n01, n10=n10, pvalue=pvalue)


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    random_state: int | None = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI (numpy resampling; SciPy used for McNemar)."""
    arr = np.asarray(data)
    rng = np.random.default_rng(random_state)
    n = arr.shape[0]
    estimates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        estimates[i] = float(statistic(arr[idx]))
    point = float(statistic(arr))
    alpha = 1.0 - confidence_level
    low, high = np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapCI(
        estimate=point,
        low=float(low),
        high=float(high),
        n_resamples=n_resamples,
    )


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_classes: int,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    random_state: int | None = 0,
) -> BootstrapCI:
    """Bootstrap CI for macro-F1 on paired ``(y_true, y_pred)`` rows."""
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    paired = np.stack([y_true, y_pred], axis=1)
    labels = list(range(n_classes))

    def _f1(rows: np.ndarray) -> float:
        return float(
            f1_score(
                rows[:, 0],
                rows[:, 1],
                labels=labels,
                average="macro",
                zero_division=0,
            )
        )

    return bootstrap_ci(
        paired,
        _f1,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
    )


def bootstrap_scalar_delta_pvalue(
    baseline_metric: float,
    candidate_metric: float,
) -> float:
    """Placeholder p-value when only unpaired global scalars exist (detection).

    Ultralytics ``val`` currently yields dataset-level mAP only, so there is no
    paired per-image (or bootstrap) test. Always returns ``1.0`` so the locked
    winner rule never treats a scalar tick-up as significant. Classification
    uses McNemar instead; detection must not promote until a real paired test
    exists.

    ``baseline_metric`` / ``candidate_metric`` are accepted for API symmetry but
    ignored.
    """
    del baseline_metric, candidate_metric
    return 1.0


def decide_winner(
    *,
    primary_metric: str,
    baseline_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
    pvalue_primary: float,
    alpha: float,
    gates: GateThresholds,
) -> ABDecision:
    """Apply the locked A/B winner rule.

    Challenger wins only when:
    1. Candidate passes quality gates, and
    2. Primary metric improves (candidate > baseline), and
    3. ``pvalue_primary < alpha``.
    """
    baseline_primary = float(baseline_metrics[primary_metric])
    candidate_primary = float(candidate_metrics[primary_metric])
    delta = candidate_primary - baseline_primary
    gate_result: GateResult = evaluate_gates(candidate_metrics, gates)

    reasons: list[str] = []
    if not gate_result.passed:
        reasons.extend(gate_result.failures)
    if delta <= 0:
        reasons.append(
            f"{primary_metric}: candidate {candidate_primary:.6g} did not "
            f"improve on baseline {baseline_primary:.6g}"
        )
    if pvalue_primary >= alpha:
        reasons.append(f"pvalue_{primary_metric}={pvalue_primary:.4g} >= alpha={alpha}")

    wins = gate_result.passed and delta > 0 and pvalue_primary < alpha
    return ABDecision(
        challenger_wins=wins,
        primary_metric=primary_metric,
        baseline_primary=baseline_primary,
        candidate_primary=candidate_primary,
        delta_primary=delta,
        pvalue_primary=pvalue_primary,
        alpha=alpha,
        gates_passed=gate_result.passed,
        gate_failures=list(gate_result.failures),
        reasons=reasons,
    )


def primary_metric_for_model_type(model_type: str) -> str:
    """Return the locked primary metric key for classification / detection."""
    if model_type in {"classification", "classify"}:
        return TOP1
    if model_type in {"object_detection", "detection", "yolo"}:
        return MAP50_95
    raise ValueError(f"Unsupported model_type for A/B: {model_type!r}")
