"""Pure drift statistics: PSI, KS, and chi-square (array / histogram in)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import chisquare, ks_2samp

# Floor for empty bins so PSI / chi-square stay defined.
_EPS = 1e-6


@dataclass(frozen=True)
class DriftThresholds:
    """Fail when any configured test trips."""

    max_psi: float = 0.25
    alpha: float = 0.05  # KS / chi-square p-value floor
    max_ks_frac_failed: float = 0.1  # embedding multi-dim KS


@dataclass(frozen=True)
class DriftTestResult:
    """One statistical drift check."""

    name: str
    statistic: float
    pvalue: float | None
    failed: bool
    detail: str = ""


@dataclass(frozen=True)
class DriftEvaluation:
    """Combined drift gate outcome."""

    drift_detected: bool
    tests: list[DriftTestResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable summary."""
        return {
            "drift_detected": self.drift_detected,
            "tests": [
                {
                    "name": t.name,
                    "statistic": t.statistic,
                    "pvalue": t.pvalue,
                    "failed": t.failed,
                    "detail": t.detail,
                }
                for t in self.tests
            ],
        }


def population_stability_index(
    expected_counts: np.ndarray,
    actual_counts: np.ndarray,
) -> float:
    """PSI between two histograms with the same bins.

    ``PSI = Σ (a - e) * ln(a / e)`` on normalized proportions, with a small
    floor so empty bins do not explode.
    """
    expected = np.asarray(expected_counts, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual_counts, dtype=np.float64).reshape(-1)
    if expected.shape != actual.shape:
        raise ValueError("PSI histograms must share the same shape")
    if expected.size == 0:
        return 0.0
    e = np.clip(expected / max(expected.sum(), _EPS), _EPS, None)
    a = np.clip(actual / max(actual.sum(), _EPS), _EPS, None)
    e = e / e.sum()
    a = a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def ks_confidence_pvalue(
    reference_scores: np.ndarray,
    current_scores: np.ndarray,
) -> tuple[float, float]:
    """Two-sample KS test via SciPy; returns ``(statistic, pvalue)``."""
    ref = np.asarray(reference_scores, dtype=np.float64).reshape(-1)
    cur = np.asarray(current_scores, dtype=np.float64).reshape(-1)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("KS test requires non-empty score arrays")
    result = ks_2samp(ref, cur, alternative="two-sided", method="auto")
    return float(result.statistic), float(result.pvalue)


def chi_square_label_pvalue(
    expected_counts: np.ndarray,
    actual_counts: np.ndarray,
) -> tuple[float, float]:
    """Chi-square goodness-of-fit on predicted-label counts (SciPy)."""
    expected = np.asarray(expected_counts, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual_counts, dtype=np.float64).reshape(-1)
    if expected.shape != actual.shape:
        raise ValueError("Chi-square count vectors must share the same shape")
    # Scale expected to actual total so chisquare compares shapes.
    if expected.sum() <= 0:
        raise ValueError("Expected label counts must be positive")
    exp = expected * (actual.sum() / expected.sum())
    exp = np.clip(exp, _EPS, None)
    act = np.clip(actual, 0.0, None)
    statistic, pvalue = chisquare(f_obs=act, f_exp=exp)
    return float(statistic), float(pvalue)


def histogram_from_scores(
    scores: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    """Count ``scores`` into fixed ``bin_edges`` (length = n_bins + 1)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    edges = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
    counts, _ = np.histogram(scores, bins=edges)
    return counts.astype(np.float64)


def expand_histogram_to_scores(
    bin_edges: np.ndarray,
    counts: np.ndarray,
    *,
    random_state: int | None = 0,
) -> np.ndarray:
    """Rebuild a pseudo-sample from a histogram (uniform draws within bins).

    Used when the validate reference only stored a score histogram, not raw
    confidences, so KS can still run against the current window.
    """
    edges = np.asarray(bin_edges, dtype=np.float64).reshape(-1)
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    if edges.size != counts.size + 1:
        raise ValueError("bin_edges length must be len(counts) + 1")
    rng = np.random.default_rng(random_state)
    pieces: list[np.ndarray] = []
    for i, count in enumerate(counts):
        n = int(count)
        if n <= 0:
            continue
        pieces.append(rng.uniform(edges[i], edges[i + 1], size=n))
    if not pieces:
        return np.array([], dtype=np.float64)
    return np.concatenate(pieces)


def label_counts(predictions: np.ndarray, n_classes: int) -> np.ndarray:
    """Histogram of integer class predictions over ``0 .. n_classes-1``."""
    pred = np.asarray(predictions, dtype=np.int64).reshape(-1)
    return np.bincount(pred, minlength=n_classes).astype(np.float64)


def predicted_counts_from_confusion(cm: list[list[int]] | np.ndarray) -> np.ndarray:
    """Column sums of a confusion matrix (= predicted label counts)."""
    matrix = np.asarray(cm, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("confusion_matrix must be square")
    return matrix.sum(axis=0)


def evaluate_drift(
    *,
    reference_hist_counts: np.ndarray,
    reference_bin_edges: np.ndarray,
    reference_label_counts: np.ndarray,
    current_scores: np.ndarray,
    current_predictions: np.ndarray,
    thresholds: DriftThresholds,
    reference_scores: np.ndarray | None = None,
) -> DriftEvaluation:
    """Prediction-score drift: PSI + KS + label chi-square."""
    current_hist = histogram_from_scores(current_scores, reference_bin_edges)
    psi = population_stability_index(reference_hist_counts, current_hist)
    psi_failed = psi > thresholds.max_psi
    tests = [
        DriftTestResult(
            name="psi_confidence",
            statistic=psi,
            pvalue=None,
            failed=psi_failed,
            detail=f"PSI={psi:.6g} max_psi={thresholds.max_psi}",
        )
    ]

    ref_scores = (
        np.asarray(reference_scores, dtype=np.float64).reshape(-1)
        if reference_scores is not None
        else expand_histogram_to_scores(reference_bin_edges, reference_hist_counts)
    )
    ks_stat, ks_p = ks_confidence_pvalue(ref_scores, current_scores)
    ks_failed = ks_p < thresholds.alpha
    tests.append(
        DriftTestResult(
            name="ks_confidence",
            statistic=ks_stat,
            pvalue=ks_p,
            failed=ks_failed,
            detail=f"ks_pvalue={ks_p:.6g} alpha={thresholds.alpha}",
        )
    )

    n_classes = int(reference_label_counts.size)
    cur_labels = label_counts(current_predictions, n_classes=n_classes)
    chi_stat, chi_p = chi_square_label_pvalue(reference_label_counts, cur_labels)
    chi_failed = chi_p < thresholds.alpha
    tests.append(
        DriftTestResult(
            name="chi_square_pred_labels",
            statistic=chi_stat,
            pvalue=chi_p,
            failed=chi_failed,
            detail=f"chi2_pvalue={chi_p:.6g} alpha={thresholds.alpha}",
        )
    )

    return DriftEvaluation(
        drift_detected=any(t.failed for t in tests),
        tests=tests,
    )


def evaluate_embedding_drift(
    *,
    reference_projected: np.ndarray,
    current_projected: np.ndarray,
    bin_edges: np.ndarray,
    reference_cluster_counts: np.ndarray,
    current_cluster_counts: np.ndarray,
    thresholds: DriftThresholds,
) -> DriftEvaluation:
    """Primary embedding drift: per-PCA-dim PSI/KS + cluster chi-square."""
    ref = np.asarray(reference_projected, dtype=np.float64)
    cur = np.asarray(current_projected, dtype=np.float64)
    edges = np.asarray(bin_edges, dtype=np.float64)
    if ref.ndim != 2 or cur.ndim != 2:
        raise ValueError("projected embeddings must be 2-D")
    if ref.shape[1] != cur.shape[1]:
        raise ValueError("reference/current PCA dims differ")
    if edges.ndim != 2 or edges.shape[0] != ref.shape[1]:
        raise ValueError("bin_edges must be (k, n_bins+1)")

    k = ref.shape[1]
    psi_vals: list[float] = []
    ks_pvals: list[float] = []
    ks_stats: list[float] = []
    for dim in range(k):
        ref_hist = histogram_from_scores(ref[:, dim], edges[dim])
        cur_hist = histogram_from_scores(cur[:, dim], edges[dim])
        psi_vals.append(population_stability_index(ref_hist, cur_hist))
        ks_stat, ks_p = ks_confidence_pvalue(ref[:, dim], cur[:, dim])
        ks_stats.append(ks_stat)
        ks_pvals.append(ks_p)

    psi_max = float(max(psi_vals)) if psi_vals else 0.0
    psi_mean = float(np.mean(psi_vals)) if psi_vals else 0.0
    ks_failed_flags = [p < thresholds.alpha for p in ks_pvals]
    ks_frac = float(np.mean(ks_failed_flags)) if ks_failed_flags else 0.0
    ks_min_p = float(min(ks_pvals)) if ks_pvals else 1.0
    ks_max_stat = float(max(ks_stats)) if ks_stats else 0.0

    chi_stat, chi_p = chi_square_label_pvalue(
        reference_cluster_counts, current_cluster_counts
    )

    tests = [
        DriftTestResult(
            name="psi_embedding",
            statistic=psi_max,
            pvalue=None,
            failed=psi_max > thresholds.max_psi,
            detail=(
                f"psi_max={psi_max:.6g} psi_mean={psi_mean:.6g} "
                f"max_psi={thresholds.max_psi}"
            ),
        ),
        DriftTestResult(
            name="ks_embedding",
            statistic=ks_max_stat,
            pvalue=ks_min_p,
            failed=ks_frac > thresholds.max_ks_frac_failed,
            detail=(
                f"ks_frac_failed={ks_frac:.6g} "
                f"max_ks_frac_failed={thresholds.max_ks_frac_failed} "
                f"ks_min_pvalue={ks_min_p:.6g}"
            ),
        ),
        DriftTestResult(
            name="chi_square_clusters",
            statistic=chi_stat,
            pvalue=chi_p,
            failed=chi_p < thresholds.alpha,
            detail=f"chi2_pvalue={chi_p:.6g} alpha={thresholds.alpha}",
        ),
    ]
    return DriftEvaluation(
        drift_detected=any(t.failed for t in tests),
        tests=tests,
    )


def combine_drift_evaluations(
    *parts: DriftEvaluation,
    gate_names: set[str] | None = None,
) -> DriftEvaluation:
    """Merge test lists; ``drift_detected`` from gated test names only.

    When ``gate_names`` is None, any failed test trips the gate.
    """
    tests: list[DriftTestResult] = []
    for part in parts:
        tests.extend(part.tests)
    if gate_names is None:
        detected = any(t.failed for t in tests)
    else:
        detected = any(t.failed and t.name in gate_names for t in tests)
    return DriftEvaluation(drift_detected=detected, tests=tests)
