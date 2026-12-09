"""Stable metric catalog keys and classification metrics via scikit-learn.

Gates, A/B, and regression compare on these keys. Inference code lives in
``classify_eval`` / ``detect_eval``; this module stays array-in / dict-out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)

# --- Classification catalog ---
TOP1 = "top1"
TOP5 = "top5"
MACRO_F1 = "macro_f1"
WEIGHTED_F1 = "weighted_f1"
MACRO_PRECISION = "macro_precision"
MACRO_RECALL = "macro_recall"
LOG_LOSS = "log_loss"
ECE = "ece"
MIN_PER_CLASS_RECALL = "min_per_class_recall"
TOP1_DROP = "top1_drop"

# --- Detection catalog ---
MAP50 = "map50"
MAP50_95 = "map50_95"
PRECISION = "precision"
RECALL = "recall"
MIN_PER_CLASS_AP50 = "min_per_class_ap50"
MAP50_95_DROP = "map50_95_drop"

# --- Runtime ---
SIZE_MB = "size_mb"
LATENCY_MS_CPU = "latency_ms_cpu"
LATENCY_MS_GPU = "latency_ms_gpu"
THROUGHPUT_IMGS_S = "throughput_imgs_s"

VALIDATION_PASSED = "validation_passed"
REGRESSION_PASSED = "regression_passed"

CLASSIFICATION_SCALAR_KEYS = frozenset(
    {
        TOP1,
        TOP5,
        MACRO_F1,
        WEIGHTED_F1,
        MACRO_PRECISION,
        MACRO_RECALL,
        LOG_LOSS,
        ECE,
        MIN_PER_CLASS_RECALL,
    }
)

DETECTION_SCALAR_KEYS = frozenset(
    {
        MAP50,
        MAP50_95,
        PRECISION,
        RECALL,
        MIN_PER_CLASS_AP50,
    }
)


def expected_calibration_error(
    confidences: np.ndarray,
    correct: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Equal-width ECE over predicted confidence (multiclass max-prob form).

    scikit-learn exposes binary ``calibration_curve`` but not multiclass ECE;
    this keeps the standard Naeini et al. equal-width definition used for gates.
    """
    confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
    correct = np.asarray(correct, dtype=np.float64).reshape(-1)
    if confidences.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(confidences.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if not np.any(mask):
            continue
        bin_acc = float(correct[mask].mean())
        bin_conf = float(confidences[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def confidence_histogram(
    confidences: np.ndarray,
    *,
    n_bins: int = 15,
    max_scores_stored: int = 5000,
) -> dict[str, Any]:
    """Histogram of max-class confidences for drift reference artifacts.

    Also stores a (possibly subsampled) raw ``scores`` list so KS drift can
    compare against the same continuous reference, not only bin midpoints.
    """
    confidences = np.asarray(confidences, dtype=np.float64).reshape(-1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(confidences, bins=edges)
    payload: dict[str, Any] = {
        "n_bins": n_bins,
        "bin_edges": edges.tolist(),
        "counts": counts.astype(int).tolist(),
        "n_samples": int(confidences.size),
    }
    if confidences.size:
        if confidences.size <= max_scores_stored:
            payload["scores"] = confidences.tolist()
        else:
            rng = np.random.default_rng(0)
            idx = rng.choice(confidences.size, size=max_scores_stored, replace=False)
            payload["scores"] = confidences[idx].tolist()
    return payload


def compute_classification_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Compute catalog classification metrics from labels and logits.

    Uses scikit-learn for accuracy, top-k, F1/precision/recall, log-loss, and
    the confusion matrix. Softmax comes from SciPy.

    Args:
        y_true: Integer class labels ``(N,)``.
        logits: Raw model scores ``(N, C)``.
        ece_bins: Bins for ECE / confidence histogram.

    Returns:
        Dict with scalar catalog keys plus ``confusion_matrix``,
        ``per_class`` detail, and ``score_histogram``.
    """
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D, got shape {logits.shape}")
    if y_true.shape[0] != logits.shape[0]:
        raise ValueError("y_true and logits length mismatch")

    n, n_classes = logits.shape
    labels = list(range(n_classes))
    if n == 0:
        return {
            TOP1: 0.0,
            TOP5: 0.0,
            MACRO_F1: 0.0,
            WEIGHTED_F1: 0.0,
            MACRO_PRECISION: 0.0,
            MACRO_RECALL: 0.0,
            LOG_LOSS: 0.0,
            ECE: 0.0,
            MIN_PER_CLASS_RECALL: 0.0,
            "confusion_matrix": np.zeros((n_classes, n_classes), dtype=int).tolist(),
            "per_class": [],
            "score_histogram": confidence_histogram(np.array([]), n_bins=ece_bins),
            "n_samples": 0,
            "n_classes": int(n_classes),
        }

    probs = softmax(logits, axis=1)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == y_true).astype(np.float64)

    top1 = float(accuracy_score(y_true, pred))
    if n_classes >= 5:
        top5 = float(
            top_k_accuracy_score(y_true, probs, k=5, labels=labels, normalize=True)
        )
    else:
        top5 = top1

    macro_precision = float(
        precision_score(y_true, pred, labels=labels, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_true, pred, labels=labels, average="macro", zero_division=0)
    )
    macro_f1 = float(
        f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_true, pred, labels=labels, average="weighted", zero_division=0)
    )

    precision_c, recall_c, f1_c, support_c = precision_recall_fscore_support(
        y_true,
        pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    present = support_c > 0
    min_per_class_recall = float(recall_c[present].min()) if np.any(present) else 0.0

    # sklearn log_loss expects a full label set when probs have C columns.
    nll = float(log_loss(y_true, probs, labels=labels))
    ece = expected_calibration_error(conf, correct, n_bins=ece_bins)
    cm = confusion_matrix(y_true, pred, labels=labels)

    per_class = [
        {
            "class": int(c),
            "precision": float(precision_c[c]),
            "recall": float(recall_c[c]),
            "f1": float(f1_c[c]),
            "support": float(support_c[c]),
        }
        for c in range(n_classes)
    ]

    return {
        TOP1: top1,
        TOP5: top5,
        MACRO_F1: macro_f1,
        WEIGHTED_F1: weighted_f1,
        MACRO_PRECISION: macro_precision,
        MACRO_RECALL: macro_recall,
        LOG_LOSS: nll,
        ECE: ece,
        MIN_PER_CLASS_RECALL: min_per_class_recall,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "score_histogram": confidence_histogram(conf, n_bins=ece_bins),
        "n_samples": int(n),
        "n_classes": int(n_classes),
    }


def scalar_metrics(
    payload: dict[str, Any],
    *,
    keys: frozenset[str],
) -> dict[str, float]:
    """Extract float scalars for MLflow logging from a metrics payload."""
    out: dict[str, float] = {}
    for key in keys:
        value = payload.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[key] = float(value)
    return out
