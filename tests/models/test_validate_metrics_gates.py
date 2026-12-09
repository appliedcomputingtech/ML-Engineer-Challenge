"""Unit tests for pure validate metrics and gates."""

from __future__ import annotations

import numpy as np

from models.validation.gates import GateThresholds, evaluate_gates
from models.validation.metrics import (
    ECE,
    MACRO_F1,
    TOP1,
    TOP5,
    compute_classification_metrics,
    expected_calibration_error,
)


def test_compute_classification_metrics_perfect():
    y = np.array([0, 1, 2, 0, 1])
    logits = np.full((5, 3), -10.0)
    for i, label in enumerate(y):
        logits[i, label] = 10.0
    metrics = compute_classification_metrics(y, logits)
    assert metrics[TOP1] == 1.0
    assert metrics[MACRO_F1] == 1.0
    assert metrics[ECE] < 0.05
    assert metrics["n_samples"] == 5
    assert len(metrics["confusion_matrix"]) == 3
    assert metrics["score_histogram"]["n_samples"] == 5


def test_compute_classification_metrics_top5():
    y = np.array([0, 1])
    logits = np.zeros((2, 6))
    logits[0, 0] = 5
    logits[0, 1] = 4
    logits[1, 1] = 5
    metrics = compute_classification_metrics(y, logits)
    assert metrics[TOP5] == 1.0


def test_ece_known_bins():
    conf = np.array([0.9, 0.9, 0.1, 0.1])
    correct = np.array([1.0, 1.0, 0.0, 0.0])
    ece = expected_calibration_error(conf, correct, n_bins=2)
    assert 0.0 <= ece <= 1.0


def test_evaluate_gates_pass_and_fail():
    metrics = {
        "top1": 0.8,
        "macro_f1": 0.7,
        "log_loss": 0.5,
        "ece": 0.1,
        "top1_drop": 0.01,
    }
    ok = evaluate_gates(
        metrics,
        GateThresholds(min_top1=0.5, max_top1_drop=0.05, max_ece=0.2),
    )
    assert ok.passed
    assert "top1" in ok.checked

    bad = evaluate_gates(
        metrics,
        GateThresholds(min_top1=0.95, max_top1_drop=0.001),
    )
    assert not bad.passed
    assert any("top1" in f for f in bad.failures)
    assert any("top1_drop" in f for f in bad.failures)


def test_evaluate_gates_skips_none_thresholds():
    result = evaluate_gates({"top1": 0.1}, GateThresholds())
    assert result.passed
    assert result.checked == []
