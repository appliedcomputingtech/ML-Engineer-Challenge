"""Unit tests for pure A/B statistics (no MLflow / GPU)."""

from __future__ import annotations

import numpy as np

from models.validation.ab import (
    bootstrap_macro_f1_ci,
    bootstrap_scalar_delta_pvalue,
    decide_winner,
    mcnemar_pvalue,
)
from models.validation.gates import GateThresholds
from models.validation.metrics import TOP1


def test_mcnemar_candidate_better():
    # Baseline wrong on first 8, candidate right; rest agree correct.
    n = 40
    baseline = np.zeros(n, dtype=bool)
    candidate = np.zeros(n, dtype=bool)
    baseline[8:] = True
    candidate[:] = True
    result = mcnemar_pvalue(baseline, candidate, alternative="greater")
    assert result.n01 == 8
    assert result.n10 == 0
    assert result.pvalue < 0.05


def test_mcnemar_identical_is_one():
    correct = np.array([True, False, True, True])
    result = mcnemar_pvalue(correct, correct)
    assert result.n01 == 0 and result.n10 == 0
    assert result.pvalue == 1.0


def test_bootstrap_macro_f1_ci_runs():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 1, 0, 0, 0, 1])
    ci = bootstrap_macro_f1_ci(
        y_true, y_pred, n_classes=2, n_resamples=50, random_state=1
    )
    assert 0.0 <= ci.low <= ci.estimate <= ci.high <= 1.0


def test_decide_winner_requires_all_three():
    baseline = {TOP1: 0.5, "macro_f1": 0.4}
    candidate = {TOP1: 0.6, "macro_f1": 0.5}
    gates = GateThresholds(min_top1=0.55)

    win = decide_winner(
        primary_metric=TOP1,
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        pvalue_primary=0.01,
        alpha=0.05,
        gates=gates,
    )
    assert win.challenger_wins

    no_sig = decide_winner(
        primary_metric=TOP1,
        baseline_metrics=baseline,
        candidate_metrics=candidate,
        pvalue_primary=0.2,
        alpha=0.05,
        gates=gates,
    )
    assert not no_sig.challenger_wins

    no_improve = decide_winner(
        primary_metric=TOP1,
        baseline_metrics={TOP1: 0.7},
        candidate_metrics={TOP1: 0.6},
        pvalue_primary=0.01,
        alpha=0.05,
        gates=GateThresholds(),
    )
    assert not no_improve.challenger_wins


def test_bootstrap_scalar_delta_pvalue_never_claims_significance():
    # Detection only has unpaired globals; never treat a scalar tick-up as sig.
    assert bootstrap_scalar_delta_pvalue(0.1, 0.2) == 1.0
    assert bootstrap_scalar_delta_pvalue(0.2, 0.1) == 1.0
    assert bootstrap_scalar_delta_pvalue(0.5, 0.5) == 1.0


def test_decide_winner_rejects_detection_scalar_placeholder():
    # Even with mAP improvement + gates, pvalue=1.0 (scalar placeholder) loses.
    win = decide_winner(
        primary_metric="map50_95",
        baseline_metrics={"map50_95": 0.4},
        candidate_metrics={"map50_95": 0.5},
        pvalue_primary=bootstrap_scalar_delta_pvalue(0.4, 0.5),
        alpha=0.05,
        gates=GateThresholds(min_map50_95=0.0),
    )
    assert not win.challenger_wins
