"""Unit tests for pure drift statistics (no GPU)."""

from __future__ import annotations

import numpy as np

from models.validation.drift import (
    DriftThresholds,
    chi_square_label_pvalue,
    evaluate_drift,
    evaluate_embedding_drift,
    ks_confidence_pvalue,
    population_stability_index,
)
from models.validation.embeddings import (
    assign_clusters,
    fit_embedding_reference,
    transform_embeddings,
)


def test_psi_identical_is_near_zero():
    counts = np.array([10.0, 20.0, 30.0, 40.0])
    assert population_stability_index(counts, counts) < 1e-9


def test_psi_shifted_is_large():
    expected = np.array([40.0, 30.0, 20.0, 10.0])
    actual = np.array([5.0, 10.0, 20.0, 65.0])
    assert population_stability_index(expected, actual) > 0.25


def test_ks_identical_high_pvalue():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    stat, p = ks_confidence_pvalue(x, x.copy())
    assert stat == 0.0
    assert p == 1.0


def test_ks_shifted_low_pvalue():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.5, 0.1, size=300)
    cur = rng.normal(0.8, 0.1, size=300)
    _stat, p = ks_confidence_pvalue(ref, cur)
    assert p < 0.05


def test_chi_square_identical_high_pvalue():
    counts = np.array([25.0, 25.0, 25.0, 25.0])
    _stat, p = chi_square_label_pvalue(counts, counts.copy())
    assert p > 0.99


def test_chi_square_shifted_low_pvalue():
    expected = np.array([40.0, 40.0, 10.0, 10.0])
    actual = np.array([10.0, 10.0, 40.0, 40.0])
    _stat, p = chi_square_label_pvalue(expected, actual)
    assert p < 0.05


def test_evaluate_drift_pass_and_fail():
    edges = np.linspace(0.0, 1.0, 11)
    rng = np.random.default_rng(2)
    ref_scores = rng.uniform(0.4, 0.6, size=400)
    ref_counts, _ = np.histogram(ref_scores, bins=edges)
    ref_labels = np.array([100.0, 100.0, 100.0, 100.0])

    same_preds = rng.integers(0, 4, size=400)
    # Build current preds with same marginal roughly
    same_preds = np.concatenate(
        [np.full(100, i, dtype=np.int64) for i in range(4)]
    )
    ok = evaluate_drift(
        reference_hist_counts=ref_counts.astype(float),
        reference_bin_edges=edges,
        reference_label_counts=ref_labels,
        current_scores=ref_scores.copy(),
        current_predictions=same_preds,
        thresholds=DriftThresholds(max_psi=0.25, alpha=0.05),
        reference_scores=ref_scores,
    )
    assert ok.drift_detected is False

    shifted = ref_scores + 0.35
    shifted = np.clip(shifted, 0.0, 1.0)
    bad_preds = np.concatenate(
        [np.full(40, 0), np.full(40, 1), np.full(160, 2), np.full(160, 3)]
    )
    bad = evaluate_drift(
        reference_hist_counts=ref_counts.astype(float),
        reference_bin_edges=edges,
        reference_label_counts=ref_labels,
        current_scores=shifted,
        current_predictions=bad_preds,
        thresholds=DriftThresholds(max_psi=0.1, alpha=0.05),
        reference_scores=ref_scores,
    )
    assert bad.drift_detected is True
    assert any(t.failed for t in bad.tests)


def test_embedding_reference_pca_transform_roundtrip():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(200, 16))
    ref = fit_embedding_reference(
        raw, n_components=4, n_bins=8, n_clusters=3, random_state=0
    )
    projected = transform_embeddings(
        raw[:50],
        pca_mean=ref.pca_mean,
        pca_components=ref.pca_components,
    )
    assert projected.shape == (50, 4)
    labels = assign_clusters(projected, ref.cluster_centers)
    assert labels.shape == (50,)
    assert labels.min() >= 0
    assert labels.max() < ref.n_clusters


def test_evaluate_embedding_drift_pass_and_fail():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=(300, 6))
    artifacts = fit_embedding_reference(
        ref, n_components=4, n_bins=8, n_clusters=4, random_state=3
    )
    same = transform_embeddings(
        ref,
        pca_mean=artifacts.pca_mean,
        pca_components=artifacts.pca_components,
    )
    same_counts = np.bincount(
        assign_clusters(same, artifacts.cluster_centers),
        minlength=artifacts.n_clusters,
    ).astype(float)
    ok = evaluate_embedding_drift(
        reference_projected=artifacts.projected,
        current_projected=same,
        bin_edges=artifacts.bin_edges,
        reference_cluster_counts=artifacts.cluster_counts,
        current_cluster_counts=same_counts,
        thresholds=DriftThresholds(max_psi=0.5, alpha=0.01, max_ks_frac_failed=0.5),
    )
    assert ok.drift_detected is False

    shifted_raw = ref + 3.0
    shifted = transform_embeddings(
        shifted_raw,
        pca_mean=artifacts.pca_mean,
        pca_components=artifacts.pca_components,
    )
    shift_counts = np.bincount(
        assign_clusters(shifted, artifacts.cluster_centers),
        minlength=artifacts.n_clusters,
    ).astype(float)
    bad = evaluate_embedding_drift(
        reference_projected=artifacts.projected,
        current_projected=shifted,
        bin_edges=artifacts.bin_edges,
        reference_cluster_counts=artifacts.cluster_counts,
        current_cluster_counts=shift_counts,
        thresholds=DriftThresholds(max_psi=0.05, alpha=0.05, max_ks_frac_failed=0.05),
    )
    assert bad.drift_detected is True
