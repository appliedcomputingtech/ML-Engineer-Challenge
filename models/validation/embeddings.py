"""Pure embedding reference helpers: PCA fit/transform, PSI bins, soft clusters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class EmbeddingReferenceArtifacts:
    """Frozen PCA + projected reference used by drift."""

    projected: np.ndarray  # (N, k)
    pca_mean: np.ndarray  # (d,)
    pca_components: np.ndarray  # (k, d)
    bin_edges: np.ndarray  # (k, n_bins + 1)
    cluster_centers: np.ndarray  # (c, k)
    cluster_counts: np.ndarray  # (c,)
    n_components: int
    n_bins: int
    n_clusters: int


def subsample_rows(
    matrix: np.ndarray,
    max_rows: int,
    *,
    random_state: int = 0,
) -> np.ndarray:
    """Cap rows for PCA / drift artifacts."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be 2-D (N, d)")
    if matrix.shape[0] <= max_rows:
        return matrix
    rng = np.random.default_rng(random_state)
    idx = rng.choice(matrix.shape[0], size=max_rows, replace=False)
    return matrix[idx]


def fit_embedding_reference(
    embeddings: np.ndarray,
    *,
    n_components: int = 32,
    max_ref_embeddings: int = 5000,
    n_bins: int = 10,
    n_clusters: int = 8,
    random_state: int = 0,
) -> EmbeddingReferenceArtifacts:
    """Fit PCA + PSI bins + k-means on reference embeddings only."""
    raw = subsample_rows(embeddings, max_ref_embeddings, random_state=random_state)
    n_samples, n_features = raw.shape
    k = int(min(n_components, n_samples, n_features))
    if k < 1:
        raise ValueError("Need at least one embedding row/feature for PCA")

    pca = PCA(n_components=k, random_state=random_state)
    projected = np.asarray(pca.fit_transform(raw), dtype=np.float64)
    bin_edges = _psi_bin_edges(projected, n_bins=n_bins)

    n_clust = int(min(n_clusters, n_samples))
    if n_clust < 1:
        raise ValueError("Need at least one cluster")
    km = KMeans(n_clusters=n_clust, n_init=10, random_state=random_state)
    labels = km.fit_predict(projected)
    counts = np.bincount(labels, minlength=n_clust).astype(np.float64)

    return EmbeddingReferenceArtifacts(
        projected=projected,
        pca_mean=np.asarray(pca.mean_, dtype=np.float64),
        pca_components=np.asarray(pca.components_, dtype=np.float64),
        bin_edges=bin_edges,
        cluster_centers=np.asarray(km.cluster_centers_, dtype=np.float64),
        cluster_counts=counts,
        n_components=k,
        n_bins=int(n_bins),
        n_clusters=n_clust,
    )


def transform_embeddings(
    embeddings: np.ndarray,
    *,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
) -> np.ndarray:
    """Project raw embeddings with a frozen PCA (no refit)."""
    z = np.asarray(embeddings, dtype=np.float64)
    mean = np.asarray(pca_mean, dtype=np.float64).reshape(-1)
    components = np.asarray(pca_components, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError("embeddings must be 2-D (N, d)")
    if z.shape[1] != mean.shape[0]:
        raise ValueError(f"embedding dim {z.shape[1]} != PCA mean dim {mean.shape[0]}")
    if components.ndim != 2 or components.shape[1] != mean.shape[0]:
        raise ValueError("pca_components must be (k, d)")
    return (z - mean) @ components.T


def assign_clusters(
    projected: np.ndarray,
    cluster_centers: np.ndarray,
) -> np.ndarray:
    """Nearest-center hard assignment (same space as validate k-means)."""
    x = np.asarray(projected, dtype=np.float64)
    centers = np.asarray(cluster_centers, dtype=np.float64)
    if x.ndim != 2 or centers.ndim != 2:
        raise ValueError("projected and cluster_centers must be 2-D")
    if x.shape[1] != centers.shape[1]:
        raise ValueError("projected dim must match cluster_centers dim")
    # Squared Euclidean to each center.
    d2 = (
        (x**2).sum(axis=1, keepdims=True)
        - 2.0 * x @ centers.T
        + (centers**2).sum(axis=1)
    )
    return np.argmin(d2, axis=1).astype(np.int64)


def _psi_bin_edges(projected: np.ndarray, *, n_bins: int) -> np.ndarray:
    """Per-dim linspace edges from reference min/max (with tiny pad)."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    z = np.asarray(projected, dtype=np.float64)
    k = z.shape[1]
    edges = np.empty((k, n_bins + 1), dtype=np.float64)
    for dim in range(k):
        lo = float(z[:, dim].min())
        hi = float(z[:, dim].max())
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise ValueError("projected embeddings contain non-finite values")
        if hi <= lo:
            hi = lo + 1e-6
        pad = 1e-6 * (hi - lo)
        edges[dim] = np.linspace(lo - pad, hi + pad, n_bins + 1)
    return edges


def save_embedding_reference(
    output_dir: Path | str,
    artifacts: EmbeddingReferenceArtifacts,
    *,
    embedding_model_uri: str | None = None,
) -> dict[str, str]:
    """Write embedding drift reference files; return name → path."""
    from models.optimization.formats import write_json

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    emb_path = output_dir / "reference_embeddings.npy"
    np.save(emb_path, artifacts.projected)

    pca_path = output_dir / "pca.npz"
    np.savez(
        pca_path,
        mean_=artifacts.pca_mean,
        components_=artifacts.pca_components,
        n_components=np.asarray(artifacts.n_components),
    )

    bins_path = output_dir / "embedding_psi_bins.json"
    write_json(
        bins_path,
        {
            "n_components": artifacts.n_components,
            "n_bins": artifacts.n_bins,
            "bin_edges": artifacts.bin_edges.tolist(),
        },
    )

    centers_path = output_dir / "cluster_centers.npy"
    np.save(centers_path, artifacts.cluster_centers)

    counts_path = output_dir / "cluster_counts.json"
    write_json(
        counts_path,
        {
            "n_clusters": artifacts.n_clusters,
            "counts": artifacts.cluster_counts.astype(int).tolist(),
        },
    )

    meta_path = output_dir / "embedding_reference.json"
    meta: dict[str, Any] = {
        "n_samples": int(artifacts.projected.shape[0]),
        "n_components": artifacts.n_components,
        "n_bins": artifacts.n_bins,
        "n_clusters": artifacts.n_clusters,
        "embedding_dim": int(artifacts.pca_mean.shape[0]),
    }
    if embedding_model_uri:
        meta["embedding_model_uri"] = embedding_model_uri
    write_json(meta_path, meta)

    return {
        "reference_embeddings": str(emb_path),
        "pca": str(pca_path),
        "embedding_psi_bins": str(bins_path),
        "cluster_centers": str(centers_path),
        "cluster_counts": str(counts_path),
        "embedding_reference": str(meta_path),
    }


def load_pca(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(mean_, components_)`` from ``pca.npz``."""
    data = np.load(path)
    return (
        np.asarray(data["mean_"], dtype=np.float64),
        np.asarray(data["components_"], dtype=np.float64),
    )


def load_embedding_reference_dir(root: Path) -> dict[str, Any]:
    """Load embedding artifacts from a validate metrics directory."""
    import json

    emb = np.load(_find(root, "reference_embeddings.npy"))
    mean, components = load_pca(_find(root, "pca.npz"))
    bins = json.loads(_find(root, "embedding_psi_bins.json").read_text())
    centers = np.load(_find(root, "cluster_centers.npy"))
    counts_payload = json.loads(_find(root, "cluster_counts.json").read_text())
    return {
        "projected": np.asarray(emb, dtype=np.float64),
        "pca_mean": mean,
        "pca_components": components,
        "bin_edges": np.asarray(bins["bin_edges"], dtype=np.float64),
        "cluster_centers": np.asarray(centers, dtype=np.float64),
        "cluster_counts": np.asarray(counts_payload["counts"], dtype=np.float64),
    }


def _find(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_file():
        return direct
    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name!r} not found under {root}")
    return matches[0]
