"""Locate and load validate-run drift reference artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from models.mlflow_tracking.lineage import STAGE_VALIDATE
from models.mlflow_tracking.registry import download_model_artifacts
from models.mlflow_tracking.resolve import model_uris_match
from models.mlflow_tracking.search import RunSummary, search_runs_by_stage
from models.mlflow_tracking.settings import MlflowSettings
from models.validation.drift import predicted_counts_from_confusion
from models.validation.embeddings import load_embedding_reference_dir


@dataclass(frozen=True)
class DriftReference:
    """Reference distribution from a passing validate run."""

    run_id: str
    # Prediction-score reference (secondary / legacy).
    bin_edges: np.ndarray | None = None
    hist_counts: np.ndarray | None = None
    predicted_label_counts: np.ndarray | None = None
    scores: np.ndarray | None = None
    candidate_model_uri: str | None = None
    # Embedding reference (primary).
    projected: np.ndarray | None = None
    pca_mean: np.ndarray | None = None
    pca_components: np.ndarray | None = None
    embedding_bin_edges: np.ndarray | None = None
    cluster_centers: np.ndarray | None = None
    cluster_counts: np.ndarray | None = None

    @property
    def has_embeddings(self) -> bool:
        """True when PCA + projected reference are present."""
        return (
            self.projected is not None
            and self.pca_mean is not None
            and self.pca_components is not None
            and self.embedding_bin_edges is not None
            and self.cluster_centers is not None
            and self.cluster_counts is not None
        )

    @property
    def has_prediction_scores(self) -> bool:
        """True when confidence histogram reference is present."""
        return (
            self.bin_edges is not None
            and self.hist_counts is not None
            and self.predicted_label_counts is not None
        )


def find_latest_passing_validate_run(
    *,
    candidate_model_uri: str | None = None,
    embedding_model_uri: str | None = None,
    settings: MlflowSettings | None = None,
) -> RunSummary:
    """Return the newest validate run with ``validation_passed == 1``.

    Prefer ``tags.embedding_model_uri`` when set (drift embedder identity).
    Fall back to ``candidate_model_uri`` for older classify validates that
    embedded with the checkpoint under test.
    """
    emb_target = embedding_model_uri.strip() if embedding_model_uri else None
    cand_target = candidate_model_uri.strip() if candidate_model_uri else None
    for run in search_runs_by_stage(STAGE_VALIDATE, settings=settings):
        if run.metrics.get("validation_passed", 0.0) != 1.0:
            continue
        if emb_target is not None:
            tagged_emb = (run.tags.get("embedding_model_uri") or "").strip()
            tagged_cand = (
                run.tags.get("candidate_model_uri")
                or run.params.get("model_uri", "")
                or ""
            ).strip()
            # Match explicit embedder tag, or legacy runs that embedded the
            # candidate itself without a separate embedding_model_uri tag.
            # Alias URIs (models:/name/production_ready) must match concrete
            # validate tags (models:/name/<ver>).
            if tagged_emb:
                if not model_uris_match(tagged_emb, emb_target, settings=settings):
                    continue
            elif not tagged_cand or not model_uris_match(
                tagged_cand, emb_target, settings=settings
            ):
                continue
        elif cand_target is not None:
            tagged = (
                run.tags.get("candidate_model_uri")
                or run.params.get("model_uri", "")
                or ""
            ).strip()
            if not tagged or not model_uris_match(
                tagged, cand_target, settings=settings
            ):
                continue
        return run
    detail = []
    if emb_target:
        detail.append(f"embedding_model_uri={emb_target!r}")
    if cand_target:
        detail.append(f"candidate_model_uri={cand_target!r}")
    raise FileNotFoundError(
        "No passing stage=validate run found"
        + (f" for {', '.join(detail)}" if detail else "")
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _find_file(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_file():
        return direct
    matches = list(root.rglob(name))
    return matches[0] if matches else None


def load_reference_from_run(
    run_id: str,
    *,
    dst_dir: Path,
    settings: MlflowSettings | None = None,
) -> DriftReference:
    """Download validate metrics artifacts and parse drift references."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    local = download_model_artifacts(
        f"runs:/{run_id}/metrics",
        dst_path=dst_dir / run_id,
        settings=settings,
    )
    root = Path(local)

    bin_edges = hist_counts = label_counts = scores = None
    hist_path = _find_file(root, "score_histogram.json")
    if hist_path is not None:
        hist = _load_json(hist_path)
        bin_edges = np.asarray(hist["bin_edges"], dtype=np.float64)
        hist_counts = np.asarray(hist["counts"], dtype=np.float64)
        if "predicted_label_counts" in hist:
            label_counts = np.asarray(hist["predicted_label_counts"], dtype=np.float64)
        else:
            cm_path = _find_file(root, "confusion_matrix.json")
            if cm_path is None:
                raise FileNotFoundError(
                    "predicted_label_counts missing and no confusion_matrix.json"
                )
            cm_payload = _load_json(cm_path)
            label_counts = predicted_counts_from_confusion(
                cm_payload["confusion_matrix"]
            )
        if "scores" in hist and hist["scores"] is not None:
            scores = np.asarray(hist["scores"], dtype=np.float64).reshape(-1)

    projected = pca_mean = pca_components = emb_edges = None
    centers = cluster_counts = None
    if _find_file(root, "pca.npz") is not None:
        emb = load_embedding_reference_dir(root)
        projected = emb["projected"]
        pca_mean = emb["pca_mean"]
        pca_components = emb["pca_components"]
        emb_edges = emb["bin_edges"]
        centers = emb["cluster_centers"]
        cluster_counts = emb["cluster_counts"]

    if projected is None and bin_edges is None:
        raise FileNotFoundError(
            f"No embedding or score_histogram drift reference under {root}"
        )

    return DriftReference(
        run_id=run_id,
        bin_edges=bin_edges,
        hist_counts=hist_counts,
        predicted_label_counts=label_counts,
        scores=scores,
        projected=projected,
        pca_mean=pca_mean,
        pca_components=pca_components,
        embedding_bin_edges=emb_edges,
        cluster_centers=centers,
        cluster_counts=cluster_counts,
    )


def resolve_drift_reference(
    *,
    reference_run_id: str | None,
    candidate_model_uri: str | None = None,
    embedding_model_uri: str | None = None,
    dst_dir: Path,
    settings: MlflowSettings | None = None,
) -> DriftReference:
    """Load reference from an explicit run id or the latest passing validate."""
    if reference_run_id:
        run_id = reference_run_id
        uri = candidate_model_uri
    else:
        run = find_latest_passing_validate_run(
            candidate_model_uri=candidate_model_uri,
            embedding_model_uri=embedding_model_uri,
            settings=settings,
        )
        run_id = run.run_id
        uri = run.tags.get("candidate_model_uri")
    ref = load_reference_from_run(run_id, dst_dir=dst_dir, settings=settings)
    return DriftReference(
        run_id=ref.run_id,
        bin_edges=ref.bin_edges,
        hist_counts=ref.hist_counts,
        predicted_label_counts=ref.predicted_label_counts,
        candidate_model_uri=uri,
        scores=ref.scores,
        projected=ref.projected,
        pca_mean=ref.pca_mean,
        pca_components=ref.pca_components,
        embedding_bin_edges=ref.embedding_bin_edges,
        cluster_centers=ref.cluster_centers,
        cluster_counts=ref.cluster_counts,
    )
