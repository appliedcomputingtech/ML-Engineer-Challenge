"""Drift pipeline: load reference → embed/score current → evaluate → log."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import softmax

from models.architectures.efficientnet import EfficientNetModel
from models.architectures.resnet import ResNetModel
from models.job_lineage import persist_job_end, persist_job_resolved, persist_job_start
from models.mlflow_tracking.lineage import MODEL_TYPE_CLASSIFICATION
from models.mlflow_tracking.resolve import resolve_optimize_checkpoint
from models.mlflow_tracking.settings import MlflowSettings
from models.mlflow_tracking.stage_runs import DriftRunSpec, log_drift_run
from models.optimization.formats import write_json
from models.training.git_state import GitState
from models.validation.classify_eval import (
    build_eval_loader,
    collect_pytorch_logits_and_embeddings,
    resolve_device,
)
from models.validation.config import ValidateEvalConfig
from models.validation.drift import (
    combine_drift_evaluations,
    evaluate_drift,
    evaluate_embedding_drift,
)
from models.validation.drift_config import (
    DriftConfig,
    DriftModelConfig,
    embedding_model_identity,
)
from models.validation.drift_reference import (
    DriftReference,
    load_reference_from_run,
    resolve_drift_reference,
)
from models.validation.embeddings import (
    assign_clusters,
    fit_embedding_reference,
    save_embedding_reference,
    transform_embeddings,
)

_EMBEDDING_GATE_NAMES = {
    "psi_embedding",
    "ks_embedding",
    "chi_square_clusters",
}
_PREDICTION_GATE_NAMES = {
    "psi_confidence",
    "ks_confidence",
    "chi_square_pred_labels",
}


def _load_torch_classifier(
    model_cfg: DriftModelConfig,
    *,
    device: torch.device,
    settings: MlflowSettings | None,
    work_dir: Path,
) -> tuple[torch.nn.Module, str]:
    """Build a classifier backbone for embedding / prediction.

    Returns ``(model, identity)``.
    """
    identity = embedding_model_identity(model_cfg)
    common = {
        "variant": model_cfg.variant,
        "num_classes": int(model_cfg.num_classes),
        "device": device,
    }
    builder = ResNetModel if model_cfg.architecture == "resnet" else EfficientNetModel

    if model_cfg.weights_path:
        path = Path(model_cfg.weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"weights_path not found: {path}")
        model = builder(pretrained=False, weights_path=str(path), **common)
        return model, identity

    if model_cfg.model_id or model_cfg.mlflow_model_uri or model_cfg.mlflow_model_name:
        resolved = resolve_optimize_checkpoint(
            weights_path=None,
            download_dir=work_dir / "checkpoint",
            model_id=model_cfg.model_id,
            mlflow_model_uri=model_cfg.mlflow_model_uri,
            mlflow_model_name=model_cfg.mlflow_model_name,
            mlflow_model_version=model_cfg.mlflow_model_version,
            mlflow_model_alias=model_cfg.mlflow_model_alias,
            settings=settings,
        )
        model = builder(pretrained=False, weights_path=resolved.weights_path, **common)
        return model, resolved.model_uri or identity

    if model_cfg.pretrained:
        model = builder(pretrained=True, weights_path=None, **common)
        return model, identity

    raise ValueError(
        "model requires mlflow identity, weights_path, or pretrained: true"
    )


def _embed_eval(
    model: torch.nn.Module,
    eval_cfg: ValidateEvalConfig,
    device: torch.device,
    *,
    collect_logits: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return ``(embeddings, confidences, predictions)`` from an eval loader."""
    loader = build_eval_loader(eval_cfg)
    _y, logits, emb = collect_pytorch_logits_and_embeddings(
        model,
        loader,
        device,
        max_batches=eval_cfg.max_batches,
        collect_embeddings=True,
    )
    scores = preds = None
    if collect_logits:
        probs = softmax(logits, axis=1)
        scores = probs.max(axis=1)
        preds = probs.argmax(axis=1).astype(np.int64)
    return (
        None if emb is None else np.asarray(emb, dtype=np.float64),
        scores,
        preds,
    )


def _bootstrap_embedding_reference(
    *,
    model: torch.nn.Module,
    eval_cfg: ValidateEvalConfig,
    device: torch.device,
    output_dir: Path,
    embedding_model_uri: str,
    embedding_kwargs: dict[str, Any] | None = None,
) -> DriftReference:
    """Fit PCA on ``eval_cfg`` with ``model`` and persist local artifacts."""
    emb, _scores, _preds = _embed_eval(model, eval_cfg, device, collect_logits=False)
    if emb is None or emb.size == 0:
        raise RuntimeError("reference.eval produced no embeddings")
    kwargs = embedding_kwargs or {}
    artifacts = fit_embedding_reference(emb, **kwargs)
    save_embedding_reference(
        output_dir / "bootstrap_reference",
        artifacts,
        embedding_model_uri=embedding_model_uri,
    )
    return DriftReference(
        run_id="bootstrap",
        projected=artifacts.projected,
        pca_mean=artifacts.pca_mean,
        pca_components=artifacts.pca_components,
        embedding_bin_edges=artifacts.bin_edges,
        cluster_centers=artifacts.cluster_centers,
        cluster_counts=artifacts.cluster_counts,
        candidate_model_uri=None,
    )


def run_drift(
    config: DriftConfig,
    *,
    settings: MlflowSettings | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Execute drift detection; never moves registry aliases."""
    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = persist_job_start(
        config, stage="drift", git=git, reproducible=reproducible
    )
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    extra_files: list[Path] = []
    for maybe in (
        config.current.embeddings_path,
        config.current.scores_path,
        config.current.predictions_path,
        getattr(config.embedding_model, "weights_path", None)
        if config.embedding_model
        else None,
        getattr(config.prediction_model, "weights_path", None)
        if config.prediction_model
        else None,
    ):
        if maybe:
            extra_files.append(Path(str(maybe)))
    try:
        summary = _run_drift_body(
            config,
            output_dir=output_dir,
            handle=handle,
            settings=settings,
            extra_files=extra_files,
        )
        return summary
    except BaseException as exc:
        error = exc
        raise
    finally:
        persist_job_end(
            output_dir,
            handle=handle,
            summary=summary,
            error=error,
            artifact_roots=[output_dir],
            extra_files=extra_files,
        )


def _run_drift_body(
    config: DriftConfig,
    *,
    output_dir: Path,
    handle,
    settings: MlflowSettings | None,
    extra_files: list[Path],
) -> dict[str, Any]:
    """Load the reference window, score drift, and write the report."""
    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "drift_config.yml")

    work = output_dir / "mlflow_drift"
    work.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.experiment.device)

    emb_identity = (
        embedding_model_identity(config.embedding_model)
        if config.embedding_model is not None
        else None
    )
    pred_identity = (
        embedding_model_identity(config.prediction_model)
        if config.prediction_model is not None
        else None
    )
    persist_job_resolved(
        handle,
        config,
        extra={
            "embedding_model_uri": emb_identity,
            "prediction_model_uri": pred_identity,
        },
    )
    emb_model: torch.nn.Module | None = None
    pred_model: torch.nn.Module | None = None

    def _ensure_embedding_model() -> torch.nn.Module:
        nonlocal emb_model, emb_identity
        if emb_model is not None:
            return emb_model
        if config.embedding_model is None:
            raise RuntimeError("embedding_model is required to embed images")
        emb_model, emb_identity = _load_torch_classifier(
            config.embedding_model,
            device=device,
            settings=settings,
            work_dir=work / "embedding_model",
        )
        return emb_model

    def _ensure_prediction_model() -> torch.nn.Module:
        nonlocal pred_model, pred_identity
        if pred_model is not None:
            return pred_model
        if (
            config.prediction_model is not None
            and config.embedding_model is config.prediction_model
        ):
            pred_model = _ensure_embedding_model()
            pred_identity = emb_identity
            return pred_model
        if config.prediction_model is None:
            raise RuntimeError("prediction_model/model is required to score images")
        pred_model, pred_identity = _load_torch_classifier(
            config.prediction_model,
            device=device,
            settings=settings,
            work_dir=work / "prediction_model",
        )
        return pred_model

    reference: DriftReference | None = None
    if config.reference_run_id:
        reference = load_reference_from_run(
            config.reference_run_id,
            dst_dir=work / "reference",
            settings=settings,
        )
    else:
        try:
            reference = resolve_drift_reference(
                reference_run_id=None,
                candidate_model_uri=pred_identity,
                embedding_model_uri=emb_identity,
                dst_dir=work / "reference",
                settings=settings,
            )
        except FileNotFoundError:
            reference = None

    if reference is None and config.reference.eval is not None:
        if emb_identity is None:
            raise RuntimeError("reference.eval bootstrap requires embedding_model")
        reference = _bootstrap_embedding_reference(
            model=_ensure_embedding_model(),
            eval_cfg=config.reference.eval,
            device=device,
            output_dir=output_dir,
            embedding_model_uri=emb_identity,
        )

    if reference is None:
        # Prediction-only path may still work with score histogram from validate.
        if config.reference_run_id is None and pred_identity:
            try:
                reference = resolve_drift_reference(
                    reference_run_id=None,
                    candidate_model_uri=pred_identity,
                    embedding_model_uri=None,
                    dst_dir=work / "reference",
                    settings=settings,
                )
            except FileNotFoundError as exc:
                raise RuntimeError(
                    "No drift reference found. Pass reference_run_id, ensure a "
                    "passing validate tagged with embedding_model_uri, or set "
                    "reference.eval to bootstrap."
                ) from exc
        else:
            raise RuntimeError(
                "No drift reference found. Pass reference_run_id, ensure a "
                "passing validate tagged with embedding_model_uri, or set "
                "reference.eval to bootstrap."
            )

    use_embeddings = reference.has_embeddings
    use_prediction = reference.has_prediction_scores and (
        config.include_prediction_drift or not use_embeddings
    )
    if not use_embeddings and not use_prediction:
        raise RuntimeError("Reference has neither embedding nor score artifacts")

    # --- current window ---
    emb_raw: np.ndarray | None = None
    scores: np.ndarray | None = None
    preds: np.ndarray | None = None
    current = config.current

    if current.embeddings_path:
        emb_raw = np.asarray(np.load(current.embeddings_path), dtype=np.float64)
        if emb_raw.ndim != 2:
            raise ValueError("embeddings_path must be 2-D (N, d)")

    if current.scores_path and current.predictions_path:
        scores = np.asarray(np.load(current.scores_path), dtype=np.float64).reshape(-1)
        preds = np.asarray(np.load(current.predictions_path), dtype=np.int64).reshape(
            -1
        )

    if current.eval is not None:
        need_emb = use_embeddings and emb_raw is None
        need_pred = use_prediction and scores is None
        if need_emb:
            model = _ensure_embedding_model()
            same_pred = (
                need_pred
                and config.prediction_model is not None
                and config.embedding_model is config.prediction_model
            )
            emb_raw, emb_scores, emb_preds = _embed_eval(
                model,
                current.eval,
                device,
                collect_logits=same_pred,
            )
            if same_pred:
                scores, preds = emb_scores, emb_preds
        if need_pred and scores is None:
            _e, scores, preds = _embed_eval(
                _ensure_prediction_model(),
                current.eval,
                device,
                collect_logits=True,
            )

    parts = []
    n_current = 0
    bootstrap_paths: dict[str, str] = {}

    if use_embeddings:
        if emb_raw is None:
            raise RuntimeError(
                "Embedding reference present but current window has no embeddings"
            )
        assert reference.pca_mean is not None
        assert reference.pca_components is not None
        assert reference.projected is not None
        assert reference.embedding_bin_edges is not None
        assert reference.cluster_centers is not None
        assert reference.cluster_counts is not None

        if current.embeddings_path and current.embeddings_projected:
            projected = emb_raw
        else:
            projected = transform_embeddings(
                emb_raw,
                pca_mean=reference.pca_mean,
                pca_components=reference.pca_components,
            )
        cluster_ids = assign_clusters(projected, reference.cluster_centers)
        cur_cluster_counts = np.bincount(
            cluster_ids, minlength=int(reference.cluster_counts.size)
        ).astype(np.float64)
        parts.append(
            evaluate_embedding_drift(
                reference_projected=reference.projected,
                current_projected=projected,
                bin_edges=reference.embedding_bin_edges,
                reference_cluster_counts=reference.cluster_counts,
                current_cluster_counts=cur_cluster_counts,
                thresholds=config.thresholds,
            )
        )
        n_current = int(projected.shape[0])

    if use_prediction:
        if scores is None or preds is None:
            raise RuntimeError(
                "Prediction drift enabled but current window has no scores/preds"
            )
        assert reference.hist_counts is not None
        assert reference.bin_edges is not None
        assert reference.predicted_label_counts is not None
        parts.append(
            evaluate_drift(
                reference_hist_counts=reference.hist_counts,
                reference_bin_edges=reference.bin_edges,
                reference_label_counts=reference.predicted_label_counts,
                current_scores=scores,
                current_predictions=preds,
                thresholds=config.thresholds,
                reference_scores=reference.scores,
            )
        )
        n_current = max(n_current, int(scores.size))

    gate_names = set(_EMBEDDING_GATE_NAMES) if use_embeddings else set()
    if use_prediction and (config.gate_on_prediction_drift or not use_embeddings):
        gate_names |= _PREDICTION_GATE_NAMES
    if not use_embeddings:
        gate_names = set(_PREDICTION_GATE_NAMES)

    evaluation = combine_drift_evaluations(*parts, gate_names=gate_names)

    # If we bootstrapped, upload those artifacts with the drift run.
    if reference.run_id == "bootstrap":
        boot_dir = output_dir / "bootstrap_reference"
        for name in (
            "reference_embeddings.npy",
            "pca.npz",
            "embedding_psi_bins.json",
            "cluster_centers.npy",
            "cluster_counts.json",
            "embedding_reference.json",
        ):
            p = boot_dir / name
            if p.is_file():
                bootstrap_paths[name] = str(p)

    summary: dict[str, Any] = {
        "experiment": config.experiment.name,
        "reference_run_id": reference.run_id,
        "embedding_model_uri": emb_identity,
        "prediction_model_uri": pred_identity,
        "mode": (
            "embedding+prediction"
            if use_embeddings and use_prediction
            else ("embedding" if use_embeddings else "prediction")
        ),
        "thresholds": {
            "max_psi": config.thresholds.max_psi,
            "alpha": config.thresholds.alpha,
            "max_ks_frac_failed": config.thresholds.max_ks_frac_failed,
        },
        "include_prediction_drift": use_prediction,
        "gate_on_prediction_drift": config.gate_on_prediction_drift,
        "n_current": n_current,
        "drift_detected": int(evaluation.drift_detected),
        **evaluation.as_dict(),
    }
    report_path = output_dir / "drift_report.json"
    write_json(report_path, summary)

    mlflow_metrics: dict[str, float] = {
        "drift_detected": float(int(evaluation.drift_detected)),
        "n_current": float(n_current),
    }
    for test in evaluation.tests:
        mlflow_metrics[f"{test.name}_statistic"] = float(test.statistic)
        mlflow_metrics[f"{test.name}_failed"] = float(int(test.failed))
        if test.pvalue is not None:
            mlflow_metrics[f"{test.name}_pvalue"] = float(test.pvalue)

    arch = (
        config.embedding_model.architecture
        if config.embedding_model
        else (
            config.prediction_model.architecture
            if config.prediction_model
            else "efficientnet"
        )
    )
    variant = (
        config.embedding_model.variant
        if config.embedding_model
        else (
            config.prediction_model.variant
            if config.prediction_model
            else "efficientnet_b0"
        )
    )

    artifact_list: list[tuple[Path, str]] = [(report_path, "metrics")]
    for path in bootstrap_paths.values():
        artifact_list.append((Path(path), "metrics"))

    tracking = log_drift_run(
        DriftRunSpec(
            experiment_name=config.experiment.name,
            model_type=MODEL_TYPE_CLASSIFICATION,
            architecture=arch,
            variant=variant,
            params={
                "reference_run_id": reference.run_id,
                "embedding_model_uri": emb_identity,
                "prediction_model_uri": pred_identity,
                "max_psi": config.thresholds.max_psi,
                "alpha": config.thresholds.alpha,
                "max_ks_frac_failed": config.thresholds.max_ks_frac_failed,
                "mode": summary["mode"],
            },
            metrics=mlflow_metrics,
            artifacts=artifact_list,
            config_path=config.source_path,
            candidate_model_uri=pred_identity,
            embedding_model_uri=emb_identity,
            dataset_name=(
                config.current.eval.dataset.name if config.current.eval else None
            ),
            dataset_root=(
                config.current.eval.dataset.root if config.current.eval else None
            ),
            dataset_split=(
                config.current.eval.dataset.split if config.current.eval else None
            ),
            drift_detected=evaluation.drift_detected,
        ),
        settings=settings,
    )
    summary["mlflow_run_id"] = tracking.run_id
    write_json(report_path, summary)
    persist_job_resolved(
        handle,
        config,
        extra={
            "embedding_model_uri": emb_identity,
            "prediction_model_uri": pred_identity,
            "reference_run_id": reference.run_id,
        },
    )
    return summary
