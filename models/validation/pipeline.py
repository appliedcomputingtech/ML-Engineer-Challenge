"""Validate release-gate pipeline: resolve → score → gates → log → alias."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from models.job_lineage import (
    JobRunHandle,
    persist_job_end,
    persist_job_resolved,
    persist_job_start,
)
from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.resolve import resolve_optimize_checkpoint
from models.mlflow_tracking.settings import MlflowSettings
from models.mlflow_tracking.stage_runs import ValidateRunSpec, log_validate_run
from models.training.git_state import GitState
from models.validation.artifacts import (
    download_export_artifact,
    find_optimize_run_for_model,
    metric_from_optimize_run,
)
from models.validation.classify_eval import (
    build_eval_loader,
    collect_pytorch_logits_and_embeddings,
    evaluate_onnx_classifier,
    load_classifier_from_checkpoint,
    resolve_device,
)
from models.validation.config import (
    ClassifyValidateConfig,
    DetectValidateConfig,
    ValidateConfig,
    artifact_export_filename,
)
from models.validation.detect_eval import (
    evaluate_onnx_detector,
    evaluate_pytorch_detector,
)
from models.validation.gates import evaluate_gates
from models.validation.metrics import (
    CLASSIFICATION_SCALAR_KEYS,
    DETECTION_SCALAR_KEYS,
    LATENCY_MS_CPU,
    MAP50_95,
    MAP50_95_DROP,
    SIZE_MB,
    TOP1,
    TOP1_DROP,
    VALIDATION_PASSED,
    compute_classification_metrics,
    scalar_metrics,
)
from models.validation.report import write_validation_reports


def _flatten_for_gates(
    *,
    primary: dict[str, Any],
    drops: dict[str, float],
    runtime: dict[str, float],
) -> dict[str, Any]:
    flat = dict(primary)
    flat.update(drops)
    flat.update(runtime)
    return flat


def _run_classify(
    config: ClassifyValidateConfig,
    weights_path: Path,
    *,
    model_uri: str | None,
    settings: MlflowSettings | None,
    work_dir: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, float],
    dict[str, float],
    np.ndarray | None,
]:
    """Score classify artifacts; optionally return penultimate embeddings."""
    loader = build_eval_loader(config.eval)
    artifact_metrics: dict[str, dict[str, Any]] = {}
    device = resolve_device(config.experiment.device)
    model = load_classifier_from_checkpoint(
        architecture=config.model.architecture,
        variant=config.model.variant,
        num_classes=int(config.model.num_classes),
        weights_path=weights_path,
        device=device,
    )
    want_emb = bool(config.embedding_reference.enabled)
    _y_true, logits, embeddings = collect_pytorch_logits_and_embeddings(
        model,
        loader,
        device,
        max_batches=config.eval.max_batches,
        collect_embeddings=want_emb,
    )
    pytorch = compute_classification_metrics(_y_true, logits)
    artifact_metrics["pytorch"] = pytorch
    baseline_top1 = float(pytorch[TOP1])
    if embeddings is not None:
        embeddings = np.asarray(embeddings, dtype=np.float64)

    drops: dict[str, float] = {}
    runtime: dict[str, float] = {}
    export_artifacts = [a for a in config.artifacts if a != "pytorch"]

    optimize_run = None
    if export_artifacts:
        if not model_uri:
            raise FileNotFoundError(
                "Resolved model_uri is required to locate optimize exports"
            )
        optimize_run = find_optimize_run_for_model(model_uri, settings=settings)
        if optimize_run is None:
            raise FileNotFoundError(
                f"No optimize run found for {model_uri!r}; cannot score exports"
            )

    for artifact in export_artifacts:
        filename = artifact_export_filename(artifact)
        if filename is None or optimize_run is None:
            continue
        local = download_export_artifact(
            optimize_run.run_id,
            filename,
            dst_dir=work_dir / "exports",
            settings=settings,
        )
        metrics = evaluate_onnx_classifier(config, local, loader=loader)
        artifact_metrics[artifact] = metrics
        drop = baseline_top1 - float(metrics[TOP1])
        drops[f"{artifact}_{TOP1_DROP}"] = drop
        drops[TOP1_DROP] = max(float(drops.get(TOP1_DROP, drop)), drop)

        stem = filename.replace(".", "_")
        size = metric_from_optimize_run(optimize_run, stem=stem, key=SIZE_MB)
        lat = metric_from_optimize_run(optimize_run, stem=stem, key=LATENCY_MS_CPU)
        if size is not None:
            runtime[f"{stem}__{SIZE_MB}"] = size
            if artifact == "onnx":
                runtime[SIZE_MB] = size
        if lat is not None:
            runtime[f"{stem}__{LATENCY_MS_CPU}"] = lat
            if artifact == "onnx":
                runtime[LATENCY_MS_CPU] = lat

    return artifact_metrics, drops, runtime, embeddings


def _run_detect(
    config: DetectValidateConfig,
    weights_path: Path,
    *,
    model_uri: str | None,
    settings: MlflowSettings | None,
    work_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, float]]:
    artifact_metrics: dict[str, dict[str, Any]] = {}
    pytorch = evaluate_pytorch_detector(config, weights_path)
    artifact_metrics["pytorch"] = pytorch
    baseline_map = float(pytorch[MAP50_95])

    drops: dict[str, float] = {}
    runtime: dict[str, float] = {}
    export_artifacts = [a for a in config.artifacts if a != "pytorch"]

    optimize_run = None
    if export_artifacts:
        if not model_uri:
            raise FileNotFoundError(
                "Resolved model_uri is required to locate optimize exports"
            )
        optimize_run = find_optimize_run_for_model(model_uri, settings=settings)
        if optimize_run is None:
            raise FileNotFoundError(
                f"No optimize run found for {model_uri!r}; cannot score exports"
            )

    for artifact in export_artifacts:
        filename = artifact_export_filename(artifact)
        if filename is None or optimize_run is None:
            continue
        local = download_export_artifact(
            optimize_run.run_id,
            filename,
            dst_dir=work_dir / "exports",
            settings=settings,
        )
        metrics = evaluate_onnx_detector(config, local)
        artifact_metrics[artifact] = metrics
        drop = baseline_map - float(metrics[MAP50_95])
        drops[f"{artifact}_{MAP50_95_DROP}"] = drop
        drops[MAP50_95_DROP] = max(float(drops.get(MAP50_95_DROP, drop)), drop)

        stem = filename.replace(".", "_")
        size = metric_from_optimize_run(optimize_run, stem=stem, key=SIZE_MB)
        lat = metric_from_optimize_run(optimize_run, stem=stem, key=LATENCY_MS_CPU)
        if size is not None:
            runtime[f"{stem}__{SIZE_MB}"] = size
            if artifact == "onnx":
                runtime[SIZE_MB] = size
        if lat is not None:
            runtime[f"{stem}__{LATENCY_MS_CPU}"] = lat
            if artifact == "onnx":
                runtime[LATENCY_MS_CPU] = lat

    return artifact_metrics, drops, runtime


def run_validate(
    config: ValidateConfig,
    *,
    settings: MlflowSettings | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Execute the validate release gate for ``config``.

    Returns:
        Summary dict including ``validation_passed``, gate failures, paths,
        and MLflow identifiers.
    """
    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = persist_job_start(
        config, stage="validate", git=git, reproducible=reproducible
    )
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    weights_path: Path | None = None
    try:
        summary = _run_validate_body(
            config,
            output_dir=output_dir,
            handle=handle,
            settings=settings,
        )
        weights_path = Path(str(summary.get("resolved_weights_path") or ""))
        return summary
    except BaseException as exc:
        error = exc
        raise
    finally:
        extra = (
            [weights_path]
            if weights_path is not None and weights_path.is_file()
            else []
        )
        persist_job_end(
            output_dir,
            handle=handle,
            summary=summary,
            error=error,
            artifact_roots=[output_dir],
            extra_files=extra,
        )


def _run_validate_body(
    config: ValidateConfig,
    *,
    output_dir: Path,
    handle: JobRunHandle,
    settings: MlflowSettings | None,
) -> dict[str, Any]:
    """Score artifacts, write reports, log MLflow, and optionally promote."""
    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "validate_config.yml")

    work_dir = output_dir / "mlflow_validate"
    work_dir.mkdir(parents=True, exist_ok=True)

    resolved = resolve_optimize_checkpoint(
        weights_path=config.model.weights_path,
        download_dir=work_dir / "checkpoint",
        model_id=config.model.model_id,
        mlflow_model_uri=config.model.mlflow_model_uri,
        mlflow_model_name=config.model.mlflow_model_name,
        mlflow_model_version=config.model.mlflow_model_version,
        mlflow_model_alias=config.model.mlflow_model_alias,
        settings=settings,
    )
    persist_job_resolved(
        handle,
        config,
        extra={
            "weights_resolution": {
                "source": resolved.source,
                "weights_path": resolved.weights_path,
                "model_uri": resolved.model_uri,
                "source_run_id": resolved.source_run_id,
                "model_id": resolved.model_id,
            }
        },
    )

    weights_path = Path(resolved.weights_path)
    embeddings = None
    embedding_kwargs: dict[str, Any] | None = None
    if isinstance(config, DetectValidateConfig):
        model_type = MODEL_TYPE_DETECTION
        artifact_metrics, drops, runtime = _run_detect(
            config,
            weights_path,
            model_uri=resolved.model_uri,
            settings=settings,
            work_dir=work_dir,
        )
        scalar_keys = DETECTION_SCALAR_KEYS
    else:
        model_type = MODEL_TYPE_CLASSIFICATION
        artifact_metrics, drops, runtime, embeddings = _run_classify(
            config,
            weights_path,
            model_uri=resolved.model_uri,
            settings=settings,
            work_dir=work_dir,
        )
        scalar_keys = CLASSIFICATION_SCALAR_KEYS
        emb_cfg = config.embedding_reference
        if emb_cfg.enabled and embeddings is not None:
            embedding_kwargs = {
                "n_components": emb_cfg.n_components,
                "max_ref_embeddings": emb_cfg.max_ref_embeddings,
                "n_bins": emb_cfg.n_bins,
                "n_clusters": emb_cfg.n_clusters,
                "random_state": emb_cfg.random_state,
            }

    primary = artifact_metrics["pytorch"]
    gate_metrics = _flatten_for_gates(primary=primary, drops=drops, runtime=runtime)
    gate_result = evaluate_gates(gate_metrics, config.gates)
    validation_passed = bool(gate_result.passed)

    summary: dict[str, Any] = {
        "experiment": config.experiment.name,
        "model_uri": resolved.model_uri,
        "registered_name": resolved.registered_name,
        "version": resolved.version,
        "source_run_id": resolved.source_run_id,
        "artifacts_scored": list(artifact_metrics.keys()),
        "metrics": {
            name: scalar_metrics(payload, keys=scalar_keys)
            for name, payload in artifact_metrics.items()
        },
        "drops": drops,
        "runtime": runtime,
        "gates": {
            "passed": gate_result.passed,
            "failures": gate_result.failures,
            "checked": gate_result.checked,
            "thresholds": asdict(config.gates),
        },
        VALIDATION_PASSED: int(validation_passed),
    }

    # Persist embedding/PCA reference on every classify validate that collected
    # embeddings (pass or fail) so drift can still pin reference_run_id.
    # Classify validate embeddings are produced by the checkpoint under test;
    # tag that identity so drift can filter references by embedder.
    embedding_model_uri = resolved.model_uri if embedding_kwargs is not None else None
    report_paths = write_validation_reports(
        output_dir,
        summary=summary,
        artifact_metrics=artifact_metrics,
        embeddings=embeddings if embedding_kwargs is not None else None,
        embedding_kwargs=embedding_kwargs,
        embedding_model_uri=embedding_model_uri,
    )
    summary["reports"] = report_paths

    mlflow_metrics: dict[str, float] = {
        VALIDATION_PASSED: float(int(validation_passed)),
        **scalar_metrics(primary, keys=scalar_keys),
        **{k: float(v) for k, v in drops.items()},
        **{k: float(v) for k, v in runtime.items()},
    }

    dataset = config.eval.dataset
    tracking = log_validate_run(
        ValidateRunSpec(
            experiment_name=config.experiment.name,
            model_type=model_type,
            architecture=config.model.architecture,
            variant=config.model.variant,
            params={
                "model_uri": resolved.model_uri,
                "registered_name": resolved.registered_name,
                "version": resolved.version,
                "artifacts": ",".join(config.artifacts),
                "promote_production_ready": config.promote_production_ready,
                "image_size": config.eval.image_size,
                "batch_size": config.eval.batch_size,
            },
            metrics=mlflow_metrics,
            artifacts=[
                (path, "metrics")
                for path in report_paths.values()
                if Path(path).is_file()
            ],
            source_run_id=resolved.source_run_id,
            config_path=config.source_path,
            candidate_model_uri=resolved.model_uri,
            embedding_model_uri=embedding_model_uri,
            dataset_name=dataset.name,
            dataset_root=dataset.root,
            dataset_split=dataset.split,
            validation_passed=validation_passed,
        ),
        settings=settings,
    )
    summary["mlflow_run_id"] = tracking.run_id

    if validation_passed and config.promote_production_ready:
        model_id = getattr(resolved, "model_id", None)
        if not (model_id or (resolved.registered_name and resolved.version)):
            raise RuntimeError(
                "Cannot promote: model missing catalog model_id or "
                "registry identity (registered_name + version)"
            )
        # Postgres is the only alias SoT; MLflow is not updated.
        from models.db.catalog_models import promote_production_ready

        promoted = promote_production_ready(
            name=resolved.registered_name,
            artifact_uri=weights_path,
            mlflow_model_uri=resolved.model_uri,
            registry_version=resolved.version,
            model_id=model_id,
        )
        if promoted is None:
            raise RuntimeError(
                "Cannot promote: catalog DB disabled or no model_records row "
                "matched the candidate (Postgres is required for aliases)."
            )
        summary["model_id"] = promoted.model_id
        summary["production_ready_uri"] = promoted.catalog_uri
        summary["alias"] = promoted.alias

    summary["resolved_weights_path"] = str(weights_path)
    if resolved.model_id and "model_id" not in summary:
        summary["model_id"] = resolved.model_id
    return summary
