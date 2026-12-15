"""Regression pipeline: baseline validate metrics + candidate eval + budgets."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

from models.job_lineage import persist_job_end, persist_job_resolved, persist_job_start
from models.mlflow_tracking.lineage import (
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
)
from models.mlflow_tracking.resolve import (
    ResolvedCheckpoint,
    resolve_optimize_checkpoint,
)
from models.mlflow_tracking.settings import MlflowSettings
from models.mlflow_tracking.stage_runs import RegressionRunSpec, log_regression_run
from models.optimization.formats import write_json
from models.training.git_state import GitState
from models.validation.ab_config import ABModelSide
from models.validation.artifacts import (
    find_optimize_run_for_model,
    metric_from_optimize_run,
)
from models.validation.classify_eval import (
    build_eval_loader,
    collect_pytorch_logits,
    load_classifier_from_checkpoint,
    resolve_device,
)
from models.validation.detect_eval import evaluate_pytorch_detector
from models.validation.drift_reference import find_latest_passing_validate_run
from models.validation.metrics import (
    CLASSIFICATION_SCALAR_KEYS,
    DETECTION_SCALAR_KEYS,
    ECE,
    LATENCY_MS_CPU,
    MACRO_F1,
    MAP50_95,
    REGRESSION_PASSED,
    SIZE_MB,
    TOP1,
    compute_classification_metrics,
    scalar_metrics,
)
from models.validation.regression import evaluate_regression
from models.validation.regression_config import RegressionConfig


def _resolve_side(
    side: ABModelSide,
    *,
    download_dir: Path,
    settings: MlflowSettings | None,
) -> ResolvedCheckpoint:
    return resolve_optimize_checkpoint(
        weights_path=side.weights_path,
        download_dir=download_dir,
        model_id=side.model_id,
        mlflow_model_uri=side.mlflow_model_uri,
        mlflow_model_name=side.mlflow_model_name,
        mlflow_model_version=side.mlflow_model_version,
        mlflow_model_alias=side.mlflow_model_alias,
        settings=settings,
    )


def _quality_from_validate_run(
    model_uri: str,
    *,
    settings: MlflowSettings | None,
    keys: tuple[str, ...],
) -> tuple[dict[str, float], str]:
    """Load scalar metrics from the latest passing validate for ``model_uri``."""
    run = find_latest_passing_validate_run(
        candidate_model_uri=model_uri,
        settings=settings,
    )
    metrics = {
        key: float(run.metrics[key])
        for key in keys
        if key in run.metrics and run.metrics[key] is not None
    }
    return metrics, run.run_id


def _runtime_from_optimize(
    model_uri: str,
    *,
    settings: MlflowSettings | None,
) -> dict[str, float]:
    """Read fp32 ONNX size/latency from the newest optimize run for ``model_uri``."""
    run = find_optimize_run_for_model(model_uri, settings=settings)
    if run is None:
        return {}
    out: dict[str, float] = {}
    size = metric_from_optimize_run(run, stem="model_onnx", key=SIZE_MB)
    lat = metric_from_optimize_run(run, stem="model_onnx", key=LATENCY_MS_CPU)
    if size is not None:
        out[SIZE_MB] = size
    if lat is not None:
        out[LATENCY_MS_CPU] = lat
    return out


def _eval_candidate_classify(
    config: RegressionConfig,
    weights_path: str | Path,
) -> dict[str, float]:
    device = resolve_device(config.experiment.device)
    model = load_classifier_from_checkpoint(
        architecture=config.architecture,
        variant=config.variant,
        num_classes=int(config.num_classes),
        weights_path=weights_path,
        device=device,
    )
    loader = build_eval_loader(config.eval)
    y_true, logits = collect_pytorch_logits(
        model,
        loader,
        device,
        max_batches=config.eval.max_batches,
    )
    full = compute_classification_metrics(y_true, logits)
    return scalar_metrics(full, keys=CLASSIFICATION_SCALAR_KEYS)


def _eval_candidate_detect(
    config: RegressionConfig,
    weights_path: str | Path,
) -> dict[str, float]:
    from models.validation.config import (
        DetectValidateConfig,
        ValidateExperimentConfig,
        ValidateModelConfig,
    )

    detect_cfg = DetectValidateConfig(
        experiment=ValidateExperimentConfig(
            name=config.experiment.name,
            output_dir=config.experiment.output_dir,
            device=config.experiment.device,
        ),
        model=ValidateModelConfig(
            architecture=config.architecture,
            variant=config.variant,
            num_classes=config.num_classes,
        ),
        eval=config.eval,
        artifacts=["pytorch"],
    )
    full = evaluate_pytorch_detector(detect_cfg, weights_path)
    return scalar_metrics(full, keys=DETECTION_SCALAR_KEYS)


def run_regression(
    config: RegressionConfig,
    *,
    settings: MlflowSettings | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Execute performance regression vs production_ready; never moves aliases."""
    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = persist_job_start(
        config, stage="regression", git=git, reproducible=reproducible
    )
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    extra_files: list[Path] = []
    try:
        summary = _run_regression_body(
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


def _run_regression_body(
    config: RegressionConfig,
    *,
    output_dir: Path,
    handle,
    settings: MlflowSettings | None,
    extra_files: list[Path],
) -> dict[str, Any]:
    """Score the candidate, compare budgets, and write the report."""
    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "regression_config.yml")

    work = output_dir / "mlflow_regression"
    work.mkdir(parents=True, exist_ok=True)

    baseline = _resolve_side(
        config.baseline, download_dir=work / "baseline", settings=settings
    )
    candidate = _resolve_side(
        config.candidate, download_dir=work / "candidate", settings=settings
    )
    extra_files.extend(
        Path(path) for path in (baseline.weights_path, candidate.weights_path) if path
    )
    persist_job_resolved(
        handle,
        config,
        extra={
            "baseline_resolution": {
                "weights_path": baseline.weights_path,
                "model_uri": baseline.model_uri,
                "model_id": baseline.model_id,
            },
            "candidate_resolution": {
                "weights_path": candidate.weights_path,
                "model_uri": candidate.model_uri,
                "model_id": candidate.model_id,
            },
        },
    )
    if not baseline.model_uri or not candidate.model_uri:
        raise RuntimeError("Both baseline and candidate must resolve to model URIs")

    if config.is_detection:
        model_type = MODEL_TYPE_DETECTION
        quality_keys = (MAP50_95,)
        candidate_quality = _eval_candidate_detect(config, candidate.weights_path)
    else:
        model_type = MODEL_TYPE_CLASSIFICATION
        quality_keys = (TOP1, MACRO_F1, ECE)
        candidate_quality = _eval_candidate_classify(config, candidate.weights_path)

    baseline_quality, baseline_validate_run_id = _quality_from_validate_run(
        baseline.model_uri,
        settings=settings,
        keys=quality_keys,
    )
    baseline_runtime = _runtime_from_optimize(baseline.model_uri, settings=settings)
    candidate_runtime = _runtime_from_optimize(candidate.model_uri, settings=settings)

    baseline_metrics = {**baseline_quality, **baseline_runtime}
    candidate_metrics = {**candidate_quality, **candidate_runtime}

    result = evaluate_regression(baseline_metrics, candidate_metrics, config.budgets)

    deltas = {
        f"delta_{key}": float(
            candidate_metrics.get(key, 0.0) - baseline_metrics.get(key, 0.0)
        )
        for key in sorted(set(baseline_metrics) | set(candidate_metrics))
        if key in baseline_metrics and key in candidate_metrics
    }

    summary: dict[str, Any] = {
        "experiment": config.experiment.name,
        "baseline_model_uri": baseline.model_uri,
        "candidate_model_uri": candidate.model_uri,
        "baseline_validate_run_id": baseline_validate_run_id,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "deltas": deltas,
        "budgets": asdict(config.budgets),
        **result.as_dict(),
        REGRESSION_PASSED: int(result.regression_passed),
    }
    report_path = output_dir / "regression_report.json"
    write_json(report_path, summary)

    mlflow_metrics: dict[str, float] = {
        REGRESSION_PASSED: float(int(result.regression_passed)),
        **{f"baseline_{k}": float(v) for k, v in baseline_metrics.items()},
        **{f"candidate_{k}": float(v) for k, v in candidate_metrics.items()},
        **deltas,
    }
    for check in result.checks:
        mlflow_metrics[f"{check.name}_failed"] = float(int(check.failed))
        if check.value is not None:
            mlflow_metrics[f"{check.name}_value"] = float(check.value)

    tracking = log_regression_run(
        RegressionRunSpec(
            experiment_name=config.experiment.name,
            model_type=model_type,
            architecture=config.architecture,
            variant=config.variant,
            params={
                "baseline_model_uri": baseline.model_uri,
                "candidate_model_uri": candidate.model_uri,
                "baseline_validate_run_id": baseline_validate_run_id,
                **{k: v for k, v in asdict(config.budgets).items() if v is not None},
            },
            metrics=mlflow_metrics,
            artifacts=[(report_path, "metrics")],
            config_path=config.source_path,
            baseline_model_uri=baseline.model_uri,
            candidate_model_uri=candidate.model_uri,
            dataset_name=config.eval.dataset.name,
            dataset_root=config.eval.dataset.root,
            dataset_split=config.eval.dataset.split,
            regression_passed=result.regression_passed,
        ),
        settings=settings,
    )
    summary["mlflow_run_id"] = tracking.run_id
    write_json(report_path, summary)
    return summary
