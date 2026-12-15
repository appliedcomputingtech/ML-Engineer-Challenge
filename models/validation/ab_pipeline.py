"""A/B test pipeline: resolve both sides → shared eval → decide → optional promote."""

from __future__ import annotations

import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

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
from models.mlflow_tracking.stage_runs import ABTestRunSpec, log_ab_test_run
from models.optimization.formats import write_json
from models.training.git_state import GitState
from models.validation.ab import (
    bootstrap_macro_f1_ci,
    bootstrap_scalar_delta_pvalue,
    decide_winner,
    mcnemar_pvalue,
)
from models.validation.ab_config import ABModelSide, ABTestConfig
from models.validation.classify_eval import (
    build_eval_loader,
    collect_pytorch_logits,
    load_classifier_from_checkpoint,
    resolve_device,
)
from models.validation.detect_eval import evaluate_pytorch_detector
from models.validation.metrics import (
    CLASSIFICATION_SCALAR_KEYS,
    DETECTION_SCALAR_KEYS,
    MAP50_95,
    TOP1,
    compute_classification_metrics,
    scalar_metrics,
)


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


def _delta_metrics(
    baseline: dict[str, float],
    candidate: dict[str, float],
) -> dict[str, float]:
    keys = set(baseline) | set(candidate)
    return {
        f"delta_{key}": float(candidate.get(key, 0.0) - baseline.get(key, 0.0))
        for key in sorted(keys)
    }


def _run_classify_ab(
    config: ABTestConfig,
    *,
    baseline: ResolvedCheckpoint,
    candidate: ResolvedCheckpoint,
) -> dict[str, Any]:
    device = resolve_device(config.experiment.device)
    loader = build_eval_loader(config.eval)
    num_classes = int(config.num_classes)

    base_model = load_classifier_from_checkpoint(
        architecture=config.architecture,
        variant=config.variant,
        num_classes=num_classes,
        weights_path=baseline.weights_path,
        device=device,
    )
    cand_model = load_classifier_from_checkpoint(
        architecture=config.architecture,
        variant=config.variant,
        num_classes=num_classes,
        weights_path=candidate.weights_path,
        device=device,
    )

    y_true, base_logits = collect_pytorch_logits(
        base_model,
        loader,
        device,
        max_batches=config.eval.max_batches,
    )
    y_true_c, cand_logits = collect_pytorch_logits(
        cand_model,
        loader,
        device,
        max_batches=config.eval.max_batches,
    )
    if not np.array_equal(y_true, y_true_c):
        raise RuntimeError("Baseline/candidate eval loaders produced different labels")

    base_metrics = compute_classification_metrics(y_true, base_logits)
    cand_metrics = compute_classification_metrics(y_true, cand_logits)
    base_pred = base_logits.argmax(axis=1)
    cand_pred = cand_logits.argmax(axis=1)
    base_correct = base_pred == y_true
    cand_correct = cand_pred == y_true

    mcn = mcnemar_pvalue(base_correct, cand_correct, alternative="greater")
    f1_ci = bootstrap_macro_f1_ci(
        y_true,
        cand_pred,
        n_classes=num_classes,
        n_resamples=config.bootstrap_resamples,
        random_state=0,
    )
    decision = decide_winner(
        primary_metric=TOP1,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        pvalue_primary=mcn.pvalue,
        alpha=config.alpha,
        gates=config.gates,
    )
    return {
        "baseline_metrics": base_metrics,
        "candidate_metrics": cand_metrics,
        "mcnemar": asdict(mcn),
        "macro_f1_bootstrap": asdict(f1_ci),
        "decision": decision,
        "pvalue_primary": mcn.pvalue,
        "primary_metric": TOP1,
    }


def _run_detect_ab(
    config: ABTestConfig,
    *,
    baseline: ResolvedCheckpoint,
    candidate: ResolvedCheckpoint,
) -> dict[str, Any]:
    from models.validation.config import (
        DetectValidateConfig,
        ValidateEvalConfig,
        ValidateExperimentConfig,
        ValidateModelConfig,
    )

    def _as_detect_cfg(weights_hint: str) -> DetectValidateConfig:
        return DetectValidateConfig(
            experiment=ValidateExperimentConfig(
                name=config.experiment.name,
                output_dir=config.experiment.output_dir,
                device=config.experiment.device,
            ),
            model=ValidateModelConfig(
                architecture=config.architecture,
                variant=config.variant,
                num_classes=None,
                weights_path=weights_hint,
                mlflow_model_uri="models:/unused/1",
            ),
            eval=ValidateEvalConfig(
                dataset=config.eval.dataset,
                transforms_recipe=config.eval.transforms_recipe,
                image_size=config.eval.image_size,
                batch_size=config.eval.batch_size,
                num_workers=config.eval.num_workers,
                max_batches=config.eval.max_batches,
                yolo_data_yaml=config.eval.yolo_data_yaml,
            ),
            artifacts=["pytorch"],
            gates=config.gates,
            promote_production_ready=False,
        )

    base_metrics = evaluate_pytorch_detector(
        _as_detect_cfg(baseline.weights_path), baseline.weights_path
    )
    cand_metrics = evaluate_pytorch_detector(
        _as_detect_cfg(candidate.weights_path), candidate.weights_path
    )
    pvalue = bootstrap_scalar_delta_pvalue(
        float(base_metrics[MAP50_95]),
        float(cand_metrics[MAP50_95]),
    )
    decision = decide_winner(
        primary_metric=MAP50_95,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        pvalue_primary=pvalue,
        alpha=config.alpha,
        gates=config.gates,
    )
    return {
        "baseline_metrics": base_metrics,
        "candidate_metrics": cand_metrics,
        "mcnemar": None,
        "macro_f1_bootstrap": None,
        "decision": decision,
        "pvalue_primary": pvalue,
        "primary_metric": MAP50_95,
    }


def run_ab_test(
    config: ABTestConfig,
    *,
    settings: MlflowSettings | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> dict[str, Any]:
    """Execute an offline A/B comparison; optionally promote the challenger."""
    if config.promote and config.is_detection:
        raise RuntimeError(
            "Detection A/B cannot promote: Ultralytics val yields only global "
            "mAP scalars, so there is no paired significance test. Run with "
            "promote: false until a real paired/bootstrap mAP test exists."
        )

    output_dir = Path(config.experiment.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    handle = persist_job_start(
        config, stage="ab_test", git=git, reproducible=reproducible
    )
    summary: dict[str, Any] | None = None
    error: BaseException | None = None
    extra_files: list[Path] = []
    try:
        summary = _run_ab_test_body(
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


def _run_ab_test_body(
    config: ABTestConfig,
    *,
    output_dir: Path,
    handle,
    settings: MlflowSettings | None,
    extra_files: list[Path],
) -> dict[str, Any]:
    """Resolve both sides, score, optionally promote, and write the report."""
    if config.source_path is not None:
        shutil.copy2(config.source_path, output_dir / "ab_test_config.yml")

    work = output_dir / "mlflow_ab"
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

    if config.is_detection:
        model_type = MODEL_TYPE_DETECTION
        scored = _run_detect_ab(config, baseline=baseline, candidate=candidate)
        scalar_keys = DETECTION_SCALAR_KEYS
    else:
        model_type = MODEL_TYPE_CLASSIFICATION
        scored = _run_classify_ab(config, baseline=baseline, candidate=candidate)
        scalar_keys = CLASSIFICATION_SCALAR_KEYS

    decision = scored["decision"]
    base_scalars = scalar_metrics(scored["baseline_metrics"], keys=scalar_keys)
    cand_scalars = scalar_metrics(scored["candidate_metrics"], keys=scalar_keys)
    deltas = _delta_metrics(base_scalars, cand_scalars)

    summary: dict[str, Any] = {
        "experiment": config.experiment.name,
        "baseline_model_uri": baseline.model_uri,
        "candidate_model_uri": candidate.model_uri,
        "baseline_version": baseline.version,
        "candidate_version": candidate.version,
        "primary_metric": scored["primary_metric"],
        "pvalue_primary": scored["pvalue_primary"],
        "alpha": config.alpha,
        "baseline_metrics": base_scalars,
        "candidate_metrics": cand_scalars,
        "deltas": deltas,
        "mcnemar": scored["mcnemar"],
        "macro_f1_bootstrap": scored["macro_f1_bootstrap"],
        "decision": asdict(decision),
        "challenger_wins": decision.challenger_wins,
        "promote": config.promote,
        "promoted": False,
    }

    if config.promote and decision.challenger_wins:
        model_id = getattr(candidate, "model_id", None)
        if not (model_id or (candidate.registered_name and candidate.version)):
            raise RuntimeError(
                "Cannot promote: candidate missing catalog model_id or "
                "registry identity (registered_name + version)"
            )
        # Postgres is the only alias SoT; MLflow is not updated.
        from models.db.catalog_models import promote_production_ready

        promoted = promote_production_ready(
            name=candidate.registered_name,
            artifact_uri=candidate.weights_path,
            mlflow_model_uri=candidate.model_uri,
            registry_version=candidate.version,
            model_id=model_id,
            clear_challenger=True,
        )
        if promoted is None:
            raise RuntimeError(
                "Cannot promote: catalog DB disabled or no model_records row "
                "matched the candidate (Postgres is required for aliases)."
            )
        summary["model_id"] = promoted.model_id
        summary["promoted"] = True
        summary["production_ready_uri"] = promoted.catalog_uri
        summary["alias"] = promoted.alias

    report_path = output_dir / "ab_test_report.json"
    write_json(report_path, summary)

    mlflow_metrics: dict[str, float] = {
        **{f"baseline_{k}": v for k, v in base_scalars.items()},
        **{f"candidate_{k}": v for k, v in cand_scalars.items()},
        **deltas,
        "pvalue_primary": float(scored["pvalue_primary"]),
        "alpha": float(config.alpha),
        "challenger_wins": float(int(decision.challenger_wins)),
        "promoted": float(int(summary["promoted"])),
    }
    if scored["mcnemar"] is not None:
        mlflow_metrics["mcnemar_n01"] = float(scored["mcnemar"]["n01"])
        mlflow_metrics["mcnemar_n10"] = float(scored["mcnemar"]["n10"])
        mlflow_metrics["pvalue_top1"] = float(scored["mcnemar"]["pvalue"])
    if scored["macro_f1_bootstrap"] is not None:
        boot = scored["macro_f1_bootstrap"]
        mlflow_metrics["candidate_macro_f1_ci_low"] = float(boot["low"])
        mlflow_metrics["candidate_macro_f1_ci_high"] = float(boot["high"])

    tracking = log_ab_test_run(
        ABTestRunSpec(
            experiment_name=config.experiment.name,
            model_type=model_type,
            architecture=config.architecture,
            variant=config.variant,
            params={
                "baseline_model_uri": baseline.model_uri,
                "candidate_model_uri": candidate.model_uri,
                "alpha": config.alpha,
                "promote": config.promote,
                "primary_metric": scored["primary_metric"],
                "bootstrap_resamples": config.bootstrap_resamples,
            },
            metrics=mlflow_metrics,
            artifacts=[(report_path, "metrics")],
            config_path=config.source_path,
            baseline_model_uri=baseline.model_uri,
            candidate_model_uri=candidate.model_uri,
            dataset_name=config.eval.dataset.name,
            dataset_root=config.eval.dataset.root,
            dataset_split=config.eval.dataset.split,
            challenger_wins=decision.challenger_wins,
        ),
        settings=settings,
    )
    summary["mlflow_run_id"] = tracking.run_id
    write_json(report_path, summary)
    return summary
