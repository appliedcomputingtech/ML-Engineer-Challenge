"""Stage-level MLflow run helpers (train / optimize / validate / …).

Pipelines call these functions instead of importing ``mlflow`` directly.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.mlflow_tracking.client import (
    configure_mlflow,
    log_artifact,
    log_artifacts,
    log_metrics,
    start_run,
)
from models.mlflow_tracking.lineage import (
    CHECKPOINT_ARTIFACT_PATH,
    MODEL_TYPE_CLASSIFICATION,
    MODEL_TYPE_DETECTION,
    STAGE_AB_TEST,
    STAGE_DRIFT,
    STAGE_OPTIMIZE,
    STAGE_REGRESSION,
    STAGE_TRAIN,
    STAGE_VALIDATE,
    lineage_tags,
)
from models.mlflow_tracking.registry import register_checkpoint
from models.mlflow_tracking.settings import MlflowSettings


@dataclass(frozen=True)
class TrainTrackingResult:
    """Identifiers produced by a successful train logging/registration pass."""

    run_id: str
    model_uri: str
    registered_name: str
    version: str


@dataclass(frozen=True)
class TrainRunSpec:
    """Inputs for ``log_and_register_train`` (built by the train CLI/pipeline)."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    checkpoint_path: str | Path
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None
    dataset_id: str | None = None
    config_path: str | Path | None = None
    # Extra files to log: (local_path, artifact_subdirectory or None)
    artifacts: Sequence[tuple[str | Path, str | None]] = ()


def _copy_checkpoint_for_logging(checkpoint_path: Path) -> tuple[Path, Path]:
    """Copy checkpoint into a temp dir named ``best.pt`` for stable artifact layout.

    Returns:
        ``(temp_dir, file_path)`` — caller must clean up ``temp_dir``.
    """
    temp_dir = Path(tempfile.mkdtemp(prefix="mlflow-ckpt-"))
    dest = temp_dir / "best.pt"
    shutil.copy2(checkpoint_path, dest)
    return temp_dir, dest


def log_and_register_train(
    spec: TrainRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> TrainTrackingResult:
    """Log a train run, upload artifacts, and register the checkpoint.

    Does **not** set the ``production_ready`` alias. Tracking is always required.

    Args:
        spec: Train run metadata, metrics, and artifact paths.
        settings: Optional MLflow settings (tests inject tmp stores).

    Returns:
        ``TrainTrackingResult`` with run and registry identifiers.

    Raises:
        FileNotFoundError: If the checkpoint path is missing.
        Exception: Any MLflow / IO failure (fail-hard).
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    ckpt = Path(spec.checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    cfg = configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_TRAIN,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        config_path=str(spec.config_path) if spec.config_path else None,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
        dataset_id=spec.dataset_id,
    )

    ckpt_temp: Path | None = None
    try:
        with start_run(
            run_name=spec.experiment_name,
            tags=tags,
            params=spec.params,
        ) as run:
            run_id = run.info.run_id
            if spec.metrics:
                log_metrics(spec.metrics)

            for path, artifact_subdir in spec.artifacts:
                local = Path(path)
                if local.is_file():
                    log_artifact(local, artifact_path=artifact_subdir)
                elif local.is_dir():
                    log_artifacts(local, artifact_path=artifact_subdir)

            ckpt_temp, ckpt_file = _copy_checkpoint_for_logging(ckpt)
            log_artifact(ckpt_file, artifact_path=CHECKPOINT_ARTIFACT_PATH)

            registered = register_checkpoint(
                name=spec.experiment_name,
                run_id=run_id,
                artifact_path=CHECKPOINT_ARTIFACT_PATH,
                settings=cfg,
            )
    finally:
        if ckpt_temp is not None:
            shutil.rmtree(ckpt_temp, ignore_errors=True)

    return TrainTrackingResult(
        run_id=registered.run_id,
        model_uri=registered.model_uri,
        registered_name=registered.name,
        version=registered.version,
    )


@dataclass(frozen=True)
class OptimizeTrackingResult:
    """Identifiers produced by a successful optimize logging pass."""

    run_id: str


@dataclass(frozen=True)
class OptimizeRunSpec:
    """Inputs for ``log_optimize_run``."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    artifacts: Sequence[tuple[str | Path, str | None]] = ()
    source_run_id: str | None = None
    config_path: str | Path | None = None
    candidate_model_uri: str | None = None
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None


# MLflow param values are capped; truncate long latency error strings.
_MLFLOW_PARAM_VALUE_MAX = 500


def flatten_export_file_metrics(export_metrics: Mapping[str, Any]) -> dict[str, float]:
    """Turn export_metrics.json-style payload into scalar MLflow metrics."""
    flat: dict[str, float] = {}
    files = export_metrics.get("files") if isinstance(export_metrics, Mapping) else None
    if not isinstance(files, dict):
        return flat
    for file_name, entry in files.items():
        if not isinstance(entry, Mapping):
            continue
        stem = str(file_name).replace(".", "_")
        for key in ("size_mb", "latency_ms_cpu", "latency_ms_gpu"):
            value = entry.get(key)
            if isinstance(value, (int, float)):
                flat[f"{stem}__{key}"] = float(value)
                if key not in flat and "model_onnx" == stem:
                    flat[key] = float(value)
    return flat


def flatten_export_file_latency_errors(
    export_metrics: Mapping[str, Any],
) -> dict[str, str]:
    """Turn per-file ``latency_error`` strings into MLflow params.

    Metrics are numeric-only, so skipped-latency reasons are logged as
    ``<stem>__latency_error`` params for the benchmarks report to reconstruct.
    """
    flat: dict[str, str] = {}
    files = export_metrics.get("files") if isinstance(export_metrics, Mapping) else None
    if not isinstance(files, dict):
        return flat
    for file_name, entry in files.items():
        if not isinstance(entry, Mapping):
            continue
        raw = entry.get("latency_error")
        if raw is None or raw == "":
            continue
        text = str(raw)
        if len(text) > _MLFLOW_PARAM_VALUE_MAX:
            text = f"{text[: _MLFLOW_PARAM_VALUE_MAX - 3]}..."
        stem = str(file_name).replace(".", "_")
        flat[f"{stem}__latency_error"] = text
    return flat


def log_optimize_run(
    spec: OptimizeRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> OptimizeTrackingResult:
    """Log an optimize run with export artifacts and latency/size metrics.

    Does **not** register a new model version or set ``production_ready``.
    Tracking is always required.
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_OPTIMIZE,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        source_run_id=spec.source_run_id,
        config_path=str(spec.config_path) if spec.config_path else None,
        candidate_model_uri=spec.candidate_model_uri,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
    )

    with start_run(
        run_name=f"{spec.experiment_name}_optimize",
        tags=tags,
        params=spec.params,
    ) as run:
        run_id = run.info.run_id
        if spec.metrics:
            log_metrics(spec.metrics)

        for path, artifact_subdir in spec.artifacts:
            local = Path(path)
            if local.is_file():
                log_artifact(local, artifact_path=artifact_subdir)
            elif local.is_dir():
                log_artifacts(local, artifact_path=artifact_subdir)

    return OptimizeTrackingResult(run_id=run_id)


@dataclass(frozen=True)
class ValidateTrackingResult:
    """Identifiers produced by a successful validate logging pass."""

    run_id: str
    validation_passed: bool


@dataclass(frozen=True)
class ValidateRunSpec:
    """Inputs for ``log_validate_run``."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    artifacts: Sequence[tuple[str | Path, str | None]] = ()
    source_run_id: str | None = None
    config_path: str | Path | None = None
    candidate_model_uri: str | None = None
    embedding_model_uri: str | None = None
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None
    validation_passed: bool = False


def log_validate_run(
    spec: ValidateRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> ValidateTrackingResult:
    """Log a validate release-gate run.

    Does **not** set ``production_ready`` — the pipeline promotes via Postgres
    after a passing gate when promotion is enabled.
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_VALIDATE,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        source_run_id=spec.source_run_id,
        config_path=str(spec.config_path) if spec.config_path else None,
        candidate_model_uri=spec.candidate_model_uri,
        embedding_model_uri=spec.embedding_model_uri,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
    )

    metrics = dict(spec.metrics)
    metrics["validation_passed"] = int(bool(spec.validation_passed))

    with start_run(
        run_name=f"{spec.experiment_name}_validate",
        tags=tags,
        params=spec.params,
    ) as run:
        run_id = run.info.run_id
        if metrics:
            log_metrics(metrics)

        for path, artifact_subdir in spec.artifacts:
            local = Path(path)
            if local.is_file():
                log_artifact(local, artifact_path=artifact_subdir)
            elif local.is_dir():
                log_artifacts(local, artifact_path=artifact_subdir)

    return ValidateTrackingResult(
        run_id=run_id,
        validation_passed=bool(spec.validation_passed),
    )


@dataclass(frozen=True)
class ABTestTrackingResult:
    """Identifiers produced by a successful A/B logging pass."""

    run_id: str
    challenger_wins: bool


@dataclass(frozen=True)
class ABTestRunSpec:
    """Inputs for ``log_ab_test_run``."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    artifacts: Sequence[tuple[str | Path, str | None]] = ()
    config_path: str | Path | None = None
    baseline_model_uri: str | None = None
    candidate_model_uri: str | None = None
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None
    challenger_wins: bool = False


def log_ab_test_run(
    spec: ABTestRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> ABTestTrackingResult:
    """Log an A/B comparison run.

    Does **not** set ``production_ready`` — the pipeline promotes via Postgres
    only when ``promote: true`` and the locked winner rule passes.
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_AB_TEST,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        config_path=str(spec.config_path) if spec.config_path else None,
        baseline_model_uri=spec.baseline_model_uri,
        candidate_model_uri=spec.candidate_model_uri,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
    )

    metrics = dict(spec.metrics)
    metrics["challenger_wins"] = int(bool(spec.challenger_wins))

    with start_run(
        run_name=f"{spec.experiment_name}_ab_test",
        tags=tags,
        params=spec.params,
    ) as run:
        run_id = run.info.run_id
        if metrics:
            log_metrics(metrics)

        for path, artifact_subdir in spec.artifacts:
            local = Path(path)
            if local.is_file():
                log_artifact(local, artifact_path=artifact_subdir)
            elif local.is_dir():
                log_artifacts(local, artifact_path=artifact_subdir)

    return ABTestTrackingResult(
        run_id=run_id,
        challenger_wins=bool(spec.challenger_wins),
    )


@dataclass(frozen=True)
class DriftTrackingResult:
    """Identifiers produced by a successful drift logging pass."""

    run_id: str
    drift_detected: bool


@dataclass(frozen=True)
class DriftRunSpec:
    """Inputs for ``log_drift_run``."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    artifacts: Sequence[tuple[str | Path, str | None]] = ()
    config_path: str | Path | None = None
    candidate_model_uri: str | None = None
    embedding_model_uri: str | None = None
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None
    drift_detected: bool = False


def log_drift_run(
    spec: DriftRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> DriftTrackingResult:
    """Log a drift-detection run.

    Does **not** set or move ``production_ready`` / ``challenger``.
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_DRIFT,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        config_path=str(spec.config_path) if spec.config_path else None,
        embedding_model_uri=spec.embedding_model_uri,
        candidate_model_uri=spec.candidate_model_uri,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
    )

    metrics = dict(spec.metrics)
    metrics["drift_detected"] = int(bool(spec.drift_detected))

    with start_run(
        run_name=f"{spec.experiment_name}_drift",
        tags=tags,
        params=spec.params,
    ) as run:
        run_id = run.info.run_id
        if metrics:
            log_metrics(metrics)

        for path, artifact_subdir in spec.artifacts:
            local = Path(path)
            if local.is_file():
                log_artifact(local, artifact_path=artifact_subdir)
            elif local.is_dir():
                log_artifacts(local, artifact_path=artifact_subdir)

    return DriftTrackingResult(
        run_id=run_id,
        drift_detected=bool(spec.drift_detected),
    )


@dataclass(frozen=True)
class RegressionTrackingResult:
    """Identifiers produced by a successful regression logging pass."""

    run_id: str
    regression_passed: bool


@dataclass(frozen=True)
class RegressionRunSpec:
    """Inputs for ``log_regression_run``."""

    experiment_name: str
    model_type: str
    architecture: str
    variant: str
    params: Mapping[str, Any]
    metrics: Mapping[str, float | int]
    artifacts: Sequence[tuple[str | Path, str | None]] = ()
    config_path: str | Path | None = None
    baseline_model_uri: str | None = None
    candidate_model_uri: str | None = None
    dataset_name: str | None = None
    dataset_root: str | None = None
    dataset_split: str | None = None
    regression_passed: bool = False


def log_regression_run(
    spec: RegressionRunSpec,
    *,
    settings: MlflowSettings | None = None,
) -> RegressionTrackingResult:
    """Log a performance-regression run.

    Does **not** set or move ``production_ready`` / ``challenger``.
    """
    if spec.model_type not in {
        MODEL_TYPE_CLASSIFICATION,
        MODEL_TYPE_DETECTION,
    }:
        raise ValueError(f"Unsupported model_type {spec.model_type!r}")

    configure_mlflow(settings)
    tags = lineage_tags(
        stage=STAGE_REGRESSION,
        model_type=spec.model_type,
        architecture=spec.architecture,
        variant=spec.variant,
        config_path=str(spec.config_path) if spec.config_path else None,
        baseline_model_uri=spec.baseline_model_uri,
        candidate_model_uri=spec.candidate_model_uri,
        dataset_name=spec.dataset_name,
        dataset_root=spec.dataset_root,
        dataset_split=spec.dataset_split,
    )

    metrics = dict(spec.metrics)
    metrics["regression_passed"] = int(bool(spec.regression_passed))

    with start_run(
        run_name=f"{spec.experiment_name}_regression",
        tags=tags,
        params=spec.params,
    ) as run:
        run_id = run.info.run_id
        if metrics:
            log_metrics(metrics)

        for path, artifact_subdir in spec.artifacts:
            local = Path(path)
            if local.is_file():
                log_artifact(local, artifact_path=artifact_subdir)
            elif local.is_dir():
                log_artifacts(local, artifact_path=artifact_subdir)

    return RegressionTrackingResult(
        run_id=run_id,
        regression_passed=bool(spec.regression_passed),
    )
