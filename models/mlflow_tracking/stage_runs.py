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
    STAGE_TRAIN,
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
    enabled: bool = True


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
    enabled: bool = True,
    settings: MlflowSettings | None = None,
) -> TrainTrackingResult | None:
    """Log a train run, upload artifacts, and register the checkpoint.

    Does **not** set the ``champion`` alias. When ``enabled`` is False, returns
    ``None`` without contacting MLflow.

    Args:
        spec: Train run metadata, metrics, and artifact paths.
        enabled: When False, skip tracking entirely.
        settings: Optional MLflow settings (tests inject tmp stores).

    Returns:
        ``TrainTrackingResult`` when logging ran; ``None`` when disabled.

    Raises:
        FileNotFoundError: If the checkpoint path is missing.
        Exception: Any MLflow / IO failure when ``enabled`` is True (fail-hard).
    """
    if not enabled:
        return None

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
        enabled=True,
    )
