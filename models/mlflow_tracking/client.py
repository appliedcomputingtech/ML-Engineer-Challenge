"""Thin helpers around the MLflow tracking client and active run."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.exceptions import MlflowException

from models.mlflow_tracking.settings import MlflowSettings, load_mlflow_settings


def get_client(settings: MlflowSettings | None = None) -> MlflowClient:
    """Return an ``MlflowClient`` for ``settings`` (or loaded defaults)."""
    cfg = settings or load_mlflow_settings()
    return MlflowClient(tracking_uri=cfg.tracking_uri, registry_uri=cfg.registry_uri)


def configure_mlflow(settings: MlflowSettings | None = None) -> MlflowSettings:
    """Apply tracking/registry URIs and ensure the default experiment exists.

    Args:
        settings: Optional preloaded settings. When omitted, loads from
            ``configs/mlflow.yml`` / environment.

    Returns:
        The settings that were applied.
    """
    cfg = settings or load_mlflow_settings()
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_registry_uri(cfg.registry_uri)

    client = get_client(cfg)
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    if experiment is None:
        # Race-safe: another process may create the experiment between the
        # lookup and create. Ignore that collision; set_experiment below
        # still selects the existing experiment.
        try:
            client.create_experiment(
                cfg.experiment_name,
                artifact_location=cfg.artifact_root_uri,
            )
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
    mlflow.set_experiment(cfg.experiment_name)
    return cfg


def _stringify_params(params: Mapping[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in params.items() if v is not None}


@contextmanager
def start_run(
    *,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    experiment_id: str | None = None,
    nested: bool = False,
) -> Iterator[Run]:
    """Start an MLflow run, optionally logging tags and params up front.

    Caller should have invoked ``configure_mlflow`` first (or rely on an
    already-configured tracking URI).

    Yields:
        The active MLflow ``Run``.
    """
    with mlflow.start_run(
        run_name=run_name,
        experiment_id=experiment_id,
        nested=nested,
        tags=dict(tags) if tags else None,
    ) as run:
        if params:
            mlflow.log_params(_stringify_params(params))
        yield run


def log_metrics(metrics: Mapping[str, float | int], *, step: int | None = None) -> None:
    """Log numeric metrics to the active run."""
    payload = {
        str(k): float(v)
        for k, v in metrics.items()
        if v is not None and isinstance(v, (int, float))
    }
    if not payload:
        return
    mlflow.log_metrics(payload, step=step)


def log_params(params: Mapping[str, Any]) -> None:
    """Log parameters to the active run."""
    payload = _stringify_params(params)
    if payload:
        mlflow.log_params(payload)


def log_tags(tags: Mapping[str, str]) -> None:
    """Set tags on the active run."""
    if tags:
        mlflow.set_tags({str(k): str(v) for k, v in tags.items()})


def log_artifact(path: str | Path, *, artifact_path: str | None = None) -> None:
    """Log a single file artifact to the active run."""
    mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_artifacts(local_dir: str | Path, *, artifact_path: str | None = None) -> None:
    """Log a directory of artifacts to the active run."""
    mlflow.log_artifacts(str(local_dir), artifact_path=artifact_path)


def active_run_id() -> str | None:
    """Return the active run id, or ``None`` if no run is active."""
    run = mlflow.active_run()
    return run.info.run_id if run is not None else None
