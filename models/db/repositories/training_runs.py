"""Training-run catalog repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlmodel import Session, col, select

from models.db.tables.training_runs import TRAINING_RUN_STATUSES, TrainingRun

_ERROR_LIMIT = 16384


class TrainingRunNotFoundError(LookupError):
    """Raised when a training-run id is missing."""


class TrainingRunStateError(ValueError):
    """Raised when a training run is no longer ``running``."""


def _validate_status(status: str) -> str:
    value = status.strip()
    if value not in TRAINING_RUN_STATUSES:
        raise ValueError(
            f"Unsupported training run status {status!r}. "
            f"Expected one of: {sorted(TRAINING_RUN_STATUSES)}"
        )
    return value


def _require_running(row: TrainingRun, *, action: str) -> None:
    if row.status != "running":
        raise TrainingRunStateError(
            f"Cannot {action} training run {row.id}: status is {row.status!r}"
        )


def _optional_uuid(value: uuid.UUID | str | None) -> uuid.UUID | None:
    if not value:
        return None
    return uuid.UUID(str(value))


def create_training_run(
    session: Session,
    *,
    config_file_id: uuid.UUID | str,
    config_hash: str,
    resolved_config: dict[str, Any] | None = None,
    resolved_config_file_id: uuid.UUID | str | None = None,
    train_dataset_id: uuid.UUID | str | None = None,
    val_dataset_id: uuid.UUID | str | None = None,
    train_dataset_hash: str | None = None,
    val_dataset_hash: str | None = None,
    recipe_file_id: uuid.UUID | str | None = None,
    recipe_hash: str | None = None,
    data_yaml_file_id: uuid.UUID | str | None = None,
    data_yaml_hash: str | None = None,
    git_sha: str | None = None,
    git_dirty: bool = False,
    reproducible: bool = True,
) -> TrainingRun:
    """Insert a ``running`` training-run row.

    Args:
        session: Open SQLModel session.
        config_file_id: Cataloged submitted YAML snapshot.
        config_hash: SHA-256 of the submitted YAML bytes.
        resolved_config: Fully resolved config mapping.
        resolved_config_file_id: Cataloged ``resolved_config.yml``.
        train_dataset_id: Train dataset UUID.
        val_dataset_id: Val dataset UUID, if any.
        train_dataset_hash: Live hash of the train dataset bytes.
        val_dataset_hash: Live hash of the val dataset bytes.
        recipe_file_id: Cataloged transform recipe, if any.
        recipe_hash: SHA-256 of the recipe bytes.
        data_yaml_file_id: Cataloged YOLO ``data.yaml``, if any.
        data_yaml_hash: SHA-256 of the YOLO data YAML bytes.
        git_sha: ``HEAD`` SHA when available.
        git_dirty: Whether the working tree was dirty.
        reproducible: False when the tree was dirty or ``HEAD`` was missing.

    Returns:
        Persisted ``TrainingRun``.
    """
    now = datetime.now(UTC)
    row = TrainingRun(
        status="running",
        config_file_id=uuid.UUID(str(config_file_id)),
        resolved_config_file_id=(
            uuid.UUID(str(resolved_config_file_id))
            if resolved_config_file_id is not None
            else None
        ),
        resolved_config=resolved_config,
        config_hash=config_hash,
        train_dataset_id=_optional_uuid(train_dataset_id),
        val_dataset_id=_optional_uuid(val_dataset_id),
        train_dataset_hash=train_dataset_hash,
        val_dataset_hash=val_dataset_hash,
        recipe_file_id=_optional_uuid(recipe_file_id),
        recipe_hash=recipe_hash,
        data_yaml_file_id=_optional_uuid(data_yaml_file_id),
        data_yaml_hash=data_yaml_hash,
        git_sha=git_sha,
        git_dirty=bool(git_dirty),
        reproducible=bool(reproducible),
        created_at=now,
        updated_at=now,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def get_training_run(session: Session, run_id: uuid.UUID | str) -> TrainingRun:
    """Return a training run by primary key.

    Args:
        session: Open SQLModel session.
        run_id: UUID or UUID string.

    Returns:
        Matching ``TrainingRun``.

    Raises:
        TrainingRunNotFoundError: No row for ``run_id``.
        ValueError: ``run_id`` is not a valid UUID.
    """
    if isinstance(run_id, str):
        run_id = uuid.UUID(run_id)
    row = session.get(TrainingRun, run_id)
    if row is None:
        raise TrainingRunNotFoundError(f"Training run not found: id={run_id}")
    return row


def list_training_runs(
    session: Session,
    *,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[TrainingRun]:
    """List training runs newest first.

    Args:
        session: Open SQLModel session.
        status: Optional status filter.
        limit: Max rows (capped at 1000).
        offset: Skip first ``offset`` rows.

    Returns:
        List of ``TrainingRun`` rows.
    """
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(TrainingRun)
    if status:
        statement = statement.where(TrainingRun.status == _validate_status(status))
    statement = (
        statement.order_by(col(TrainingRun.created_at).desc())
        .offset(offset)
        .limit(limit)
    )
    return list(session.exec(statement).all())


def mark_training_run_succeeded(
    session: Session,
    run_id: uuid.UUID | str,
    *,
    metrics: dict[str, Any] | None = None,
    mlflow_run_id: str | None = None,
    model_id: uuid.UUID | str | None = None,
    artifact_file_id: uuid.UUID | str | None = None,
) -> TrainingRun:
    """Mark a run ``succeeded`` and attach metrics / artifact ids.

    Args:
        session: Open SQLModel session.
        run_id: Training-run UUID.
        metrics: Final metrics mapping.
        mlflow_run_id: Telemetry run id.
        model_id: Registered ``model_records`` id.
        artifact_file_id: Cataloged ``best.pt`` file id.

    Returns:
        Updated ``TrainingRun``.

    Raises:
        TrainingRunStateError: The run is already ``succeeded`` or ``failed``.
    """
    row = get_training_run(session, run_id)
    if row.status == "succeeded":
        return row
    _require_running(row, action="succeed")
    now = datetime.now(UTC)
    row.status = "succeeded"
    row.metrics_json = metrics
    row.mlflow_run_id = mlflow_run_id
    row.model_id = uuid.UUID(str(model_id)) if model_id else None
    row.artifact_file_id = (
        uuid.UUID(str(artifact_file_id)) if artifact_file_id else None
    )
    row.error = None
    row.updated_at = now
    row.finished_at = now
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def mark_training_run_failed(
    session: Session,
    run_id: uuid.UUID | str,
    error: str,
) -> TrainingRun:
    """Mark a run ``failed`` and store the error text.

    Args:
        session: Open SQLModel session.
        run_id: Training-run UUID.
        error: Failure message or traceback.

    Returns:
        Updated ``TrainingRun``.

    Raises:
        TrainingRunStateError: The run is already ``succeeded`` or ``failed``.
    """
    row = get_training_run(session, run_id)
    _require_running(row, action="fail")
    now = datetime.now(UTC)
    row.status = "failed"
    row.error = (error or "training failed")[:_ERROR_LIMIT]
    row.updated_at = now
    row.finished_at = now
    session.add(row)
    session.commit()
    session.refresh(row)
    return row
