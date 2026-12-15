"""Later-job catalog repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlmodel import Session, col, select

from models.db.tables.job_runs import JOB_RUN_STAGES, JOB_RUN_STATUSES, JobRun

_ERROR_LIMIT = 16384


class JobRunNotFoundError(LookupError):
    """Raised when a job-run id is missing."""


class JobRunStateError(ValueError):
    """Raised when a job run is no longer ``running``."""


def _validate_stage(stage: str) -> str:
    value = stage.strip()
    if value not in JOB_RUN_STAGES:
        raise ValueError(
            f"Unsupported job run stage {stage!r}. "
            f"Expected one of: {sorted(JOB_RUN_STAGES)}"
        )
    return value


def _validate_status(status: str) -> str:
    value = status.strip()
    if value not in JOB_RUN_STATUSES:
        raise ValueError(
            f"Unsupported job run status {status!r}. "
            f"Expected one of: {sorted(JOB_RUN_STATUSES)}"
        )
    return value


def _require_running(row: JobRun, *, action: str) -> None:
    if row.status != "running":
        raise JobRunStateError(
            f"Cannot {action} job run {row.id}: status is {row.status!r}"
        )


def _optional_uuid(value: uuid.UUID | str | None) -> uuid.UUID | None:
    if not value:
        return None
    return uuid.UUID(str(value))


def create_job_run(
    session: Session,
    *,
    stage: str,
    config_file_id: uuid.UUID | str,
    config_hash: str,
    resolved_config: dict[str, Any] | None = None,
    resolved_config_file_id: uuid.UUID | str | None = None,
    dataset_id: uuid.UUID | str | None = None,
    dataset_hash: str | None = None,
    recipe_file_id: uuid.UUID | str | None = None,
    recipe_hash: str | None = None,
    data_yaml_file_id: uuid.UUID | str | None = None,
    data_yaml_hash: str | None = None,
    git_sha: str | None = None,
    git_dirty: bool = False,
    reproducible: bool = True,
) -> JobRun:
    """Insert a ``running`` later-job row.

    Args:
        session: Open SQLModel session.
        stage: One of ``JOB_RUN_STAGES``.
        config_file_id: Cataloged submitted YAML snapshot.
        config_hash: SHA-256 of the submitted YAML bytes.
        resolved_config: Fully resolved config mapping.
        resolved_config_file_id: Cataloged ``resolved_config.yml``.
        dataset_id: Catalog dataset UUID used by the job.
        dataset_hash: Live hash of the dataset bytes.
        recipe_file_id: Cataloged transform recipe, if any.
        recipe_hash: SHA-256 of the recipe bytes.
        data_yaml_file_id: Cataloged YOLO ``data.yaml``, if any.
        data_yaml_hash: SHA-256 of the YOLO data YAML bytes.
        git_sha: ``HEAD`` SHA when available.
        git_dirty: Whether the working tree was dirty.
        reproducible: False when the tree was dirty or ``HEAD`` was missing.

    Returns:
        Persisted ``JobRun``.
    """
    now = datetime.now(UTC)
    row = JobRun(
        stage=_validate_stage(stage),
        status="running",
        config_file_id=uuid.UUID(str(config_file_id)),
        resolved_config_file_id=(
            uuid.UUID(str(resolved_config_file_id))
            if resolved_config_file_id is not None
            else None
        ),
        resolved_config=resolved_config,
        config_hash=config_hash,
        dataset_id=_optional_uuid(dataset_id),
        dataset_hash=dataset_hash,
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


def get_job_run(session: Session, run_id: uuid.UUID | str) -> JobRun:
    """Return a later-job run by primary key.

    Args:
        session: Open SQLModel session.
        run_id: UUID or UUID string.

    Returns:
        Matching ``JobRun``.

    Raises:
        JobRunNotFoundError: No row for ``run_id``.
        ValueError: ``run_id`` is not a valid UUID.
    """
    if isinstance(run_id, str):
        run_id = uuid.UUID(run_id)
    row = session.get(JobRun, run_id)
    if row is None:
        raise JobRunNotFoundError(f"Job run not found: id={run_id}")
    return row


def list_job_runs(
    session: Session,
    *,
    stage: str | None = None,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[JobRun]:
    """List later-job runs newest first.

    Args:
        session: Open SQLModel session.
        stage: Optional stage filter.
        status: Optional status filter.
        limit: Max rows (capped at 1000).
        offset: Skip first ``offset`` rows.

    Returns:
        List of ``JobRun`` rows.
    """
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(JobRun)
    if stage:
        statement = statement.where(JobRun.stage == _validate_stage(stage))
    if status:
        statement = statement.where(JobRun.status == _validate_status(status))
    statement = (
        statement.order_by(col(JobRun.created_at).desc()).offset(offset).limit(limit)
    )
    return list(session.exec(statement).all())


def update_job_run_resolved(
    session: Session,
    run_id: uuid.UUID | str,
    *,
    resolved_config: dict[str, Any],
    resolved_config_file_id: uuid.UUID | str | None = None,
) -> JobRun:
    """Replace the resolved-config snapshot on a running job.

    Args:
        session: Open SQLModel session.
        run_id: Job-run UUID.
        resolved_config: Updated resolved mapping.
        resolved_config_file_id: Cataloged rewritten ``resolved_config.yml``.

    Returns:
        Updated ``JobRun``.

    Raises:
        JobRunStateError: The run is already finished.
    """
    row = get_job_run(session, run_id)
    _require_running(row, action="update")
    row.resolved_config = resolved_config
    if resolved_config_file_id is not None:
        row.resolved_config_file_id = uuid.UUID(str(resolved_config_file_id))
    row.updated_at = datetime.now(UTC)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def mark_job_run_succeeded(
    session: Session,
    run_id: uuid.UUID | str,
    *,
    metrics: dict[str, Any] | None = None,
    mlflow_run_id: str | None = None,
    model_id: uuid.UUID | str | None = None,
    artifact_hashes: list[dict[str, str]] | None = None,
    resolved_config: dict[str, Any] | None = None,
    resolved_config_file_id: uuid.UUID | str | None = None,
) -> JobRun:
    """Mark a run ``succeeded`` and attach metrics / artifact hashes.

    Args:
        session: Open SQLModel session.
        run_id: Job-run UUID.
        metrics: Final metrics mapping.
        mlflow_run_id: Telemetry run id.
        model_id: Catalog ``model_records`` id when the job resolved one.
        artifact_hashes: Cataloged artifact identities for this job.
        resolved_config: Final resolved mapping, if rewritten.
        resolved_config_file_id: Cataloged rewritten resolved YAML.

    Returns:
        Updated ``JobRun``.

    Raises:
        JobRunStateError: The run is already ``failed``.
    """
    row = get_job_run(session, run_id)
    if row.status == "succeeded":
        return row
    _require_running(row, action="succeed")
    now = datetime.now(UTC)
    row.status = "succeeded"
    row.metrics_json = metrics
    row.mlflow_run_id = mlflow_run_id
    row.model_id = _optional_uuid(model_id)
    row.artifact_hashes = artifact_hashes
    if resolved_config is not None:
        row.resolved_config = resolved_config
    if resolved_config_file_id is not None:
        row.resolved_config_file_id = uuid.UUID(str(resolved_config_file_id))
    row.error = None
    row.updated_at = now
    row.finished_at = now
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def mark_job_run_failed(
    session: Session,
    run_id: uuid.UUID | str,
    error: str,
    *,
    artifact_hashes: list[dict[str, str]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> JobRun:
    """Mark a run ``failed`` and store the error text.

    Args:
        session: Open SQLModel session.
        run_id: Job-run UUID.
        error: Failure message or traceback.
        artifact_hashes: Artifacts hashed before the failure, if any.
        metrics: Partial metrics written before the failure.

    Returns:
        Updated ``JobRun``.

    Raises:
        JobRunStateError: The run is already finished.
    """
    row = get_job_run(session, run_id)
    _require_running(row, action="fail")
    now = datetime.now(UTC)
    row.status = "failed"
    row.error = (error or "job failed")[:_ERROR_LIMIT]
    if artifact_hashes is not None:
        row.artifact_hashes = artifact_hashes
    if metrics is not None:
        row.metrics_json = metrics
    row.updated_at = now
    row.finished_at = now
    session.add(row)
    session.commit()
    session.refresh(row)
    return row
