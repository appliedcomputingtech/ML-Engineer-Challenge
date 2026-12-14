"""Model catalog repository (Postgres SoT for aliases)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.exc import IntegrityError, OperationalError
from sqlmodel import Session, col, select

from models.db.repositories.files import get_file
from models.db.tables.models import (
    MODEL_ALIASES,
    MODEL_STATUSES,
    MODEL_TYPES,
    ModelRecord,
    ModelRecordCreate,
)
from models.db.uris import normalize_uri


class ModelNotFoundError(LookupError):
    """Raised when a model id / name+alias is missing."""


class ModelAliasError(ValueError):
    """Raised for invalid alias operations."""


def _validate_type(model_type: str) -> str:
    value = model_type.strip()
    if value not in MODEL_TYPES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}. "
            f"Expected one of: {sorted(MODEL_TYPES)}"
        )
    return value


def _validate_status(status: str) -> str:
    value = status.strip()
    if value not in MODEL_STATUSES:
        raise ValueError(
            f"Unsupported status {status!r}. Expected one of: {sorted(MODEL_STATUSES)}"
        )
    return value


def _validate_alias(alias: str | None) -> str | None:
    if alias is None or alias == "":
        return None
    value = alias.strip()
    if value not in MODEL_ALIASES:
        raise ModelAliasError(
            f"Unsupported alias {alias!r}. Expected one of: {sorted(MODEL_ALIASES)}"
        )
    return value


def create_model_record(
    session: Session,
    payload: ModelRecordCreate,
    *,
    base: Path | None = None,
) -> ModelRecord:
    """Insert an active model record with an absolute ``artifact_uri``.

    Args:
        session: Open SQLModel session.
        payload: Create payload.
        base: Optional base for relative artifact path resolution.

    Returns:
        Persisted ``ModelRecord``.
    """
    artifact_uri = normalize_uri(payload.artifact_uri, base=base)
    now = datetime.now(UTC)
    row = ModelRecord(
        name=payload.name.strip(),
        model_type=_validate_type(payload.model_type),
        architecture=payload.architecture,
        variant=payload.variant,
        artifact_uri=artifact_uri,
        status=_validate_status(payload.status or "active"),
        alias=_validate_alias(payload.alias),
        stage=payload.stage,
        metrics_json=payload.metrics_json,
        dataset_id=payload.dataset_id,
        artifact_file_id=payload.artifact_file_id,
        mlflow_run_id=payload.mlflow_run_id,
        mlflow_model_uri=payload.mlflow_model_uri,
        registry_version=payload.registry_version,
        created_at=now,
        updated_at=now,
    )
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def get_model_by_id(session: Session, model_id: uuid.UUID | str) -> ModelRecord:
    """Return a model by primary key."""
    if isinstance(model_id, str):
        model_id = uuid.UUID(model_id)
    row = session.get(ModelRecord, model_id)
    if row is None:
        raise ModelNotFoundError(f"Model not found: id={model_id}")
    return row


def get_model_by_name_alias(
    session: Session,
    name: str,
    alias: str,
    *,
    active_only: bool = True,
) -> ModelRecord:
    """Return the active (by default) model holding ``alias`` for ``name``."""
    alias_v = _validate_alias(alias)
    if alias_v is None:
        raise ModelAliasError("alias is required")
    statement = select(ModelRecord).where(
        ModelRecord.name == name.strip(),
        ModelRecord.alias == alias_v,
    )
    if active_only:
        statement = statement.where(ModelRecord.status == "active")
    row = session.exec(statement).first()
    if row is None:
        raise ModelNotFoundError(f"Model not found: name={name!r} alias={alias_v!r}")
    return row


def get_latest_model_by_name(
    session: Session,
    name: str,
    *,
    active_only: bool = True,
) -> ModelRecord:
    """Return the newest catalog row for ``name`` (by ``created_at``)."""
    statement = select(ModelRecord).where(ModelRecord.name == name.strip())
    if active_only:
        statement = statement.where(ModelRecord.status == "active")
    statement = statement.order_by(col(ModelRecord.created_at).desc())
    row = session.exec(statement).first()
    if row is None:
        raise ModelNotFoundError(f"Model not found: name={name!r}")
    return row


def list_models(
    session: Session,
    *,
    name: str | None = None,
    status: str | None = "active",
    alias: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[ModelRecord]:
    """List model records ordered by name, created_at desc."""
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(ModelRecord)
    if name:
        statement = statement.where(ModelRecord.name == name.strip())
    if status:
        statement = statement.where(ModelRecord.status == _validate_status(status))
    if alias:
        statement = statement.where(ModelRecord.alias == _validate_alias(alias))
    statement = (
        statement.order_by(col(ModelRecord.name), col(ModelRecord.created_at).desc())
        .offset(offset)
        .limit(limit)
    )
    return list(session.exec(statement).all())


def find_model_for_checkpoint(
    session: Session,
    *,
    name: str | None = None,
    artifact_uri: str | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
) -> ModelRecord | None:
    """Best-effort lookup used by validate/ab promote."""
    if mlflow_model_uri:
        row = session.exec(
            select(ModelRecord).where(ModelRecord.mlflow_model_uri == mlflow_model_uri)
        ).first()
        if row is not None:
            return row
    if name and registry_version:
        row = session.exec(
            select(ModelRecord).where(
                ModelRecord.name == name.strip(),
                ModelRecord.registry_version == str(registry_version),
            )
        ).first()
        if row is not None:
            return row
    if artifact_uri:
        normalized = normalize_uri(artifact_uri)
        row = session.exec(
            select(ModelRecord).where(ModelRecord.artifact_uri == normalized)
        ).first()
        if row is not None:
            return row
        # Also try unresolved absolute path form
        row = session.exec(
            select(ModelRecord).where(ModelRecord.artifact_uri == str(artifact_uri))
        ).first()
        if row is not None:
            return row
    return None


def set_artifact_file_id(
    session: Session,
    model_id: uuid.UUID | str,
    artifact_file_id: uuid.UUID | str,
) -> ModelRecord:
    """Attach a hashed weights file id to an existing model record.

    Args:
        session: Open SQLModel session.
        model_id: Target model UUID.
        artifact_file_id: Cataloged ``weights`` file id.

    Returns:
        Updated ``ModelRecord``.

    Raises:
        ModelNotFoundError: No row for ``model_id``.
        CatalogFileNotFoundError: No file row for ``artifact_file_id``.
        ValueError: The cataloged file is not ``kind=weights``.
    """
    row = get_model_by_id(session, model_id)
    file_row = get_file(session, artifact_file_id)
    if file_row.kind != "weights":
        raise ValueError(
            "artifact_file_id must reference a weights file, "
            f"got kind={file_row.kind!r}"
        )
    row.artifact_file_id = file_row.id
    row.updated_at = datetime.now(UTC)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def update_mlflow_mirror(
    session: Session,
    model_id: uuid.UUID,
    *,
    mlflow_run_id: str | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
) -> ModelRecord:
    """Store optional MLflow identifiers on an existing row."""
    row = get_model_by_id(session, model_id)
    if mlflow_run_id is not None:
        row.mlflow_run_id = mlflow_run_id
    if mlflow_model_uri is not None:
        row.mlflow_model_uri = mlflow_model_uri
    if registry_version is not None:
        row.registry_version = str(registry_version)
    row.updated_at = datetime.now(UTC)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row


def set_alias(
    session: Session,
    model_id: uuid.UUID | str,
    alias: str,
) -> ModelRecord:
    """Transactionally assign ``alias`` to ``model_id`` for its name.

    Locks **all** rows for the target ``name`` with a single ordered
    ``SELECT … FOR UPDATE`` (by ``id``), clears any prior holder of
    ``(name, alias)``, then sets the new one. One ordered name-group lock
    serializes concurrent promotes and avoids id-then-name deadlocks.
    Unique-index races and lock failures map to ``ModelAliasError``.

    Args:
        session: Open SQLModel session (caller should not nest commits oddly).
        model_id: Target model UUID.
        alias: ``production_ready`` or ``challenger``.

    Returns:
        Updated target ``ModelRecord``.
    """
    alias_v = _validate_alias(alias)
    if alias_v is None:
        raise ModelAliasError("alias is required")
    if isinstance(model_id, str):
        model_id = uuid.UUID(model_id)

    # Resolve name without a row lock so the name-group lock can use one
    # ordered FOR UPDATE (avoids locking by id, then by name).
    target = session.exec(select(ModelRecord).where(ModelRecord.id == model_id)).first()
    if target is None:
        raise ModelNotFoundError(f"Model not found: id={model_id}")
    if target.status != "active":
        raise ModelAliasError(f"Cannot set alias on retired model id={model_id}")
    name = target.name

    try:
        peers = list(
            session.exec(
                select(ModelRecord)
                .where(ModelRecord.name == name)
                .order_by(col(ModelRecord.id))
                .with_for_update()
            ).all()
        )
        locked_target = next((p for p in peers if p.id == model_id), None)
        if locked_target is None:
            raise ModelNotFoundError(f"Model not found: id={model_id}")
        if locked_target.status != "active":
            raise ModelAliasError(f"Cannot set alias on retired model id={model_id}")

        now = datetime.now(UTC)
        cleared = False
        for peer in peers:
            if peer.id == locked_target.id:
                continue
            if peer.alias == alias_v:
                peer.alias = None
                peer.updated_at = now
                session.add(peer)
                cleared = True
        # Flush clears before assign so unique (name, alias) never briefly doubles.
        if cleared:
            session.flush()

        locked_target.alias = alias_v
        locked_target.updated_at = now
        session.add(locked_target)
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise ModelAliasError(
            f"Alias {alias_v!r} already held for name={name!r}"
        ) from exc
    except OperationalError as exc:
        session.rollback()
        raise ModelAliasError(
            f"Alias update failed for name={name!r} (concurrent promote; retry)"
        ) from exc
    session.refresh(locked_target)
    return locked_target


def clear_alias(
    session: Session,
    *,
    name: str,
    alias: str,
) -> int:
    """Clear ``alias`` from all rows for ``name``. Returns rows updated."""
    alias_v = _validate_alias(alias)
    if alias_v is None:
        raise ModelAliasError("alias is required")
    rows = session.exec(
        select(ModelRecord)
        .where(ModelRecord.name == name.strip(), ModelRecord.alias == alias_v)
        .with_for_update()
    ).all()
    now = datetime.now(UTC)
    for row in rows:
        row.alias = None
        row.updated_at = now
        session.add(row)
    session.commit()
    return len(rows)


def retire_model(session: Session, model_id: uuid.UUID | str) -> ModelRecord:
    """Mark a model retired and clear its alias."""
    row = get_model_by_id(session, model_id)
    row.status = "retired"
    row.alias = None
    row.updated_at = datetime.now(UTC)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row
