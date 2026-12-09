"""Resolve model weights from the Postgres model catalog."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

from models.db.repositories.models import (
    ModelNotFoundError,
    get_model_by_id,
    get_model_by_name_alias,
)
from models.db.session import get_session
from models.db.settings import load_database_settings


@dataclass(frozen=True)
class ResolvedModel:
    """Concrete checkpoint location from the model catalog."""

    model_id: str
    name: str
    artifact_uri: str
    alias: str | None = None
    mlflow_model_uri: str | None = None
    registry_version: str | None = None
    status: str = "active"


def resolve_model(
    *,
    model_id: str | None = None,
    name: str | None = None,
    alias: str | None = None,
    require_exists: bool = True,
    active_only: bool = True,
) -> ResolvedModel:
    """Resolve a catalog model by id or ``(name, alias)``.

    Args:
        model_id: Canonical model UUID.
        name: Model family name (with ``alias``).
        alias: ``production_ready`` / ``challenger``.
        require_exists: When True, require ``artifact_uri`` on disk.
        active_only: When resolving by alias, skip retired rows.

    Returns:
        ``ResolvedModel`` with absolute ``artifact_uri``.

    Raises:
        ValueError: Incomplete identity.
        FileNotFoundError: Missing row or missing weights file.
        RuntimeError: Database disabled.
    """
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError(
            "Model catalog resolve requires database.enabled=true "
            "(or unset DATABASE_ENABLED / enable configs/database.yml)."
        )

    with get_session(settings) as session:
        if model_id:
            try:
                row = get_model_by_id(session, model_id)
            except ModelNotFoundError as exc:
                raise FileNotFoundError(str(exc)) from exc
            if active_only and row.status != "active":
                raise FileNotFoundError(
                    f"Model id={model_id} is {row.status}; "
                    "pass active_only=False to load retired rows by id"
                )
        elif name and alias:
            try:
                row = get_model_by_name_alias(
                    session, name, alias, active_only=active_only
                )
            except ModelNotFoundError as exc:
                raise FileNotFoundError(str(exc)) from exc
        else:
            raise ValueError("Provide model_id or (name and alias)")

        artifact = row.artifact_uri
        resolved = ResolvedModel(
            model_id=str(row.id),
            name=row.name,
            artifact_uri=artifact,
            alias=row.alias,
            mlflow_model_uri=row.mlflow_model_uri,
            registry_version=row.registry_version,
            status=row.status,
        )

    if require_exists and not Path(resolved.artifact_uri).exists():
        raise FileNotFoundError(
            f"Model artifact not found on disk: {resolved.artifact_uri} "
            f"(model_id={resolved.model_id})"
        )
    return resolved


def try_uuid(value: str | None) -> uuid.UUID | None:
    """Parse a UUID string or return None."""
    if not value:
        return None
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return None
