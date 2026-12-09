"""High-level helpers to register/promote models in the Postgres catalog."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from models.db.repositories.models import (
    ModelNotFoundError,
    clear_alias,
    create_model_record,
    find_model_for_checkpoint,
    set_alias,
    update_mlflow_mirror,
)
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.models import ModelRecord, ModelRecordCreate

logger = logging.getLogger(__name__)


def database_catalog_enabled() -> bool:
    """Return True when the operational catalog DB is enabled."""
    return bool(load_database_settings().enabled)


def register_trained_model(
    *,
    name: str,
    model_type: str,
    artifact_uri: str | Path,
    architecture: str | None = None,
    variant: str | None = None,
    dataset_id: str | None = None,
    metrics: dict[str, Any] | None = None,
    stage: str = "train",
) -> ModelRecord | None:
    """Insert a model_records row when the catalog DB is enabled.

    Returns:
        Created row, or ``None`` when the database is disabled.
    """
    if not database_catalog_enabled():
        return None
    ds_uuid: uuid.UUID | None = None
    if dataset_id:
        try:
            ds_uuid = uuid.UUID(str(dataset_id))
        except ValueError:
            ds_uuid = None
    with get_session() as session:
        return create_model_record(
            session,
            ModelRecordCreate(
                name=name,
                model_type=model_type,
                artifact_uri=str(artifact_uri),
                architecture=architecture,
                variant=variant,
                dataset_id=ds_uuid,
                metrics_json=metrics,
                stage=stage,
            ),
        )


def attach_mlflow_mirror(
    model_id: str | uuid.UUID,
    *,
    mlflow_run_id: str | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
) -> ModelRecord | None:
    """Best-effort write of MLflow identifiers onto a catalog row."""
    if not database_catalog_enabled():
        return None
    with get_session() as session:
        return update_mlflow_mirror(
            session,
            uuid.UUID(str(model_id)),
            mlflow_run_id=mlflow_run_id,
            mlflow_model_uri=mlflow_model_uri,
            registry_version=registry_version,
        )


def promote_production_ready(
    *,
    name: str | None = None,
    artifact_uri: str | Path | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
    model_id: str | None = None,
    clear_challenger: bool = False,
) -> str | None:
    """Set ``production_ready`` in Postgres (SoT). Returns model id or None.

    When the DB is disabled, returns ``None`` without error. When enabled but
    no matching row is found, logs a warning and returns ``None`` so optional
    MLflow mirroring can still proceed.
    """
    if not database_catalog_enabled():
        return None
    with get_session() as session:
        row = None
        if model_id:
            try:
                from models.db.repositories.models import get_model_by_id

                row = get_model_by_id(session, model_id)
            except ModelNotFoundError:
                row = None
        if row is None:
            row = find_model_for_checkpoint(
                session,
                name=name,
                artifact_uri=str(artifact_uri) if artifact_uri else None,
                mlflow_model_uri=mlflow_model_uri,
                registry_version=(
                    str(registry_version) if registry_version is not None else None
                ),
            )
        if row is None:
            logger.warning(
                "No model_records row to promote "
                "(name=%s version=%s uri=%s); skipping Postgres alias",
                name,
                registry_version,
                mlflow_model_uri,
            )
            return None
        updated = set_alias(session, row.id, "production_ready")
        if clear_challenger and name:
            clear_alias(session, name=name, alias="challenger")
        return str(updated.id)
