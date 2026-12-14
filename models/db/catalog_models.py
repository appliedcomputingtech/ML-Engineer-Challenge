"""High-level helpers to register/promote models in the Postgres catalog."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from models.db.repositories.files import store_file
from models.db.repositories.models import (
    ModelNotFoundError,
    clear_alias,
    create_model_record,
    find_model_for_checkpoint,
    get_model_by_id,
    set_alias,
    update_mlflow_mirror,
)
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.models import ModelRecord, ModelRecordCreate
from models.db.uris import normalize_uri

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromoteResult:
    """Result of a Postgres catalog alias promote."""

    model_id: str
    name: str
    alias: str

    @property
    def catalog_uri(self) -> str:
        """Catalog-facing identity (not an MLflow ``models:/`` URI)."""
        return f"catalog:{self.name}/{self.alias}"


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
        except ValueError as exc:
            raise ValueError(f"Invalid dataset_id UUID: {dataset_id!r}") from exc
    weights_file_id = _store_local_weights(artifact_uri)
    with get_session() as session:
        row = create_model_record(
            session,
            ModelRecordCreate(
                name=name,
                model_type=model_type,
                artifact_uri=str(artifact_uri),
                architecture=architecture,
                variant=variant,
                dataset_id=ds_uuid,
                artifact_file_id=weights_file_id,
                metrics_json=metrics,
                stage=stage,
            ),
        )
    return row


def _local_existing_file(path: str | Path | None) -> Path | None:
    """Return an existing local file path, else ``None``."""
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return None
    uri = normalize_uri(raw)
    if "://" in uri:
        return None
    file_path = Path(uri)
    if file_path.is_file():
        return file_path
    return None


def _store_local_weights(artifact_uri: str | Path) -> uuid.UUID | None:
    """Hash local checkpoint bytes and return the catalog file id."""
    file_path = _local_existing_file(artifact_uri)
    if file_path is None:
        return None
    with get_session() as session:
        return store_file(session, file_path, "weights").id


def store_train_files(
    *,
    source_config: str | Path | None = None,
    output_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> None:
    """Catalog train configs, recipe, manifest, and weights when present.

    Missing paths are skipped so mocked trainers can still register a model
    row. Existing files are hashed through ``store_file``.
    """
    if not database_catalog_enabled():
        return
    pending: list[tuple[Path, str]] = []
    source = _local_existing_file(source_config)
    if source is not None:
        pending.append((source, "training_config"))
    if output_dir is not None:
        out = Path(str(output_dir))
        mapping = (
            (out / "config.yml", "resolved_config"),
            (out / "transforms_recipe.yml", "recipe"),
            (out / "data.yaml", "resolved_config"),
            (out / "metrics.json", "manifest"),
        )
        for candidate, kind in mapping:
            existing = _local_existing_file(candidate)
            if existing is not None:
                pending.append((existing, kind))
    weights = _local_existing_file(checkpoint)
    if weights is not None:
        pending.append((weights, "weights"))
    if not pending:
        return
    with get_session() as session:
        for path, kind in pending:
            store_file(session, path, kind)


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


def promote_model_alias(
    *,
    alias: str,
    name: str | None = None,
    artifact_uri: str | Path | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
    model_id: str | None = None,
    clear_challenger: bool = False,
) -> PromoteResult | None:
    """Set a catalog alias in Postgres (SoT). MLflow is not updated.

    When the DB is disabled, returns ``None`` without error. When enabled but
    no matching row is found, logs a warning and returns ``None``.
    """
    if not database_catalog_enabled():
        return None
    with get_session() as session:
        row = None
        if model_id:
            try:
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
        updated = set_alias(session, row.id, alias)
        clear_name = name or updated.name
        if clear_challenger and clear_name:
            clear_alias(session, name=clear_name, alias="challenger")
        return PromoteResult(
            model_id=str(updated.id),
            name=updated.name,
            alias=alias,
        )


def promote_production_ready(
    *,
    name: str | None = None,
    artifact_uri: str | Path | None = None,
    mlflow_model_uri: str | None = None,
    registry_version: str | None = None,
    model_id: str | None = None,
    clear_challenger: bool = False,
) -> PromoteResult | None:
    """Set ``production_ready`` in Postgres (SoT)."""
    return promote_model_alias(
        alias="production_ready",
        name=name,
        artifact_uri=artifact_uri,
        mlflow_model_uri=mlflow_model_uri,
        registry_version=registry_version,
        model_id=model_id,
        clear_challenger=clear_challenger,
    )
