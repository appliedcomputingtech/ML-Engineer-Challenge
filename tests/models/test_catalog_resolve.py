"""Unit tests for catalog-first checkpoint resolve."""

from __future__ import annotations

from pathlib import Path

import pytest

from models.db.catalog_models import attach_mlflow_mirror, register_trained_model
from models.db.session import get_session
from models.db.repositories.models import set_alias
from models.mlflow_tracking.resolve import resolve_optimize_checkpoint


def test_resolve_alias_requires_catalog(tmp_path: Path, mlflow_env: Path) -> None:
    with pytest.raises(RuntimeError, match="database.enabled"):
        resolve_optimize_checkpoint(
            weights_path=None,
            download_dir=tmp_path / "dl",
            mlflow_model_name="demo",
            mlflow_model_alias="production_ready",
        )


def test_resolve_alias_from_catalog_artifact(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
) -> None:
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    row = register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(ckpt),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row is not None
    attach_mlflow_mirror(
        row.id,
        mlflow_model_uri="models:/demo/1",
        registry_version="1",
    )
    with get_session() as session:
        set_alias(session, row.id, "production_ready")

    resolved = resolve_optimize_checkpoint(
        weights_path=None,
        download_dir=tmp_path / "dl",
        mlflow_model_name="demo",
        mlflow_model_alias="production_ready",
    )
    assert resolved.source == "catalog"
    assert resolved.model_id == str(row.id)
    assert Path(resolved.weights_path).resolve() == ckpt.resolve()
    assert resolved.model_uri == "models:/demo/1"
    assert resolved.version == "1"


def test_resolve_name_only_uses_latest_catalog_row(
    tmp_path: Path, mlflow_env: Path, catalog_db: Path
) -> None:
    older = tmp_path / "old.pt"
    newer = tmp_path / "new.pt"
    older.write_bytes(b"old")
    newer.write_bytes(b"new")
    register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(older),
    )
    latest = register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(newer),
    )
    assert latest is not None

    resolved = resolve_optimize_checkpoint(
        weights_path=None,
        download_dir=tmp_path / "dl",
        mlflow_model_name="demo",
    )
    assert resolved.source == "catalog"
    assert resolved.model_id == str(latest.id)
    assert Path(resolved.weights_path).resolve() == newer.resolve()


def test_resolve_model_id(tmp_path: Path, mlflow_env: Path, catalog_db: Path) -> None:
    ckpt = tmp_path / "id.pt"
    ckpt.write_bytes(b"id")
    row = register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(ckpt),
    )
    assert row is not None
    resolved = resolve_optimize_checkpoint(
        weights_path=None,
        download_dir=tmp_path / "dl",
        model_id=str(row.id),
    )
    assert resolved.model_id == str(row.id)
    assert resolved.source == "catalog"
