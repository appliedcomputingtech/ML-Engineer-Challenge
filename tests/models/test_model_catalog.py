"""Tests for model catalog repository, resolve, CLI, and API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from models.db.catalog_models import (
    attach_mlflow_mirror,
    promote_production_ready,
    register_trained_model,
)
from models.db.repositories.models import (
    ModelAliasError,
    get_model_by_name_alias,
    list_models,
    retire_model,
    set_alias,
)
from models.db.resolve_model import resolve_model
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.model_cli import main as model_cli_main


def _write_ckpt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"ckpt")
    return path


def test_create_model_stores_absolute_artifact(catalog_db: Path) -> None:
    ckpt = _write_ckpt(catalog_db / "weights" / "best.pt")
    row = register_trained_model(
        name="effnet_demo",
        model_type="classification",
        artifact_uri=str(ckpt),
        architecture="efficientnet",
        variant="efficientnet_b0",
    )
    assert row is not None
    assert Path(row.artifact_uri).is_absolute()
    assert row.artifact_uri == str(ckpt.resolve())
    assert row.status == "active"
    assert row.alias is None


def test_set_alias_moves_production_ready(catalog_db: Path) -> None:
    a = register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "a.pt")),
    )
    b = register_trained_model(
        name="demo",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "b.pt")),
    )
    assert a and b
    with get_session() as session:
        set_alias(session, a.id, "production_ready")
        set_alias(session, b.id, "production_ready")
        winner = get_model_by_name_alias(session, "demo", "production_ready")
        assert winner.id == b.id
        rows = list_models(session, name="demo", status=None)
        holders = [r for r in rows if r.alias == "production_ready"]
        assert len(holders) == 1


def test_resolve_model_by_alias_skips_retired(catalog_db: Path) -> None:
    row = register_trained_model(
        name="res",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "r.pt")),
    )
    assert row is not None
    with get_session() as session:
        set_alias(session, row.id, "production_ready")
        retire_model(session, row.id)
    with pytest.raises(FileNotFoundError):
        resolve_model(name="res", alias="production_ready")


def test_resolve_model_by_id(catalog_db: Path) -> None:
    row = register_trained_model(
        name="res",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "r2.pt")),
    )
    assert row is not None
    resolved = resolve_model(model_id=str(row.id))
    assert resolved.model_id == str(row.id)
    assert Path(resolved.artifact_uri).exists()


def test_cannot_alias_retired(catalog_db: Path) -> None:
    row = register_trained_model(
        name="x",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "x.pt")),
    )
    assert row is not None
    with get_session() as session:
        retire_model(session, row.id)
        with pytest.raises(ModelAliasError):
            set_alias(session, row.id, "production_ready")


def test_set_alias_maps_integrity_error(catalog_db: Path, monkeypatch) -> None:
    """Unique-index races must surface as ModelAliasError, not a raw 500."""
    from sqlalchemy.exc import IntegrityError

    row = register_trained_model(
        name="race",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "race.pt")),
    )
    assert row is not None
    with get_session() as session:

        def boom() -> None:
            raise IntegrityError("INSERT", {}, Exception("uq_model_records_name_alias"))

        monkeypatch.setattr(session, "commit", boom)
        with pytest.raises(ModelAliasError, match="already held"):
            set_alias(session, row.id, "production_ready")


def test_set_alias_maps_operational_error(catalog_db: Path, monkeypatch) -> None:
    """Deadlock / lock failures must surface as ModelAliasError, not a raw 500."""
    from sqlalchemy.exc import OperationalError

    row = register_trained_model(
        name="deadlock",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "deadlock.pt")),
    )
    assert row is not None
    with get_session() as session:

        def boom() -> None:
            raise OperationalError("SELECT", {}, Exception("deadlock detected"))

        monkeypatch.setattr(session, "commit", boom)
        with pytest.raises(ModelAliasError, match="concurrent promote"):
            set_alias(session, row.id, "production_ready")


def test_promote_by_model_id_alone(catalog_db: Path) -> None:
    """Catalog promote works with model_id even when registry version is absent."""
    ckpt = _write_ckpt(catalog_db / "mid_only.pt")
    row = register_trained_model(
        name="mid_only",
        model_type="classification",
        artifact_uri=str(ckpt),
    )
    assert row is not None
    promoted = promote_production_ready(model_id=str(row.id))
    assert promoted is not None
    assert promoted.model_id == str(row.id)
    assert promoted.catalog_uri == "catalog:mid_only/production_ready"


def test_promote_helper_and_mlflow_mirror(catalog_db: Path) -> None:
    ckpt = _write_ckpt(catalog_db / "p.pt")
    row = register_trained_model(
        name="promo",
        model_type="classification",
        artifact_uri=str(ckpt),
    )
    assert row is not None
    attach_mlflow_mirror(
        row.id,
        mlflow_run_id="run123",
        mlflow_model_uri="models:/promo/1",
        registry_version="1",
    )
    promoted = promote_production_ready(
        name="promo",
        mlflow_model_uri="models:/promo/1",
        registry_version="1",
        artifact_uri=str(ckpt),
    )
    assert promoted is not None
    assert promoted.model_id == str(row.id)
    assert promoted.catalog_uri == "catalog:promo/production_ready"
    resolved = resolve_model(name="promo", alias="production_ready")
    assert resolved.mlflow_model_uri == "models:/promo/1"


def test_model_cli_list_promote(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = register_trained_model(
        name="cli_model",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "cli.pt")),
    )
    assert row is not None
    assert model_cli_main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1
    assert (
        model_cli_main(
            ["promote", "--id", str(row.id), "--alias", "production_ready", "--json"]
        )
        == 0
    )
    promoted = json.loads(capsys.readouterr().out)
    assert promoted["alias"] == "production_ready"


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app, headers={"X-API-Key": "test-api-key"}) as client:
        yield client
    reset_engine()


def test_api_models_list_alias_retire(api_client: TestClient, catalog_db: Path) -> None:
    row = register_trained_model(
        name="api_model",
        model_type="classification",
        artifact_uri=str(_write_ckpt(catalog_db / "api.pt")),
    )
    assert row is not None
    listed = api_client.get("/models")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    alias = api_client.post(
        f"/models/{row.id}/alias",
        json={"alias": "production_ready"},
    )
    assert alias.status_code == 200
    assert alias.json()["alias"] == "production_ready"

    retired = api_client.post(f"/models/{row.id}/retire")
    assert retired.status_code == 200
    assert retired.json()["status"] == "retired"
    assert retired.json()["alias"] is None
