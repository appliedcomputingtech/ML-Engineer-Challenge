"""Tests for dataset catalog repository, seed, CLI, and API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from models.dataset_cli import main as dataset_cli_main
from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.seed import seed_default_datasets
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
    load_database_settings,
)
from models.db.tables.datasets import DatasetCreate


@pytest.fixture
def catalog_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the catalog at an isolated SQLite file and create tables."""
    db_path = tmp_path / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{db_path}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    init_db(load_database_settings())
    yield tmp_path
    reset_engine()


def test_create_dataset_stores_absolute_root(catalog_db: Path) -> None:
    root = catalog_db / "data" / "cifar"
    root.mkdir(parents=True)
    payload = DatasetCreate(
        slug="cifar100",
        version="1",
        display_name="CIFAR-100",
        format="cifar100",
        root_uri=str(root),
        num_classes=100,
    )
    with get_session() as session:
        row = create_dataset(session, payload)
        assert Path(row.root_uri).is_absolute()
        assert row.root_uri == str(root.resolve())
        assert row.id is not None


def test_create_dataset_rejects_duplicate(catalog_db: Path) -> None:
    root = catalog_db / "ds"
    root.mkdir()
    payload = DatasetCreate(
        slug="tiny_imagenet",
        display_name="Tiny",
        format="tiny_imagenet",
        root_uri=str(root),
        num_classes=200,
    )
    with get_session() as session:
        create_dataset(session, payload)
        with pytest.raises(DatasetAlreadyExistsError):
            create_dataset(session, payload)


def test_create_dataset_rejects_bad_format(catalog_db: Path) -> None:
    payload = DatasetCreate(
        slug="x",
        display_name="x",
        format="not_a_format",
        root_uri=str(catalog_db),
    )
    with get_session() as session:
        with pytest.raises(ValueError, match="Unsupported dataset format"):
            create_dataset(session, payload)


def test_create_dataset_normalizes_file_uri(catalog_db: Path) -> None:
    root = catalog_db / "data" / "file_uri"
    root.mkdir(parents=True)
    payload = DatasetCreate(
        slug="cifar100",
        display_name="CIFAR-100",
        format="cifar100",
        root_uri=root.resolve().as_uri(),
        num_classes=100,
    )
    with get_session() as session:
        row = create_dataset(session, payload)
        assert row.root_uri == str(root.resolve())
        assert Path(row.root_uri).exists()


@pytest.mark.parametrize("field", ["slug", "display_name"])
def test_dataset_create_rejects_whitespace_only_names(field: str) -> None:
    kwargs = {
        "slug": "ok",
        "display_name": "Ok",
        "format": "cifar100",
        "root_uri": "/tmp/data",
        field: "   ",
    }
    with pytest.raises(ValidationError):
        DatasetCreate(**kwargs)


def test_get_and_list_datasets(catalog_db: Path) -> None:
    root = catalog_db / "r"
    root.mkdir()
    with get_session() as session:
        created = create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                display_name="CIFAR",
                format="cifar100",
                root_uri=str(root),
                version="2",
            ),
        )
        by_id = get_dataset_by_id(session, created.id)
        by_slug = get_dataset_by_slug_version(session, "cifar100", "2")
        assert by_id.id == created.id
        assert by_slug.id == created.id
        rows = list_datasets(session, slug="cifar100")
        assert len(rows) == 1


def test_get_missing_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(DatasetNotFoundError):
            get_dataset_by_slug_version(session, "missing", "1")


def test_seed_default_datasets_idempotent(catalog_db: Path) -> None:
    with get_session() as session:
        first = seed_default_datasets(session, require_exists=False, base=catalog_db)
        second = seed_default_datasets(session, require_exists=False, base=catalog_db)
    assert len(first) == 2
    assert {r.slug for r in first} == {"cifar100", "tiny_imagenet"}
    assert {r.id for r in first} == {r.id for r in second}
    assert all(Path(r.root_uri).is_absolute() for r in first)


def test_seed_require_exists_fails(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(FileNotFoundError):
            seed_default_datasets(
                session,
                require_exists=True,
                base=catalog_db / "empty_base",
            )


def test_dataset_cli_register_list_get(
    catalog_db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = catalog_db / "cli_root"
    root.mkdir()
    assert (
        dataset_cli_main(
            [
                "register",
                "--slug",
                "cifar100",
                "--format",
                "cifar100",
                "--root",
                str(root),
                "--num-classes",
                "100",
                "--json",
            ]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert Path(created["root_uri"]).is_absolute()

    assert dataset_cli_main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1

    assert dataset_cli_main(["get", "--id", created["id"], "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["id"] == created["id"]

    assert (
        dataset_cli_main(["get", "--slug", "cifar100", "--version", "1", "--json"]) == 0
    )


def test_dataset_cli_seed(catalog_db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert dataset_cli_main(["seed", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 2


def test_dataset_cli_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": False}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, "sqlite:///:memory:")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    reset_engine()
    assert dataset_cli_main(["list"]) == 1


@pytest.fixture
def api_client(catalog_db: Path) -> TestClient:
    """FastAPI TestClient bound to the isolated SQLite catalog."""
    # Import after env is configured so lifespan/init use the test DB.
    from api.main import app

    reset_engine()
    init_db(load_database_settings())
    with TestClient(app) as client:
        yield client
    reset_engine()


def test_api_create_list_get(api_client: TestClient, catalog_db: Path) -> None:
    root = catalog_db / "api_root"
    root.mkdir()
    payload = {
        "slug": "cifar100",
        "version": "1",
        "display_name": "CIFAR-100",
        "format": "cifar100",
        "root_uri": str(root),
        "num_classes": 100,
        "split_default": "train",
    }
    created = api_client.post("/datasets", json=payload)
    assert created.status_code == 201, created.text
    body = created.json()
    assert Path(body["root_uri"]).is_absolute()

    listed = api_client.get("/datasets")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    by_id = api_client.get(f"/datasets/{body['id']}")
    assert by_id.status_code == 200
    assert by_id.json()["slug"] == "cifar100"

    by_slug = api_client.get("/datasets/by-slug/cifar100", params={"version": "1"})
    assert by_slug.status_code == 200
    assert by_slug.json()["id"] == body["id"]


def test_api_conflict_and_not_found(api_client: TestClient, catalog_db: Path) -> None:
    root = catalog_db / "api_root2"
    root.mkdir()
    payload = {
        "slug": "tiny_imagenet",
        "display_name": "Tiny",
        "format": "tiny_imagenet",
        "root_uri": str(root),
        "num_classes": 200,
    }
    assert api_client.post("/datasets", json=payload).status_code == 201
    conflict = api_client.post("/datasets", json=payload)
    assert conflict.status_code == 409

    missing = api_client.get("/datasets/by-slug/nope")
    assert missing.status_code == 404


def test_api_health(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_api_rejects_bad_format(api_client: TestClient, catalog_db: Path) -> None:
    resp = api_client.post(
        "/datasets",
        json={
            "slug": "x",
            "display_name": "x",
            "format": "nope",
            "root_uri": str(catalog_db),
        },
    )
    assert resp.status_code == 422


def test_api_rejects_whitespace_only_slug(api_client: TestClient, catalog_db: Path) -> None:
    resp = api_client.post(
        "/datasets",
        json={
            "slug": "   ",
            "display_name": "x",
            "format": "cifar100",
            "root_uri": str(catalog_db),
        },
    )
    assert resp.status_code == 422


def test_api_disabled_when_database_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{tmp_path / 'x.db'}", "enabled": False}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    reset_engine()

    from api.main import app

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        listed = client.get("/datasets")
        assert listed.status_code == 503
        assert "database.enabled is false" in listed.json()["detail"]
    reset_engine()
