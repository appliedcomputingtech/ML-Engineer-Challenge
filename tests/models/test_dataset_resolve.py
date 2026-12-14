"""Tests for catalog/path dataset resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from models.data.resolve import (
    materialize_dataset_spec,
    parse_dataset_mapping,
    resolve_dataset_spec,
)
from models.data.specs import DatasetSpec
from models.db.repositories.datasets import create_dataset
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
from models.training.config import load_train_config
from models.validation.config import load_validate_config


@pytest.fixture
def catalog_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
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


def test_parse_requires_name_or_catalog_ref() -> None:
    with pytest.raises(ValueError, match="name"):
        parse_dataset_mapping({"split": "train"}, "train")


def test_path_fallback_resolve(tmp_path: Path) -> None:
    root = tmp_path / "cifar"
    root.mkdir()
    spec = DatasetSpec(name="cifar100", root=str(root), split="train")
    resolved = resolve_dataset_spec(spec)
    assert resolved.name == "cifar100"
    assert Path(resolved.root) == root.resolve()
    assert resolved.dataset_id is None


def test_slug_resolve_from_catalog(catalog_db: Path) -> None:
    root = catalog_db / "tiny"
    root.mkdir()
    with get_session() as session:
        create_dataset(
            session,
            DatasetCreate(
                slug="tiny_imagenet",
                version="1",
                display_name="Tiny",
                format="tiny_imagenet",
                root_uri=str(root),
                num_classes=200,
            ),
        )
    spec = DatasetSpec(slug="tiny_imagenet", version="1", split="val")
    materialized = materialize_dataset_spec(spec)
    assert materialized.name == "tiny_imagenet"
    assert Path(materialized.root) == root.resolve()
    assert materialized.dataset_id is not None
    assert materialized.slug == "tiny_imagenet"


def test_dataset_id_resolve(catalog_db: Path) -> None:
    root = catalog_db / "c"
    root.mkdir()
    with get_session() as session:
        row = create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                display_name="CIFAR",
                format="cifar100",
                root_uri=str(root),
                num_classes=100,
            ),
        )
        dataset_id = str(row.id)
    resolved = resolve_dataset_spec(DatasetSpec(dataset_id=dataset_id, split="train"))
    assert resolved.name == "cifar100"
    assert resolved.dataset_id == dataset_id


def test_missing_catalog_row_fails(catalog_db: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_dataset_spec(DatasetSpec(slug="missing", version="1", split="train"))


def test_catalog_disabled_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": "sqlite:///:memory:", "enabled": False}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")
    monkeypatch.setenv(ENV_DATABASE_URL, "sqlite:///:memory:")
    reset_engine()
    with pytest.raises(RuntimeError, match="database.enabled"):
        resolve_dataset_spec(DatasetSpec(slug="cifar100", split="train"))


def test_train_yaml_slug_loads_when_seeded(catalog_db: Path) -> None:
    # Point seed roots at real default paths if present; else create stubs.
    with get_session() as session:
        seed_default_datasets(session, require_exists=False, base=Path.cwd())
        # Ensure roots exist for materialize(require_exists=True)
        for slug in ("cifar100", "tiny_imagenet", "coco_sample"):
            from models.db.repositories.datasets import get_dataset_by_slug_version

            row = get_dataset_by_slug_version(session, slug, "1")
            Path(row.root_uri).mkdir(parents=True, exist_ok=True)
            if slug == "coco_sample":
                data_yaml = Path(row.root_uri) / "data.yaml"
                if not data_yaml.exists():
                    data_yaml.write_text(
                        "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
                    )

    config = load_train_config("configs/train/efficientnet_b0_tiny_imagenet.yml")
    assert config.data.train_dataset is not None
    assert config.data.train_dataset.name == "tiny_imagenet"
    assert config.data.train_dataset.dataset_id is not None
    assert Path(config.data.train_dataset.root or "").is_absolute()

    yolo = load_train_config("configs/train/yolov8n_coco_sample.yml")
    assert yolo.data.dataset_id is not None
    assert Path(yolo.data.yolo_data_yaml).name == "data.yaml"


def test_validate_yaml_slug_loads_when_seeded(catalog_db: Path) -> None:
    with get_session() as session:
        seed_default_datasets(session, require_exists=False, base=Path.cwd())
        from models.db.repositories.datasets import get_dataset_by_slug_version

        row = get_dataset_by_slug_version(session, "tiny_imagenet", "1")
        Path(row.root_uri).mkdir(parents=True, exist_ok=True)

    config = load_validate_config("configs/validate/efficientnet_b0_tiny_imagenet.yml")
    assert config.eval.dataset.name == "tiny_imagenet"
    assert config.eval.dataset.dataset_id is not None
