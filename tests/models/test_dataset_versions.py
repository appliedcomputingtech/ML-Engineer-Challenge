"""Tests for immutable, content-addressed dataset versions."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DatabaseError

from models.data.resolve import resolve_dataset_spec
from models.data.specs import DatasetSpec
from models.db.dataset_manifest import compute_dataset_content_hash
from models.db.hashing import hash_local_path
from models.db.migrations import _ensure_dataset_immutability_triggers
from models.db.repositories.datasets import (
    DatasetHashMismatchError,
    DatasetImmutableError,
    DatasetNotFoundError,
    create_dataset,
    delete_dataset,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
    update_dataset,
)
from models.db.seed import CIFAR100_DATASET_ID, seed_default_datasets
from models.db.session import get_engine, get_session
from models.db.tables.datasets import DatasetCreate
from tests.models.conftest import ensure_default_dataset_roots


def _payload(root: Path, slug: str = "folder_ds") -> DatasetCreate:
    return DatasetCreate(
        slug=slug,
        display_name=slug,
        format="image_folder",
        root_uri=str(root),
        num_classes=2,
    )


def test_manifest_hash_changes_with_bytes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    (root / "a.txt").write_text("one")
    first = compute_dataset_content_hash(root)
    (root / "a.txt").write_text("two")
    second = compute_dataset_content_hash(root)
    assert first != second
    with pytest.raises(FileNotFoundError):
        compute_dataset_content_hash(tmp_path / "nope")


def test_manifest_hash_ignores_restored_mtime(tmp_path: Path) -> None:
    root = tmp_path / "mtime"
    root.mkdir()
    sample = root / "a.bin"
    sample.write_bytes(b"aaaa")
    stat = sample.stat()
    first = compute_dataset_content_hash(root)
    sample.write_bytes(b"bbbb")
    os.utime(sample, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = compute_dataset_content_hash(root)
    assert first != second


def test_directory_lineage_hash_matches_catalog_hash(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.txt").write_text("one")
    assert hash_local_path(root).sha256 == compute_dataset_content_hash(root)


def test_remote_uri_hash_is_rejected() -> None:
    with pytest.raises(ValueError, match="local filesystem path"):
        compute_dataset_content_hash("s3://bucket/data")


def test_reregister_identical_content_reuses_version(catalog_db: Path) -> None:
    root = catalog_db / "same"
    root.mkdir()
    (root / "x.bin").write_bytes(b"abc")
    with get_session() as session:
        first = create_dataset(session, _payload(root))
        second = create_dataset(session, _payload(root))
        assert first.id == second.id
        assert first.version == "1"
        assert first.content_hash == compute_dataset_content_hash(root)
        assert len(list_datasets(session, slug="folder_ds")) == 1


def test_changed_content_creates_next_version(catalog_db: Path) -> None:
    root = catalog_db / "changed"
    root.mkdir()
    (root / "x.bin").write_bytes(b"v1")
    with get_session() as session:
        first = create_dataset(session, _payload(root, slug="evolve"))
        (root / "x.bin").write_bytes(b"v2")
        second = create_dataset(session, _payload(root, slug="evolve"))
        assert second.id != first.id
        assert second.version == "2"
        assert second.content_hash != first.content_hash
        kept = get_dataset_by_id(session, first.id)
        assert kept.version == "1"
        assert kept.root_uri == first.root_uri


def test_requested_free_version_is_honored(catalog_db: Path) -> None:
    root = catalog_db / "versioned"
    root.mkdir()
    (root / "x.bin").write_bytes(b"one")
    with get_session() as session:
        first = create_dataset(session, _payload(root, slug="ver"))
        (root / "x.bin").write_bytes(b"two")
        payload = _payload(root, slug="ver")
        payload.version = "99"
        second = create_dataset(session, payload)
        assert first.version == "1"
        assert second.version == "99"


def test_mismatched_client_hash_is_rejected(catalog_db: Path) -> None:
    root = catalog_db / "hashignore"
    root.mkdir()
    (root / "x.bin").write_bytes(b"z")
    payload = _payload(root, slug="hashignore")
    payload.content_hash = "0" * 64
    with get_session() as session:
        with pytest.raises(ValueError, match="content_hash"):
            create_dataset(session, payload)


def test_resolve_rejects_mutated_catalog_bytes(catalog_db: Path) -> None:
    root = catalog_db / "mutate"
    root.mkdir()
    (root / "x.bin").write_bytes(b"one")
    with get_session() as session:
        row = create_dataset(session, _payload(root, slug="mutate"))
        dataset_id = str(row.id)
    (root / "x.bin").write_bytes(b"two")
    with pytest.raises(DatasetHashMismatchError, match="hash mismatch"):
        resolve_dataset_spec(DatasetSpec(dataset_id=dataset_id, split="train"))


def test_null_hash_is_backfilled_on_reregister(catalog_db: Path) -> None:
    root = catalog_db / "legacyhash"
    root.mkdir()
    (root / "x.bin").write_bytes(b"legacy")
    with get_session() as session:
        row = create_dataset(session, _payload(root, slug="legacyhash"))
        row_id = row.id
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS datasets_no_update"))
        conn.execute(
            text("UPDATE datasets SET content_hash = NULL WHERE slug = 'legacyhash'")
        )
    from models.db.session import init_db
    from models.db.settings import load_database_settings

    init_db(load_database_settings())
    with get_session() as session:
        again = create_dataset(session, _payload(root, slug="legacyhash"))
        assert again.id == row_id
        assert again.version == "1"
        assert again.content_hash == compute_dataset_content_hash(root)
        assert len(list_datasets(session, slug="legacyhash")) == 1


def test_list_datasets_orders_numeric_versions(catalog_db: Path) -> None:
    root = catalog_db / "order"
    root.mkdir()
    with get_session() as session:
        for index in range(10):
            (root / "x.bin").write_text(str(index))
            create_dataset(session, _payload(root, slug="order"))
        assert [row.version for row in list_datasets(session, slug="order")] == [
            str(index) for index in range(1, 11)
        ]


def test_dataset_update_and_delete_are_rejected(catalog_db: Path) -> None:
    root = catalog_db / "locked"
    root.mkdir()
    with get_session() as session:
        row = create_dataset(session, _payload(root, slug="locked"))
        row.notes = "mutated"
        with pytest.raises(DatasetImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        loaded = get_dataset_by_id(session, row.id)
        session.delete(loaded)
        with pytest.raises(DatasetImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        assert get_dataset_by_id(session, row.id).id == row.id

    with pytest.raises(DatasetImmutableError, match="cannot be updated"):
        update_dataset()
    with pytest.raises(DatasetImmutableError, match="cannot be deleted"):
        delete_dataset()

    engine = get_engine()
    with engine.begin() as conn:
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("UPDATE datasets SET notes = 'x'"))
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("DELETE FROM datasets"))


def test_dataset_triggers_postgres_sql() -> None:
    engine = MagicMock()
    engine.dialect.name = "postgresql"
    conn = MagicMock()
    engine.begin.return_value.__enter__.return_value = conn
    _ensure_dataset_immutability_triggers(engine)
    statements = [str(call.args[0]) for call in conn.execute.call_args_list]
    joined = "\n".join(statements)
    assert "datasets_no_truncate" in joined


def test_seed_changed_content_creates_new_version(catalog_db: Path) -> None:
    ensure_default_dataset_roots(catalog_db)
    with get_session() as session:
        first = seed_default_datasets(session, require_exists=True, base=catalog_db)
        cifar = next(row for row in first if row.slug == "cifar100")
        cifar_id = cifar.id
        root = Path(cifar.root_uri)
    (root / "marker.bin").write_bytes(b"new-bytes")
    with get_session() as session:
        second = seed_default_datasets(session, require_exists=True, base=catalog_db)
        cifar_v2 = next(row for row in second if row.slug == "cifar100")
        assert cifar_v2.id != cifar_id
        assert cifar_v2.version == "2"
        versions = list_datasets(session, slug="cifar100")
        assert {row.version for row in versions} == {"1", "2"}
        kept = get_dataset_by_slug_version(session, "cifar100", "1")
        assert kept.id == cifar_id


def test_seed_rewrite_keeps_v1_when_later_version_exists(catalog_db: Path) -> None:
    ensure_default_dataset_roots(catalog_db)
    root = catalog_db / "legacy_cifar"
    root.mkdir()
    (root / "a.bin").write_bytes(b"v1")
    with get_session() as session:
        create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                version="1",
                display_name="CIFAR-100",
                format="cifar100",
                root_uri=str(root),
                num_classes=100,
            ),
            dataset_id=uuid4(),
        )
        (root / "a.bin").write_bytes(b"v2-changed")
        create_dataset(
            session,
            DatasetCreate(
                slug="cifar100",
                display_name="CIFAR-100",
                format="cifar100",
                root_uri=str(root),
                num_classes=100,
            ),
        )
        (root / "a.bin").write_bytes(b"v1")
        # Default seed root is a different empty tree; copy bytes so hashes match v1.
        default_root = Path(
            next(
                row.root_uri
                for row in list_datasets(session, slug="cifar100")
                if row.version == "1"
            )
        )
        seeded_root = catalog_db / "datasets" / "cifar-100-python"
        for child in default_root.iterdir():
            target = seeded_root / child.name
            if child.is_file():
                target.write_bytes(child.read_bytes())
        rows = seed_default_datasets(session, require_exists=True, base=catalog_db)
        cifar = next(row for row in rows if row.slug == "cifar100")
        assert cifar.version == "1"
        assert cifar.id == CIFAR100_DATASET_ID
        kept = get_dataset_by_slug_version(session, "cifar100", "1")
        assert kept.id == CIFAR100_DATASET_ID
        versions = {row.version for row in list_datasets(session, slug="cifar100")}
        assert "1" in versions
        assert "3" not in versions


def test_get_missing_dataset_still_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(DatasetNotFoundError):
            get_dataset_by_id(session, uuid4())
