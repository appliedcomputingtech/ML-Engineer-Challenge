"""Tests for the local hashed file catalog."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import DatabaseError, IntegrityError

from models.db.catalog_models import register_trained_model, store_train_files
from models.db.hashing import hash_local_file
from models.db.migrations import (
    _ensure_file_check_constraints,
    _ensure_file_immutability_triggers,
    apply_catalog_migrations,
)
from models.db.repositories.files import (
    CatalogFileNotFoundError,
    FileHashMismatchError,
    FileImmutableError,
    delete_file,
    get_file,
    get_file_by_kind_sha256,
    store_file,
    update_file,
    verify_file,
)
from models.db.session import get_engine, get_session
from models.db.tables.files import CatalogFileRead


def _write(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_hash_local_file_is_stable(tmp_path: Path) -> None:
    path = _write(tmp_path / "weights.pt", b"abc123")
    first = hash_local_file(path)
    second = hash_local_file(path)
    assert first.sha256 == second.sha256
    assert first.size_bytes == 6
    assert len(first.sha256) == 64


def test_hash_rejects_missing_and_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="File not found"):
        hash_local_file(tmp_path / "missing.pt")
    with pytest.raises(ValueError, match="regular file"):
        hash_local_file(tmp_path)


def test_store_same_bytes_reuses_id(catalog_db: Path) -> None:
    path = _write(catalog_db / "configs" / "train.yml", b"epochs: 1\n")
    with get_session() as session:
        first = store_file(session, path, "training_config")
        second = store_file(session, path, "training_config")
        assert first.id == second.id
        assert first.sha256 == hash_local_file(path).sha256
        assert Path(first.uri).is_absolute()
        assert first.size_bytes == path.stat().st_size
        looked_up = get_file_by_kind_sha256(session, "training_config", first.sha256)
        assert looked_up.id == first.id


def test_store_same_bytes_different_path_reuses_id(catalog_db: Path) -> None:
    payload = b"shared-bytes"
    first_path = _write(catalog_db / "a" / "recipe.yml", payload)
    second_path = _write(catalog_db / "b" / "recipe.yml", payload)
    with get_session() as session:
        first = store_file(session, first_path, "recipe")
        second = store_file(session, second_path, "recipe")
        assert first.id == second.id
        assert first.uri == str(first_path.resolve())


def test_same_bytes_different_kind_are_distinct(catalog_db: Path) -> None:
    path = _write(catalog_db / "blob.bin", b"same")
    with get_session() as session:
        config_row = store_file(session, path, "training_config")
        weights_row = store_file(session, path, "weights")
        assert config_row.id != weights_row.id
        assert config_row.sha256 == weights_row.sha256


def test_verify_detects_mutated_bytes(catalog_db: Path) -> None:
    path = _write(catalog_db / "best.pt", b"original")
    with get_session() as session:
        row = store_file(session, path, "weights")
        verified = verify_file(session, row.id)
        assert verified.id == row.id
        path.write_bytes(b"mutated")
        with pytest.raises(FileHashMismatchError, match="hash mismatch"):
            verify_file(session, row.id)


def test_verify_detects_missing_file(catalog_db: Path) -> None:
    path = _write(catalog_db / "gone.yml", b"recipe")
    with get_session() as session:
        row = store_file(session, path, "recipe")
        path.unlink()
        with pytest.raises(FileHashMismatchError, match="failed verification"):
            verify_file(session, row.id)


def test_reuse_succeeds_when_original_path_is_gone(catalog_db: Path) -> None:
    first = _write(catalog_db / "first.yml", b"keep-me")
    second = _write(catalog_db / "second.yml", b"keep-me")
    with get_session() as session:
        stored = store_file(session, first, "manifest")
        first.write_bytes(b"changed")
        reused = store_file(session, second, "manifest")
        assert reused.id == stored.id
        first.unlink()
        reused_again = store_file(session, second, "manifest")
        assert reused_again.id == stored.id
        with pytest.raises(FileHashMismatchError):
            verify_file(session, stored.id)


def test_store_rejects_unknown_kind_and_remote_uri(catalog_db: Path) -> None:
    path = _write(catalog_db / "ok.yml", b"x")
    with get_session() as session:
        with pytest.raises(ValueError, match="Unsupported file kind"):
            store_file(session, path, "dataset")
        with pytest.raises(ValueError, match="local filesystem path"):
            store_file(session, "s3://bucket/weights.pt", "weights")
        with pytest.raises(ValueError, match="SHA-256"):
            get_file_by_kind_sha256(session, "weights", "not-a-digest")
        with pytest.raises(CatalogFileNotFoundError):
            get_file_by_kind_sha256(session, "weights", "a" * 64)


def test_get_missing_file_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(CatalogFileNotFoundError):
            get_file(session, uuid4())


def test_update_and_delete_helpers_are_rejected() -> None:
    with pytest.raises(FileImmutableError, match="cannot be updated"):
        update_file()
    with pytest.raises(FileImmutableError, match="cannot be deleted"):
        delete_file()


def test_orm_update_and_delete_are_rejected(catalog_db: Path) -> None:
    path = _write(catalog_db / "locked.yml", b"locked")
    with get_session() as session:
        row = store_file(session, path, "training_config")
        row.uri = str(catalog_db / "other.yml")
        with pytest.raises(FileImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        loaded = get_file(session, row.id)
        session.delete(loaded)
        with pytest.raises(FileImmutableError, match="immutable"):
            session.commit()
        session.rollback()
        assert get_file(session, row.id).id == row.id


def test_sql_update_and_delete_triggers(catalog_db: Path) -> None:
    path = _write(catalog_db / "sql.yml", b"sql")
    with get_session() as session:
        row = store_file(session, path, "resolved_config")
        file_id = str(row.id)

    engine = get_engine()
    with engine.begin() as conn:
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("UPDATE files SET size_bytes = 0"))
        with pytest.raises(DatabaseError, match="immutable"):
            conn.execute(text("DELETE FROM files"))

    with get_session() as session:
        assert get_file(session, file_id).size_bytes == path.stat().st_size


def test_check_constraints_reject_invalid_rows(catalog_db: Path) -> None:
    engine = get_engine()
    with engine.begin() as conn:
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO files "
                    "(id, kind, uri, sha256, size_bytes, created_at) VALUES "
                    "('11111111111111111111111111111111', 'dataset', '/tmp/x', "
                    f"'{'a' * 64}', 1, '2026-01-01')"
                )
            )
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO files "
                    "(id, kind, uri, sha256, size_bytes, created_at) VALUES "
                    "('22222222222222222222222222222222', 'weights', '/tmp/x', "
                    f"'{'g' * 64}', 1, '2026-01-01')"
                )
            )
        with pytest.raises(IntegrityError):
            conn.execute(
                text(
                    "INSERT INTO files "
                    "(id, kind, uri, sha256, size_bytes, created_at) VALUES "
                    "('33333333333333333333333333333333', 'weights', '/tmp/x', "
                    f"'{'a' * 64}', -5, '2026-01-01')"
                )
            )


def test_init_db_creates_files_table(catalog_db: Path) -> None:
    names = set(inspect(get_engine()).get_table_names())
    assert "files" in names
    apply_catalog_migrations(get_engine())
    table_sql = ""
    with get_engine().connect() as conn:
        table_sql = conn.execute(
            text("SELECT sql FROM sqlite_master WHERE type='table' AND name='files'")
        ).scalar_one()
    assert "ck_files_kind" in table_sql
    assert "ck_files_sha256_hex" in table_sql
    assert "ck_files_size_bytes" in table_sql


def test_file_checks_skip_unknown_dialect() -> None:
    engine = MagicMock()
    engine.dialect.name = "mysql"
    _ensure_file_check_constraints(engine)
    engine.begin.assert_not_called()


def test_file_checks_postgres_sql() -> None:
    engine = MagicMock()
    engine.dialect.name = "postgresql"
    conn = MagicMock()
    conn.execute.return_value = []
    engine.begin.return_value.__enter__.return_value = conn
    _ensure_file_check_constraints(engine)
    statements = [str(call.args[0]) for call in conn.execute.call_args_list]
    joined = "\n".join(statements)
    assert "ck_files_kind" in joined
    assert "ck_files_sha256_hex" in joined
    assert "ck_files_size_bytes" in joined


def test_file_triggers_skip_unknown_dialect() -> None:
    engine = MagicMock()
    engine.dialect.name = "mysql"
    conn = MagicMock()
    engine.begin.return_value.__enter__.return_value = conn
    _ensure_file_immutability_triggers(engine)
    conn.execute.assert_not_called()


def test_file_triggers_postgres_sql() -> None:
    engine = MagicMock()
    engine.dialect.name = "postgresql"
    conn = MagicMock()
    engine.begin.return_value.__enter__.return_value = conn
    _ensure_file_immutability_triggers(engine)
    statements = [str(call.args[0]) for call in conn.execute.call_args_list]
    joined = "\n".join(statements)
    assert "files_forbid_mutation" in joined
    assert "files_no_update" in joined
    assert "files_no_delete" in joined
    assert "files_no_truncate" in joined


def test_store_file_uri_and_string_id(catalog_db: Path) -> None:
    path = _write(catalog_db / "uri.yml", b"uri")
    with get_session() as session:
        row = store_file(session, path.resolve().as_uri(), "training_config")
        loaded = get_file(session, str(row.id))
        assert loaded.id == row.id
        assert loaded.uri == str(path.resolve())


def test_store_missing_file_raises(catalog_db: Path) -> None:
    with get_session() as session:
        with pytest.raises(FileNotFoundError, match="File not found"):
            store_file(session, catalog_db / "missing.yml", "training_config")


def test_store_recovers_from_insert_race(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(catalog_db / "race.yml", b"race")
    with get_session() as session:
        existing = store_file(session, path, "recipe")

    calls = {"n": 0}
    real_lookup = __import__(
        "models.db.repositories.files", fromlist=["_get_by_kind_sha256"]
    )._get_by_kind_sha256

    def fake_lookup(session, *, kind: str, sha256: str):
        calls["n"] += 1
        if calls["n"] == 1:
            return None
        return real_lookup(session, kind=kind, sha256=sha256)

    monkeypatch.setattr("models.db.repositories.files._get_by_kind_sha256", fake_lookup)
    with get_session() as session:
        recovered = store_file(session, path, "recipe")
        assert recovered.id == existing.id


def test_store_reraises_integrity_error_without_row(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(catalog_db / "boom.yml", b"boom")
    with get_session() as session:
        store_file(session, path, "manifest")

    monkeypatch.setattr(
        "models.db.repositories.files._get_by_kind_sha256",
        lambda *_args, **_kwargs: None,
    )
    with get_session() as session:
        with pytest.raises(IntegrityError):
            store_file(session, path, "manifest")


def test_store_fails_when_bytes_change_during_hash(
    catalog_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(catalog_db / "racey.yml", b"before")
    real_hash = hash_local_file
    calls = {"n": 0}

    def flaky(target):
        digest = real_hash(target)
        calls["n"] += 1
        if calls["n"] == 1:
            Path(target).write_bytes(b"after")
        return digest

    monkeypatch.setattr("models.db.repositories.files.hash_local_file", flaky)
    with get_session() as session:
        with pytest.raises(FileHashMismatchError, match="changed while hashing"):
            store_file(session, path, "recipe")


def test_catalog_file_read_schema(catalog_db: Path) -> None:
    path = _write(catalog_db / "schema.yml", b"schema")
    with get_session() as session:
        row = store_file(session, path, "training_config")
        payload = CatalogFileRead.model_validate(row)
        assert payload.kind == "training_config"
        assert payload.sha256 == row.sha256


def test_register_and_train_store_catalog_files(catalog_db: Path) -> None:
    ckpt = _write(catalog_db / "best.pt", b"ckpt-bytes")
    row = register_trained_model(
        name="hashed",
        model_type="classification",
        artifact_uri=str(ckpt),
    )
    assert row is not None
    digest = hash_local_file(ckpt)
    with get_session() as session:
        stored = get_file_by_kind_sha256(session, "weights", digest.sha256)
        assert stored.uri == str(ckpt.resolve())

    source = _write(catalog_db / "train.yml", b"experiment: {}\n")
    out = catalog_db / "out"
    _write(out / "config.yml", b"resolved: true\n")
    _write(out / "transforms_recipe.yml", b"recipe: true\n")
    _write(out / "metrics.json", b"{}\n")
    store_train_files(source_config=source, output_dir=out, checkpoint=ckpt)
    with get_session() as session:
        assert get_file_by_kind_sha256(
            session, "training_config", hash_local_file(source).sha256
        )
        assert get_file_by_kind_sha256(
            session, "resolved_config", hash_local_file(out / "config.yml").sha256
        )
        assert get_file_by_kind_sha256(
            session, "recipe", hash_local_file(out / "transforms_recipe.yml").sha256
        )
        assert get_file_by_kind_sha256(
            session, "manifest", hash_local_file(out / "metrics.json").sha256
        )


def test_store_train_files_skips_when_catalog_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("DATABASE_ENABLED", "false")
    store_train_files(
        source_config=tmp_path / "missing.yml",
        output_dir=tmp_path,
        checkpoint=tmp_path / "best.pt",
    )
