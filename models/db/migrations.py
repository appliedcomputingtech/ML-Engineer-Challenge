"""Additive catalog migrations that ``create_all`` cannot apply."""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from models.db.tables.files import FILE_KINDS

_OLD_IDEMPOTENCY_INDEX = "uq_predictions_idempotency_key"
_NEW_IDEMPOTENCY_INDEX = "uq_predictions_model_idempotency_key"
_KIND_SQL_LIST = ", ".join(f"'{kind}'" for kind in sorted(FILE_KINDS))
_FILE_CHECK_NAMES = (
    "ck_files_kind",
    "ck_files_sha256",
    "ck_files_sha256_hex",
    "ck_files_size_bytes",
)


def apply_catalog_migrations(engine: Engine) -> None:
    """Apply known index/constraint upgrades on an existing catalog.

    ``metadata.create_all`` adds missing tables but does not rewrite indexes
    on tables that already exist. This keeps prediction idempotency scoped
    to ``(model_id, idempotency_key)``, adds file-row CHECKs, and installs
    file-row immutability triggers.
    """
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    if "predictions" in tables:
        _migrate_prediction_indexes(engine, inspector)
    if "files" in tables:
        _ensure_file_check_constraints(engine)
        _ensure_file_immutability_triggers(engine)


def _migrate_prediction_indexes(engine: Engine, inspector) -> None:
    """Rewrite the prediction idempotency unique index when needed."""
    existing = {index["name"] for index in inspector.get_indexes("predictions")}
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if _OLD_IDEMPOTENCY_INDEX in existing:
            if dialect == "sqlite":
                conn.execute(text(f"DROP INDEX IF EXISTS {_OLD_IDEMPOTENCY_INDEX}"))
            else:
                conn.execute(text(f"DROP INDEX IF EXISTS {_OLD_IDEMPOTENCY_INDEX}"))
        if _NEW_IDEMPOTENCY_INDEX not in existing:
            conn.execute(
                text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {_NEW_IDEMPOTENCY_INDEX} "
                    "ON predictions (model_id, idempotency_key) "
                    "WHERE idempotency_key IS NOT NULL AND model_id IS NOT NULL"
                )
            )


def _ensure_file_check_constraints(engine: Engine) -> None:
    """Add kind/hash/size CHECKs on ``files`` for SQLite and Postgres."""
    dialect = engine.dialect.name
    if dialect == "sqlite":
        _ensure_sqlite_file_checks(engine)
        return
    if dialect == "postgresql":
        _ensure_postgres_file_checks(engine)


def _ensure_sqlite_file_checks(engine: Engine) -> None:
    """Rebuild ``files`` on SQLite when required CHECK constraints are missing."""
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT sql FROM sqlite_master WHERE type='table' AND name='files'")
        ).first()
        table_sql = (row[0] if row is not None else "") or ""
        if all(name in table_sql for name in _FILE_CHECK_NAMES):
            return
        conn.execute(text("DROP TRIGGER IF EXISTS files_no_update"))
        conn.execute(text("DROP TRIGGER IF EXISTS files_no_delete"))
        conn.execute(text("ALTER TABLE files RENAME TO files_pre_checks"))
        conn.execute(
            text(
                "CREATE TABLE files ("
                "id CHAR(32) NOT NULL, "
                "kind VARCHAR(64) NOT NULL, "
                "uri VARCHAR(2048) NOT NULL, "
                "sha256 VARCHAR(64) NOT NULL, "
                "size_bytes INTEGER NOT NULL, "
                "created_at DATETIME NOT NULL, "
                "PRIMARY KEY (id), "
                "CONSTRAINT uq_files_kind_sha256 UNIQUE (kind, sha256), "
                f"CONSTRAINT ck_files_kind CHECK (kind IN ({_KIND_SQL_LIST})), "
                "CONSTRAINT ck_files_sha256 CHECK ("
                "length(sha256) = 64 AND sha256 = lower(sha256)), "
                "CONSTRAINT ck_files_sha256_hex CHECK ("
                "sha256 NOT GLOB '*[^0-9a-f]*'), "
                "CONSTRAINT ck_files_size_bytes CHECK (size_bytes >= 0)"
                ")"
            )
        )
        conn.execute(
            text(
                "INSERT INTO files "
                "(id, kind, uri, sha256, size_bytes, created_at) "
                "SELECT id, kind, uri, sha256, size_bytes, created_at "
                "FROM files_pre_checks"
            )
        )
        conn.execute(text("DROP TABLE files_pre_checks"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_files_kind ON files (kind)"))
        conn.execute(
            text("CREATE INDEX IF NOT EXISTS ix_files_sha256 ON files (sha256)")
        )


def _ensure_postgres_file_checks(engine: Engine) -> None:
    """Add missing ``files`` CHECK constraints on Postgres."""
    statements = {
        "ck_files_kind": (
            f"ALTER TABLE files ADD CONSTRAINT ck_files_kind "
            f"CHECK (kind IN ({_KIND_SQL_LIST}))"
        ),
        "ck_files_sha256": (
            "ALTER TABLE files ADD CONSTRAINT ck_files_sha256 "
            "CHECK (char_length(sha256) = 64 AND sha256 = lower(sha256))"
        ),
        "ck_files_sha256_hex": (
            "ALTER TABLE files ADD CONSTRAINT ck_files_sha256_hex "
            "CHECK (sha256 ~ '^[0-9a-f]{64}$')"
        ),
        "ck_files_size_bytes": (
            "ALTER TABLE files ADD CONSTRAINT ck_files_size_bytes "
            "CHECK (size_bytes >= 0)"
        ),
    }
    with engine.begin() as conn:
        existing = {
            row[0]
            for row in conn.execute(
                text(
                    "SELECT conname FROM pg_constraint "
                    "WHERE conrelid = 'files'::regclass"
                )
            )
        }
        for name, statement in statements.items():
            if name not in existing:
                conn.execute(text(statement))


def _ensure_file_immutability_triggers(engine: Engine) -> None:
    """Install UPDATE/DELETE/TRUNCATE guards on ``files`` for SQLite and Postgres."""
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "sqlite":
            conn.execute(text("DROP TRIGGER IF EXISTS files_no_update"))
            conn.execute(text("DROP TRIGGER IF EXISTS files_no_delete"))
            conn.execute(
                text(
                    "CREATE TRIGGER files_no_update "
                    "BEFORE UPDATE ON files "
                    "BEGIN SELECT RAISE(ABORT, 'file catalog rows are immutable'); END"
                )
            )
            conn.execute(
                text(
                    "CREATE TRIGGER files_no_delete "
                    "BEFORE DELETE ON files "
                    "BEGIN SELECT RAISE(ABORT, 'file catalog rows are immutable'); END"
                )
            )
            return
        if dialect == "postgresql":
            conn.execute(
                text(
                    "CREATE OR REPLACE FUNCTION files_forbid_mutation() "
                    "RETURNS trigger LANGUAGE plpgsql AS $$ "
                    "BEGIN "
                    "RAISE EXCEPTION 'file catalog rows are immutable'; "
                    "END; $$"
                )
            )
            conn.execute(text("DROP TRIGGER IF EXISTS files_no_update ON files"))
            conn.execute(text("DROP TRIGGER IF EXISTS files_no_delete ON files"))
            conn.execute(text("DROP TRIGGER IF EXISTS files_no_truncate ON files"))
            conn.execute(
                text(
                    "CREATE TRIGGER files_no_update "
                    "BEFORE UPDATE ON files "
                    "FOR EACH ROW EXECUTE PROCEDURE files_forbid_mutation()"
                )
            )
            conn.execute(
                text(
                    "CREATE TRIGGER files_no_delete "
                    "BEFORE DELETE ON files "
                    "FOR EACH ROW EXECUTE PROCEDURE files_forbid_mutation()"
                )
            )
            conn.execute(
                text(
                    "CREATE TRIGGER files_no_truncate "
                    "BEFORE TRUNCATE ON files "
                    "FOR EACH STATEMENT EXECUTE PROCEDURE files_forbid_mutation()"
                )
            )
