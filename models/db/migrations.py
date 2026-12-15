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
    if "datasets" in tables:
        _ensure_dataset_immutability_triggers(engine)
    if "model_records" in tables:
        _ensure_model_artifact_file_id(engine)
    if "training_runs" in tables:
        _ensure_training_run_lineage_columns(engine)
        _ensure_training_run_status_check(engine)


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
        if all(name in table_sql for name in _FILE_CHECK_NAMES) and all(
            f"'{kind}'" in table_sql for kind in FILE_KINDS
        ):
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
            row[0]: row[1]
            for row in conn.execute(
                text(
                    "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint "
                    "WHERE conrelid = 'files'::regclass"
                )
            )
        }
        kind_def = existing.get("ck_files_kind") or ""
        if kind_def and not all(f"'{kind}'" in kind_def for kind in FILE_KINDS):
            conn.execute(text("ALTER TABLE files DROP CONSTRAINT ck_files_kind"))
            existing.pop("ck_files_kind", None)
        for name, statement in statements.items():
            if name not in existing:
                conn.execute(text(statement))


def _ensure_model_artifact_file_id(engine: Engine) -> None:
    """Add ``model_records.artifact_file_id`` on catalogs created before PR 3."""
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("model_records")}
    if "artifact_file_id" in columns:
        return
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "postgresql":
            conn.execute(
                text(
                    "ALTER TABLE model_records "
                    "ADD COLUMN artifact_file_id UUID REFERENCES files(id)"
                )
            )
        else:
            conn.execute(
                text(
                    "ALTER TABLE model_records "
                    "ADD COLUMN artifact_file_id CHAR(32) REFERENCES files(id)"
                )
            )


_TRAINING_RUN_LINEAGE_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("train_dataset_hash", "VARCHAR(64)", "VARCHAR(64)"),
    ("val_dataset_hash", "VARCHAR(64)", "VARCHAR(64)"),
    ("recipe_file_id", "UUID REFERENCES files(id)", "CHAR(32) REFERENCES files(id)"),
    ("recipe_hash", "VARCHAR(64)", "VARCHAR(64)"),
    ("data_yaml_file_id", "UUID REFERENCES files(id)", "CHAR(32) REFERENCES files(id)"),
    ("data_yaml_hash", "VARCHAR(64)", "VARCHAR(64)"),
)


def _ensure_training_run_lineage_columns(engine: Engine) -> None:
    """Add dataset/recipe/data.yaml hash columns on older ``training_runs`` tables."""
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("training_runs")}
    dialect = engine.dialect.name
    with engine.begin() as conn:
        for name, postgres_type, sqlite_type in _TRAINING_RUN_LINEAGE_COLUMNS:
            if name in columns:
                continue
            col_type = postgres_type if dialect == "postgresql" else sqlite_type
            conn.execute(
                text(f"ALTER TABLE training_runs ADD COLUMN {name} {col_type}")
            )


def _ensure_training_run_status_check(engine: Engine) -> None:
    """Add ``ck_training_runs_status`` on catalogs created before the CHECK."""
    dialect = engine.dialect.name
    if dialect == "postgresql":
        with engine.begin() as conn:
            existing = {
                row[0]
                for row in conn.execute(
                    text(
                        "SELECT conname FROM pg_constraint "
                        "WHERE conrelid = 'training_runs'::regclass"
                    )
                )
            }
            if "ck_training_runs_status" not in existing:
                conn.execute(
                    text(
                        "ALTER TABLE training_runs "
                        "ADD CONSTRAINT ck_training_runs_status "
                        "CHECK (status IN ('failed', 'running', 'succeeded'))"
                    )
                )
        return
    if dialect != "sqlite":
        return
    with engine.begin() as conn:
        row = conn.execute(
            text(
                "SELECT sql FROM sqlite_master "
                "WHERE type='table' AND name='training_runs'"
            )
        ).first()
        table_sql = (row[0] if row is not None else "") or ""
        if "ck_training_runs_status" in table_sql:
            return
        conn.execute(
            text("ALTER TABLE training_runs RENAME TO training_runs_pre_check")
        )
        conn.execute(
            text(
                "CREATE TABLE training_runs ("
                "id CHAR(32) NOT NULL, "
                "status VARCHAR(32) NOT NULL, "
                "config_file_id CHAR(32) NOT NULL, "
                "resolved_config_file_id CHAR(32), "
                "resolved_config JSON, "
                "config_hash VARCHAR(64) NOT NULL, "
                "train_dataset_id CHAR(32), "
                "val_dataset_id CHAR(32), "
                "train_dataset_hash VARCHAR(64), "
                "val_dataset_hash VARCHAR(64), "
                "recipe_file_id CHAR(32), "
                "recipe_hash VARCHAR(64), "
                "data_yaml_file_id CHAR(32), "
                "data_yaml_hash VARCHAR(64), "
                "git_sha VARCHAR(64), "
                "git_dirty BOOLEAN NOT NULL, "
                "reproducible BOOLEAN NOT NULL, "
                "metrics_json JSON, "
                "mlflow_run_id VARCHAR(128), "
                "model_id CHAR(32), "
                "artifact_file_id CHAR(32), "
                "error VARCHAR(16384), "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL, "
                "finished_at DATETIME, "
                "PRIMARY KEY (id), "
                "CONSTRAINT ck_training_runs_status CHECK ("
                "status IN ('failed', 'running', 'succeeded'))"
                ")"
            )
        )
        conn.execute(
            text(
                "INSERT INTO training_runs ("
                "id, status, config_file_id, resolved_config_file_id, "
                "resolved_config, config_hash, train_dataset_id, val_dataset_id, "
                "train_dataset_hash, val_dataset_hash, recipe_file_id, recipe_hash, "
                "data_yaml_file_id, data_yaml_hash, git_sha, git_dirty, reproducible, "
                "metrics_json, mlflow_run_id, model_id, artifact_file_id, error, "
                "created_at, updated_at, finished_at"
                ") SELECT "
                "id, status, config_file_id, resolved_config_file_id, "
                "resolved_config, config_hash, train_dataset_id, val_dataset_id, "
                "train_dataset_hash, val_dataset_hash, recipe_file_id, recipe_hash, "
                "data_yaml_file_id, data_yaml_hash, git_sha, git_dirty, reproducible, "
                "metrics_json, mlflow_run_id, model_id, artifact_file_id, error, "
                "created_at, updated_at, finished_at "
                "FROM training_runs_pre_check"
            )
        )
        conn.execute(text("DROP TABLE training_runs_pre_check"))
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_training_runs_status "
                "ON training_runs (status)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_training_runs_config_file_id "
                "ON training_runs (config_file_id)"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_training_runs_config_hash "
                "ON training_runs (config_hash)"
            )
        )


def _ensure_dataset_immutability_triggers(engine: Engine) -> None:
    """Install UPDATE/DELETE/TRUNCATE guards on ``datasets``."""
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "sqlite":
            conn.execute(text("DROP TRIGGER IF EXISTS datasets_no_update"))
            conn.execute(text("DROP TRIGGER IF EXISTS datasets_no_delete"))
            conn.execute(
                text(
                    "CREATE TRIGGER datasets_no_update "
                    "BEFORE UPDATE ON datasets "
                    "BEGIN SELECT RAISE(ABORT, "
                    "'dataset catalog rows are immutable'); END"
                )
            )
            conn.execute(
                text(
                    "CREATE TRIGGER datasets_no_delete "
                    "BEFORE DELETE ON datasets "
                    "BEGIN SELECT RAISE(ABORT, "
                    "'dataset catalog rows are immutable'); END"
                )
            )
            return
        if dialect == "postgresql":
            conn.execute(
                text(
                    "CREATE OR REPLACE FUNCTION datasets_forbid_mutation() "
                    "RETURNS trigger LANGUAGE plpgsql AS $$ "
                    "BEGIN "
                    "RAISE EXCEPTION 'dataset catalog rows are immutable'; "
                    "END; $$"
                )
            )
            conn.execute(text("DROP TRIGGER IF EXISTS datasets_no_update ON datasets"))
            conn.execute(text("DROP TRIGGER IF EXISTS datasets_no_delete ON datasets"))
            conn.execute(
                text(
                    "CREATE TRIGGER datasets_no_update "
                    "BEFORE UPDATE ON datasets "
                    "FOR EACH ROW EXECUTE PROCEDURE datasets_forbid_mutation()"
                )
            )
            conn.execute(
                text(
                    "CREATE TRIGGER datasets_no_delete "
                    "BEFORE DELETE ON datasets "
                    "FOR EACH ROW EXECUTE PROCEDURE datasets_forbid_mutation()"
                )
            )
            conn.execute(
                text("DROP TRIGGER IF EXISTS datasets_no_truncate ON datasets")
            )
            conn.execute(
                text(
                    "CREATE TRIGGER datasets_no_truncate "
                    "BEFORE TRUNCATE ON datasets "
                    "FOR EACH STATEMENT EXECUTE PROCEDURE datasets_forbid_mutation()"
                )
            )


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
