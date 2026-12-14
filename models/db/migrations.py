"""Additive catalog migrations that ``create_all`` cannot apply."""

from __future__ import annotations

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

_OLD_IDEMPOTENCY_INDEX = "uq_predictions_idempotency_key"
_NEW_IDEMPOTENCY_INDEX = "uq_predictions_model_idempotency_key"


def apply_catalog_migrations(engine: Engine) -> None:
    """Apply known index/constraint upgrades on an existing catalog.

    ``metadata.create_all`` adds missing tables but does not rewrite indexes
    on tables that already exist. This keeps prediction idempotency scoped
    to ``(model_id, idempotency_key)``.
    """
    inspector = inspect(engine)
    if "predictions" not in inspector.get_table_names():
        return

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
