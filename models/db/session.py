"""SQLAlchemy engine and session helpers for the operational catalog."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool, StaticPool
from sqlmodel import Session, create_engine

from models.db.base import metadata
from models.db.settings import DatabaseSettings, load_database_settings

_engine: Engine | None = None
_cached_url: str | None = None


def _sqlite_file_path(url: str) -> Path | None:
    """Return the filesystem path for a non-memory SQLite URL, else ``None``."""
    prefix = "sqlite:///"
    if not url.startswith(prefix) or ":memory:" in url:
        return None
    return Path(url[len(prefix) :])


def _ensure_sqlite_parent(url: str) -> None:
    """Create the parent directory for a file-backed SQLite URL."""
    path = _sqlite_file_path(url)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(settings: DatabaseSettings | None = None) -> Engine:
    """Build a SQLAlchemy engine from ``settings`` (or loaded defaults).

    Postgres engines use connection pooling with ``pool_pre_ping``. SQLite
    (tests / local smoke) uses ``StaticPool`` for in-memory URLs and
    ``NullPool`` for file URLs, and allows cross-thread use in tests.

    Args:
        settings: Optional pre-loaded settings. When omitted, loads via
            ``load_database_settings``.

    Returns:
        Configured ``Engine``.
    """
    cfg = settings if settings is not None else load_database_settings()
    kwargs: dict[str, Any] = {
        "pool_pre_ping": cfg.pool_pre_ping,
    }
    connect_args: dict[str, Any] = {}

    if cfg.is_sqlite:
        _ensure_sqlite_parent(cfg.url)
        connect_args["check_same_thread"] = False
        if ":memory:" in cfg.url:
            kwargs["poolclass"] = StaticPool
        else:
            kwargs["poolclass"] = NullPool
        kwargs["pool_pre_ping"] = False
    else:
        kwargs["pool_size"] = cfg.pool_size
        kwargs["max_overflow"] = cfg.max_overflow
        if cfg.connect_timeout_s > 0:
            # psycopg3 accepts connect_timeout in seconds.
            connect_args["connect_timeout"] = cfg.connect_timeout_s

    if connect_args:
        kwargs["connect_args"] = connect_args

    return create_engine(cfg.url, **kwargs)


def get_engine(
    settings: DatabaseSettings | None = None,
    *,
    refresh: bool = False,
) -> Engine:
    """Return the process-wide engine, creating it on first use.

    When ``settings`` is provided and its URL differs from the cached engine,
    the cache is disposed and rebuilt so callers cannot silently reuse the
    wrong database.

    Args:
        settings: Optional settings used when creating the engine.
        refresh: When True, dispose and recreate the cached engine.

    Returns:
        Shared ``Engine`` instance.
    """
    global _engine, _cached_url
    if refresh and _engine is not None:
        _engine.dispose()
        _engine = None
        _cached_url = None

    if settings is not None and _engine is not None and _cached_url != settings.url:
        _engine.dispose()
        _engine = None
        _cached_url = None

    if _engine is None:
        cfg = settings if settings is not None else load_database_settings()
        _engine = create_db_engine(cfg)
        _cached_url = cfg.url
    return _engine


def reset_engine() -> None:
    """Dispose and clear the cached engine (for tests)."""
    global _engine, _cached_url
    if _engine is not None:
        _engine.dispose()
        _engine = None
    _cached_url = None


@contextmanager
def get_session(
    settings: DatabaseSettings | None = None,
    *,
    engine: Engine | None = None,
) -> Iterator[Session]:
    """Yield a SQLModel session and close it afterward.

    Args:
        settings: Optional settings when creating a new engine.
        engine: Explicit engine; defaults to ``get_engine(settings)``.

    Yields:
        Open ``Session``.
    """
    eng = engine if engine is not None else get_engine(settings)
    session = Session(eng)
    try:
        yield session
    finally:
        session.close()


def init_db(
    settings: DatabaseSettings | None = None,
    *,
    engine: Engine | None = None,
) -> Engine:
    """Create all registered SQLModel tables and return the engine.

    Args:
        settings: Optional settings when creating a new engine.
        engine: Explicit engine; defaults to ``get_engine(settings)``.

    Returns:
        Engine used for ``create_all``.
    """
    # Register ORM immutability listeners, then import tables for metadata.
    import models.db.repositories.datasets  # noqa: F401
    import models.db.repositories.files  # noqa: F401
    import models.db.tables  # noqa: F401

    eng = engine if engine is not None else get_engine(settings)
    metadata.create_all(eng)
    from models.db.migrations import apply_catalog_migrations

    apply_catalog_migrations(eng)
    return eng


def ping_db(
    settings: DatabaseSettings | None = None,
    *,
    engine: Engine | None = None,
) -> None:
    """Run ``SELECT 1`` against the catalog database.

    Args:
        settings: Optional settings when resolving the engine.
        engine: Explicit engine; defaults to ``get_engine(settings)``.

    Raises:
        Exception: Propagates driver/SQLAlchemy connection errors.
    """
    from sqlalchemy import text

    eng = engine if engine is not None else get_engine(settings)
    with eng.connect() as conn:
        conn.execute(text("SELECT 1"))
