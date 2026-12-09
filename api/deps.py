"""FastAPI dependencies for database sessions."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import HTTPException, status
from sqlmodel import Session

from models.db.session import get_engine
from models.db.settings import load_database_settings


def get_db_session() -> Iterator[Session]:
    """Yield a request-scoped SQLModel session when the catalog DB is enabled."""
    settings = load_database_settings()
    if not settings.enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="database.enabled is false; catalog API disabled",
        )
    engine = get_engine(settings)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
