"""FastAPI entrypoint for the catalog API."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import datasets as datasets_routes
from api.routes import models as models_routes
from api.routes import predictions as predictions_routes
from models.db.session import init_db, reset_engine
from models.db.settings import load_database_settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize catalog schema on startup when the database is enabled."""
    settings = load_database_settings()
    if settings.enabled:
        reset_engine()
        init_db(settings)
    yield


app = FastAPI(
    title="Applied Computing ML Catalog API",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(datasets_routes.router)
app.include_router(models_routes.router)
app.include_router(predictions_routes.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe (DB readiness is expanded in a later PR)."""
    return {"status": "ok"}
