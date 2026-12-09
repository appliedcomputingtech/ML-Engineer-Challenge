"""Worker-friendly helpers for logging predictions without HTTP."""

from __future__ import annotations

from models.db.repositories.predictions import insert_prediction, insert_predictions
from models.db.session import get_session
from models.db.settings import load_database_settings
from models.db.tables.predictions import Prediction, PredictionCreate


def log_prediction(payload: PredictionCreate) -> tuple[Prediction, bool]:
    """Insert one prediction using the process DB settings.

    Returns:
        ``(row, created)``.
    """
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError("database.enabled is false; cannot log predictions")
    with get_session(settings) as session:
        return insert_prediction(session, payload)


def log_predictions(
    payloads: list[PredictionCreate],
) -> list[tuple[Prediction, bool]]:
    """Insert many predictions using the process DB settings."""
    settings = load_database_settings()
    if not settings.enabled:
        raise RuntimeError("database.enabled is false; cannot log predictions")
    with get_session(settings) as session:
        return insert_predictions(session, payloads)
