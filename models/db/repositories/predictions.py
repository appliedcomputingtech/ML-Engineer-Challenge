"""Prediction log repository with idempotent inserts."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from models.db.repositories.datasets import get_dataset_by_id
from models.db.repositories.models import ModelNotFoundError, get_model_by_id
from models.db.tables.predictions import (
    PREDICTION_SOURCES,
    Prediction,
    PredictionCreate,
)


class PredictionNotFoundError(LookupError):
    """Raised when a prediction id is missing."""


def _validate_source(source: str) -> str:
    value = (source or "api").strip()
    if value not in PREDICTION_SOURCES:
        raise ValueError(
            f"Unsupported prediction source {source!r}. "
            f"Expected one of: {sorted(PREDICTION_SOURCES)}"
        )
    return value


def _validate_dataset_id(session: Session, dataset_id: uuid.UUID | None) -> None:
    if dataset_id is None:
        return
    get_dataset_by_id(session, dataset_id)


def _find_idempotent(
    session: Session,
    payload: PredictionCreate,
) -> Prediction | None:
    if payload.idempotency_key:
        if payload.model_id is None:
            raise ValueError("idempotency_key requires model_id")
        row = session.exec(
            select(Prediction).where(
                Prediction.idempotency_key == payload.idempotency_key.strip(),
                Prediction.model_id == payload.model_id,
            )
        ).first()
        if row is not None:
            return row
    if payload.request_id and payload.model_id:
        row = session.exec(
            select(Prediction).where(
                Prediction.request_id == payload.request_id.strip(),
                Prediction.model_id == payload.model_id,
            )
        ).first()
        if row is not None:
            return row
    return None


def _denormalize_from_model(
    session: Session,
    payload: PredictionCreate,
) -> tuple[str | None, str | None, str | None]:
    """Return ``(model_name, artifact_uri, model_uri)`` filling from catalog."""
    model_name = payload.model_name
    artifact_uri = payload.artifact_uri
    model_uri = payload.model_uri
    if payload.model_id is None:
        return model_name, artifact_uri, model_uri
    try:
        row = get_model_by_id(session, payload.model_id)
    except ModelNotFoundError as exc:
        raise ModelNotFoundError(str(exc)) from exc
    # Allow retired models by id (late worker writes).
    if not model_name:
        model_name = row.name
    if not artifact_uri:
        artifact_uri = row.artifact_uri
    if not model_uri:
        model_uri = row.mlflow_model_uri
    return model_name, artifact_uri, model_uri


def insert_prediction(
    session: Session,
    payload: PredictionCreate,
    *,
    commit: bool = True,
) -> tuple[Prediction, bool]:
    """Insert a prediction or return an existing idempotent match.

    Args:
        session: Open SQLModel session.
        payload: Create payload.
        commit: When False, stage the row without committing (for batch inserts).

    Returns:
        ``(row, created)`` where ``created`` is False on idempotent replay.

    Raises:
        ModelNotFoundError: When ``model_id`` is set but missing.
        DatasetNotFoundError: When ``dataset_id`` is set but missing.
        ValueError: Invalid ``source``, or ``idempotency_key`` without ``model_id``.
    """
    existing = _find_idempotent(session, payload)
    if existing is not None:
        return existing, False

    model_name, artifact_uri, model_uri = _denormalize_from_model(session, payload)
    _validate_dataset_id(session, payload.dataset_id)
    row = Prediction(
        model_id=payload.model_id,
        model_uri=model_uri,
        model_name=model_name,
        artifact_uri=artifact_uri,
        dataset_id=payload.dataset_id,
        request_id=payload.request_id.strip() if payload.request_id else None,
        job_id=payload.job_id.strip() if payload.job_id else None,
        idempotency_key=(
            payload.idempotency_key.strip() if payload.idempotency_key else None
        ),
        input_uri=payload.input_uri,
        prediction=payload.prediction,
        confidence=payload.confidence,
        latency_ms=payload.latency_ms,
        source=_validate_source(payload.source),
        created_at=datetime.now(UTC),
    )
    session.add(row)
    if not commit:
        return row, True
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        # Race: another writer won the unique key — return that row.
        existing = _find_idempotent(session, payload)
        if existing is not None:
            return existing, False
        raise
    session.refresh(row)
    return row, True


def insert_predictions(
    session: Session,
    payloads: list[PredictionCreate],
) -> list[tuple[Prediction, bool]]:
    """Insert many predictions in one transaction with per-item idempotency.

    All new rows commit together. Validation or persistence errors roll the whole
    batch back so callers never see a partial write with an error response.
    """
    results: list[tuple[Prediction, bool]] = []
    try:
        for item in payloads:
            results.append(insert_prediction(session, item, commit=False))
        session.commit()
    except IntegrityError:
        session.rollback()
        # Concurrent unique-key race: recover inside one transaction.
        results = []
        try:
            for item in payloads:
                existing = _find_idempotent(session, item)
                if existing is not None:
                    results.append((existing, False))
                    continue
                results.append(insert_prediction(session, item, commit=False))
            session.commit()
        except Exception:
            session.rollback()
            raise
    except Exception:
        session.rollback()
        raise
    for row, created in results:
        if created:
            session.refresh(row)
    return results


def get_prediction_by_id(
    session: Session, prediction_id: uuid.UUID | str
) -> Prediction:
    """Return a prediction by primary key."""
    if isinstance(prediction_id, str):
        prediction_id = uuid.UUID(prediction_id)
    row = session.get(Prediction, prediction_id)
    if row is None:
        raise PredictionNotFoundError(f"Prediction not found: id={prediction_id}")
    return row


def list_predictions(
    session: Session,
    *,
    model_id: uuid.UUID | str | None = None,
    request_id: str | None = None,
    source: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Prediction]:
    """List predictions newest-first."""
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(Prediction)
    if model_id is not None:
        if isinstance(model_id, str):
            model_id = uuid.UUID(model_id)
        statement = statement.where(Prediction.model_id == model_id)
    if request_id:
        statement = statement.where(Prediction.request_id == request_id.strip())
    if source:
        statement = statement.where(Prediction.source == _validate_source(source))
    statement = (
        statement.order_by(col(Prediction.created_at).desc())
        .offset(offset)
        .limit(limit)
    )
    return list(session.exec(statement).all())
