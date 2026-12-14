"""Prediction log HTTP routes."""

from __future__ import annotations

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlmodel import Session

from api.auth import require_api_key
from api.deps import get_db_session
from models.db.repositories.datasets import DatasetNotFoundError
from models.db.repositories.models import ModelNotFoundError
from models.db.repositories.predictions import (
    PredictionNotFoundError,
    get_prediction_by_id,
    insert_prediction,
    insert_predictions,
    list_predictions,
)
from models.db.tables.predictions import (
    PredictionBatchCreate,
    PredictionCreate,
    PredictionRead,
)

router = APIRouter(prefix="/predictions", tags=["predictions"])
DbSession = Annotated[Session, Depends(get_db_session)]


def _read(row: Any) -> PredictionRead:
    return PredictionRead.model_validate(row)


@router.post(
    "",
    response_model=PredictionRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def create_prediction(
    payload: PredictionCreate,
    response: Response,
    session: DbSession,
) -> PredictionRead:
    """Log a single prediction (idempotent when key/request replayed)."""
    try:
        row, created = insert_prediction(session, payload)
    except (ModelNotFoundError, DatasetNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if not created:
        response.status_code = status.HTTP_200_OK
    return _read(row)


def _batch_status(results: list[tuple[object, bool]]) -> int:
    if results and all(not created for _row, created in results):
        return status.HTTP_200_OK
    return status.HTTP_201_CREATED


@router.post(
    "/batch",
    response_model=list[PredictionRead],
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def create_predictions_batch(
    payload: PredictionBatchCreate,
    response: Response,
    session: DbSession,
) -> list[PredictionRead]:
    """Log many predictions in one transaction with per-item idempotency."""
    if not payload.items:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="items must be a non-empty list",
        )
    try:
        results = insert_predictions(session, payload.items)
    except (ModelNotFoundError, DatasetNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    response.status_code = _batch_status(results)
    return [_read(row) for row, _created in results]


@router.get("", response_model=list[PredictionRead])
def list_logged_predictions(
    session: DbSession,
    model_id: uuid.UUID | None = Query(default=None),
    request_id: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[PredictionRead]:
    """List predictions newest-first."""
    try:
        rows = list_predictions(
            session,
            model_id=model_id,
            request_id=request_id,
            source=source,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return [_read(r) for r in rows]


@router.get("/{prediction_id}", response_model=PredictionRead)
def get_prediction(
    prediction_id: uuid.UUID,
    session: DbSession,
) -> PredictionRead:
    """Fetch one prediction by id."""
    try:
        row = get_prediction_by_id(session, prediction_id)
    except PredictionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return _read(row)
