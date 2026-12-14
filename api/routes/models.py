"""Model catalog HTTP routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlmodel import Session

from api.auth import require_api_key
from api.deps import get_db_session
from models.db.repositories.models import (
    ModelAliasError,
    ModelNotFoundError,
    get_model_by_id,
    list_models,
    retire_model,
    set_alias,
)
from models.db.tables.models import ModelAliasRequest, ModelRecordRead

router = APIRouter(prefix="/models", tags=["models"])
DbSession = Annotated[Session, Depends(get_db_session)]


@router.get("", response_model=list[ModelRecordRead])
def list_registered_models(
    session: DbSession,
    name: str | None = Query(default=None),
    status_filter: str | None = Query(default="active", alias="status"),
    alias: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[ModelRecordRead]:
    """List registered model records."""
    try:
        rows = list_models(
            session,
            name=name,
            status=status_filter,
            alias=alias,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return [ModelRecordRead.model_validate(r) for r in rows]


@router.get("/{model_id}", response_model=ModelRecordRead)
def get_model(model_id: uuid.UUID, session: DbSession) -> ModelRecordRead:
    """Fetch a model by id."""
    try:
        row = get_model_by_id(session, model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)


@router.post(
    "/{model_id}/alias",
    response_model=ModelRecordRead,
    dependencies=[Depends(require_api_key)],
)
def set_model_alias(
    model_id: uuid.UUID,
    body: ModelAliasRequest,
    session: DbSession,
) -> ModelRecordRead:
    """Set a catalog alias (Postgres source of truth)."""
    try:
        row = set_alias(session, model_id, body.alias)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (ModelAliasError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)


@router.post(
    "/{model_id}/retire",
    response_model=ModelRecordRead,
    dependencies=[Depends(require_api_key)],
)
def retire_registered_model(
    model_id: uuid.UUID,
    session: DbSession,
) -> ModelRecordRead:
    """Retire a model record and clear its alias."""
    try:
        row = retire_model(session, model_id)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return ModelRecordRead.model_validate(row)
