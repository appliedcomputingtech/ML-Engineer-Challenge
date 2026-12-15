"""Dataset catalog HTTP routes."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlmodel import Session

from api.auth import require_api_key
from api.deps import get_db_session
from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetHashMismatchError,
    DatasetNotFoundError,
    create_dataset_with_status,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.tables.datasets import DatasetCreate, DatasetRead

router = APIRouter(prefix="/datasets", tags=["datasets"])

DbSession = Annotated[Session, Depends(get_db_session)]


@router.post(
    "",
    response_model=DatasetRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_api_key)],
)
def register_dataset(
    payload: DatasetCreate, session: DbSession, response: Response
) -> DatasetRead:
    """Register a dataset in the operational catalog."""
    try:
        result = create_dataset_with_status(session, payload)
    except DatasetAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DatasetHashMismatchError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if not result.created:
        response.status_code = status.HTTP_200_OK
    return DatasetRead.model_validate(result.row)


@router.get("", response_model=list[DatasetRead])
def list_registered_datasets(
    session: DbSession,
    slug: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
) -> list[DatasetRead]:
    """List registered datasets."""
    rows = list_datasets(session, slug=slug, limit=limit, offset=offset)
    return [DatasetRead.model_validate(r) for r in rows]


@router.get("/by-slug/{slug}", response_model=DatasetRead)
def get_dataset_by_slug(
    slug: str,
    session: DbSession,
    version: str = Query(default="1"),
) -> DatasetRead:
    """Fetch a dataset by slug and version."""
    try:
        row = get_dataset_by_slug_version(session, slug, version)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return DatasetRead.model_validate(row)


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: uuid.UUID, session: DbSession) -> DatasetRead:
    """Fetch a dataset by id."""
    try:
        row = get_dataset_by_id(session, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return DatasetRead.model_validate(row)
