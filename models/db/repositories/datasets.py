"""Dataset catalog repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from models.db.tables.datasets import DATASET_FORMATS, Dataset, DatasetCreate
from models.db.uris import assert_allowed_dataset_root, normalize_uri


class DatasetAlreadyExistsError(ValueError):
    """Raised when ``(slug, version)`` is already registered."""


class DatasetNotFoundError(LookupError):
    """Raised when a dataset id or slug/version is missing."""


def _validate_format(fmt: str) -> str:
    value = fmt.strip()
    if value not in DATASET_FORMATS:
        raise ValueError(
            f"Unsupported dataset format {fmt!r}. "
            f"Expected one of: {sorted(DATASET_FORMATS)}"
        )
    return value


def create_dataset(
    session: Session,
    payload: DatasetCreate,
    *,
    base: Path | None = None,
    dataset_id: uuid.UUID | str | None = None,
) -> Dataset:
    """Insert a dataset row with an absolute ``root_uri``.

    Args:
        session: Open SQLModel session.
        payload: Create payload.
        base: Optional base for relative ``root_uri`` resolution.
        dataset_id: Optional stable primary key (used by catalog seed).

    Returns:
        Persisted ``Dataset``.

    Raises:
        ValueError: Invalid format or empty root.
        DatasetAlreadyExistsError: Duplicate ``(slug, version)`` or id.
    """
    fmt = _validate_format(payload.format)
    root_uri = normalize_uri(payload.root_uri, base=base)
    assert_allowed_dataset_root(root_uri)
    row_id = uuid.UUID(str(dataset_id)) if dataset_id is not None else uuid.uuid4()
    row = Dataset(
        id=row_id,
        slug=payload.slug.strip(),
        version=payload.version.strip() or "1",
        display_name=payload.display_name.strip(),
        format=fmt,
        root_uri=root_uri,
        split_default=payload.split_default.strip() or "train",
        content_hash=payload.content_hash,
        num_classes=payload.num_classes,
        notes=payload.notes,
        created_by=payload.created_by,
        created_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    session.add(row)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise DatasetAlreadyExistsError(
            f"Dataset already exists: slug={row.slug!r} version={row.version!r}"
        ) from exc
    session.refresh(row)
    return row


def get_dataset_by_id(session: Session, dataset_id: uuid.UUID | str) -> Dataset:
    """Return a dataset by primary key.

    Args:
        session: Open SQLModel session.
        dataset_id: UUID or UUID string.

    Returns:
        Matching ``Dataset``.

    Raises:
        DatasetNotFoundError: No row for ``dataset_id``.
        ValueError: ``dataset_id`` is not a valid UUID.
    """
    if isinstance(dataset_id, str):
        dataset_id = uuid.UUID(dataset_id)
    row = session.get(Dataset, dataset_id)
    if row is None:
        raise DatasetNotFoundError(f"Dataset not found: id={dataset_id}")
    return row


def get_dataset_by_slug_version(
    session: Session,
    slug: str,
    version: str = "1",
) -> Dataset:
    """Return a dataset by ``(slug, version)``.

    Args:
        session: Open SQLModel session.
        slug: Dataset slug.
        version: Dataset version (default ``1``).

    Returns:
        Matching ``Dataset``.

    Raises:
        DatasetNotFoundError: No matching row.
    """
    statement = select(Dataset).where(
        Dataset.slug == slug.strip(),
        Dataset.version == (version.strip() or "1"),
    )
    row = session.exec(statement).first()
    if row is None:
        raise DatasetNotFoundError(
            f"Dataset not found: slug={slug!r} version={version!r}"
        )
    return row


def list_datasets(
    session: Session,
    *,
    slug: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[Dataset]:
    """List datasets ordered by slug, version.

    Args:
        session: Open SQLModel session.
        slug: Optional slug filter.
        limit: Max rows (capped at 1000).
        offset: Skip first ``offset`` rows.

    Returns:
        List of ``Dataset`` rows.
    """
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))
    statement = select(Dataset)
    if slug:
        statement = statement.where(Dataset.slug == slug.strip())
    statement = (
        statement.order_by(col(Dataset.slug), col(Dataset.version))
        .offset(offset)
        .limit(limit)
    )
    return list(session.exec(statement).all())
