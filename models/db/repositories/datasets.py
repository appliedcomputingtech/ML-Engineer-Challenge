"""Dataset catalog repository."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from models.db.dataset_manifest import compute_dataset_content_hash
from models.db.tables.datasets import DATASET_FORMATS, Dataset, DatasetCreate
from models.db.uris import assert_allowed_dataset_root, normalize_uri

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class DatasetAlreadyExistsError(ValueError):
    """Raised when ``(slug, version)`` or id is already registered."""


class DatasetNotFoundError(LookupError):
    """Raised when a dataset id or slug/version is missing."""


class DatasetImmutableError(ValueError):
    """Raised when a caller tries to update or delete a dataset row."""


class DatasetHashMismatchError(ValueError):
    """Raised when on-disk bytes no longer match the cataloged content hash."""


@dataclass(frozen=True)
class DatasetWriteResult:
    """Outcome of a catalog insert or content-addressed reuse."""

    row: Dataset
    created: bool


def _forbid_dataset_mutation(*_args: object, **_kwargs: object) -> None:
    raise DatasetImmutableError("dataset catalog rows are immutable")


event.listen(Dataset, "before_update", _forbid_dataset_mutation)
event.listen(Dataset, "before_delete", _forbid_dataset_mutation)


def _validate_format(fmt: str) -> str:
    value = fmt.strip()
    if value not in DATASET_FORMATS:
        raise ValueError(
            f"Unsupported dataset format {fmt!r}. "
            f"Expected one of: {sorted(DATASET_FORMATS)}"
        )
    return value


def _version_sort_key(version: str) -> tuple[int, int, str]:
    if version.isdigit():
        return (0, int(version), version)
    return (1, 0, version)


def _local_dataset_root(root_uri: str) -> Path:
    if "://" in root_uri and not root_uri.startswith("file:"):
        raise ValueError(
            f"Dataset catalog requires a local filesystem path, got {root_uri!r}"
        )
    path = Path(root_uri)
    if not path.exists():
        raise FileNotFoundError(f"Dataset root not found: {path}")
    if not path.is_file() and not path.is_dir():
        raise ValueError(f"Dataset root must be a file or directory: {path}")
    return path


def _validate_optional_hash(content_hash: str | None, computed: str) -> None:
    if content_hash is None or not str(content_hash).strip():
        return
    value = str(content_hash).strip().lower()
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(
            f"content_hash must be 64 lowercase hex characters: {content_hash!r}"
        )
    if value != computed:
        raise ValueError(
            "content_hash does not match dataset bytes: "
            f"expected {computed}, got {value}"
        )


@contextmanager
def dataset_mutation_hatch(session: Session) -> Iterator[None]:
    """Temporarily lift dataset immutability guards for privileged rewrites."""
    bind = session.get_bind()
    dialect = bind.dialect.name
    try:
        if dialect == "sqlite":
            session.execute(text("DROP TRIGGER IF EXISTS datasets_no_delete"))
            session.execute(text("DROP TRIGGER IF EXISTS datasets_no_update"))
        elif dialect == "postgresql":
            session.execute(
                text("ALTER TABLE datasets DISABLE TRIGGER datasets_no_delete")
            )
            session.execute(
                text("ALTER TABLE datasets DISABLE TRIGGER datasets_no_update")
            )
        yield
    finally:
        from models.db.migrations import apply_catalog_migrations

        apply_catalog_migrations(bind)


def list_datasets_for_slug(session: Session, slug: str) -> list[Dataset]:
    """Return every version of ``slug``, ordered by numeric version."""
    statement = select(Dataset).where(Dataset.slug == slug.strip())
    rows = list(session.exec(statement).all())
    rows.sort(key=lambda row: _version_sort_key(row.version))
    return rows


def find_dataset_by_slug_hash(
    session: Session, slug: str, content_hash: str
) -> Dataset | None:
    """Return the slug version whose ``content_hash`` matches, if any."""
    statement = select(Dataset).where(
        Dataset.slug == slug.strip(),
        Dataset.content_hash == content_hash,
    )
    return session.exec(statement).first()


def next_dataset_version(versions: list[str]) -> str:
    """Allocate the next numeric version string from existing versions."""
    numeric = [int(value) for value in versions if value.isdigit()]
    if numeric:
        return str(max(numeric) + 1)
    return str(len(versions) + 1)


def backfill_dataset_content_hash(session: Session, row: Dataset) -> Dataset:
    """Fill a legacy NULL ``content_hash`` from current on-disk bytes."""
    if row.content_hash:
        return row
    computed = compute_dataset_content_hash(row.root_uri)
    bind = session.get_bind()
    stored_id = row.id.hex if bind.dialect.name == "sqlite" else str(row.id)
    with dataset_mutation_hatch(session):
        session.execute(
            text(
                "UPDATE datasets SET content_hash = :content_hash "
                "WHERE id = :id AND content_hash IS NULL"
            ),
            {"content_hash": computed, "id": stored_id},
        )
        session.commit()
    session.refresh(row)
    return row


def backfill_null_dataset_hashes(session: Session, slug: str | None = None) -> None:
    """Backfill NULL content hashes for one slug or the whole catalog."""
    statement = select(Dataset).where(Dataset.content_hash.is_(None))
    if slug:
        statement = statement.where(Dataset.slug == slug.strip())
    for row in list(session.exec(statement).all()):
        if Path(row.root_uri).exists():
            backfill_dataset_content_hash(session, row)


def verify_dataset_row(session: Session, row: Dataset) -> Dataset:
    """Recompute the catalog hash and fail if on-disk bytes drifted.

    Args:
        session: Open SQLModel session.
        row: Catalog row to verify.

    Returns:
        The same row after optional NULL-hash backfill.

    Raises:
        DatasetHashMismatchError: Root is missing or the digest changed.
        FileNotFoundError: Root is missing and cannot be hashed.
        ValueError: Root is not a local file or directory.
    """
    if row.content_hash is None:
        if Path(row.root_uri).exists():
            row = backfill_dataset_content_hash(session, row)
        else:
            raise DatasetHashMismatchError(
                f"Catalog dataset {row.slug}@{row.version} has no content_hash "
                f"and root is missing: {row.root_uri}"
            )
    try:
        current = compute_dataset_content_hash(row.root_uri)
    except (FileNotFoundError, ValueError) as exc:
        raise DatasetHashMismatchError(
            f"Catalog dataset {row.id} failed verification at {row.root_uri}: {exc}"
        ) from exc
    if current != row.content_hash:
        raise DatasetHashMismatchError(
            f"Catalog dataset {row.slug}@{row.version} hash mismatch at "
            f"{row.root_uri}: expected {row.content_hash}, got {current}"
        )
    return row


def _allocate_version(session: Session, slug: str, requested: str) -> str:
    versions = [row.version for row in list_datasets_for_slug(session, slug)]
    if requested not in versions:
        return requested
    return next_dataset_version(versions)


def create_dataset_with_status(
    session: Session,
    payload: DatasetCreate,
    *,
    base: Path | None = None,
    dataset_id: uuid.UUID | str | None = None,
) -> DatasetWriteResult:
    """Register a dataset version from local bytes.

    Identical content for a slug returns the existing version. Changed content
    inserts ``payload.version`` when that slot is free, otherwise the next
    numeric version. Existing rows are never updated.

    Args:
        session: Open SQLModel session.
        payload: Create payload.
        base: Optional base for relative ``root_uri`` resolution.
        dataset_id: Optional stable primary key used only on a new insert.

    Returns:
        Existing matching version, or a newly persisted ``Dataset``.

    Raises:
        ValueError: Invalid format, remote URI, or mismatched ``content_hash``.
        FileNotFoundError: Dataset root is missing.
        DatasetAlreadyExistsError: Duplicate id or ``(slug, version)`` insert race.
        DatasetHashMismatchError: Reused row no longer matches disk.
    """
    fmt = _validate_format(payload.format)
    root_uri = normalize_uri(payload.root_uri, base=base)
    assert_allowed_dataset_root(root_uri)
    _local_dataset_root(root_uri)
    content_hash = compute_dataset_content_hash(root_uri)
    _validate_optional_hash(payload.content_hash, content_hash)
    slug = payload.slug.strip()
    backfill_null_dataset_hashes(session, slug)

    existing = find_dataset_by_slug_hash(session, slug, content_hash)
    if existing is not None:
        verified = verify_dataset_row(session, existing)
        return DatasetWriteResult(row=verified, created=False)

    requested = payload.version.strip() or "1"
    version = _allocate_version(session, slug, requested)
    row_id = uuid.UUID(str(dataset_id)) if dataset_id is not None else uuid.uuid4()
    row = Dataset(
        id=row_id,
        slug=slug,
        version=version,
        display_name=payload.display_name.strip(),
        format=fmt,
        root_uri=root_uri,
        split_default=payload.split_default.strip() or "train",
        content_hash=content_hash,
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
        raced = find_dataset_by_slug_hash(session, slug, content_hash)
        if raced is not None:
            return DatasetWriteResult(
                row=verify_dataset_row(session, raced), created=False
            )
        raise DatasetAlreadyExistsError(
            f"Dataset already exists: slug={row.slug!r} version={row.version!r}"
        ) from exc
    session.refresh(row)
    return DatasetWriteResult(row=verify_dataset_row(session, row), created=True)


def create_dataset(
    session: Session,
    payload: DatasetCreate,
    *,
    base: Path | None = None,
    dataset_id: uuid.UUID | str | None = None,
) -> Dataset:
    """Register a dataset version and return the catalog row.

    See ``create_dataset_with_status`` for allocation and error behavior.
    """
    return create_dataset_with_status(
        session, payload, base=base, dataset_id=dataset_id
    ).row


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
    """List datasets ordered by slug, then numeric version.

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
    rows = list(session.exec(statement).all())
    rows.sort(key=lambda row: (row.slug, _version_sort_key(row.version)))
    return rows[offset : offset + limit]


def update_dataset(*_args: object, **_kwargs: object) -> Dataset:
    """Reject updates; dataset rows are append-only.

    Raises:
        DatasetImmutableError: Always.
    """
    raise DatasetImmutableError("dataset catalog rows cannot be updated")


def delete_dataset(*_args: object, **_kwargs: object) -> None:
    """Reject deletes; dataset rows are append-only.

    Raises:
        DatasetImmutableError: Always.
    """
    raise DatasetImmutableError("dataset catalog rows cannot be deleted")


def delete_unreferenced_dataset_row(session: Session, dataset_id: uuid.UUID) -> None:
    """Delete one unreferenced seed row after dropping immutability guards.

    This is only for rewriting a legacy seed UUID onto the uuid5 id pinned by
    shipped train YAMLs. Normal catalog callers must use ``delete_dataset``.
    """
    bind = session.get_bind()
    stored_id = dataset_id.hex if bind.dialect.name == "sqlite" else str(dataset_id)
    with dataset_mutation_hatch(session):
        session.execute(
            text("DELETE FROM datasets WHERE id = :id"),
            {"id": stored_id},
        )
        session.commit()
