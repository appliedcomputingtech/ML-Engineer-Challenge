"""Local hashed file catalog repository."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from models.db.hashing import FileDigest, hash_local_file
from models.db.tables.files import FILE_KINDS, CatalogFile, FileKind
from models.db.uris import normalize_uri

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class CatalogFileNotFoundError(LookupError):
    """Raised when a catalog file id is missing."""


class FileImmutableError(ValueError):
    """Raised when a caller tries to update or delete a file row."""


class FileHashMismatchError(ValueError):
    """Raised when on-disk bytes no longer match the cataloged SHA-256."""


def _forbid_file_mutation(*_args: object, **_kwargs: object) -> None:
    raise FileImmutableError("file catalog rows are immutable")


event.listen(CatalogFile, "before_update", _forbid_file_mutation)
event.listen(CatalogFile, "before_delete", _forbid_file_mutation)


def _validate_kind(kind: str) -> str:
    value = kind.strip()
    if value not in FILE_KINDS:
        raise ValueError(
            f"Unsupported file kind {kind!r}. Expected one of: {sorted(FILE_KINDS)}"
        )
    return value


def _validate_sha256(sha256: str) -> str:
    value = sha256.strip().lower()
    if not _SHA256_RE.fullmatch(value):
        raise ValueError(
            f"SHA-256 digest must be 64 lowercase hex characters: {sha256!r}"
        )
    return value


def _local_file_uri(path: str | Path, *, base: Path | None = None) -> Path:
    uri = normalize_uri(path, base=base)
    if "://" in uri:
        raise ValueError(f"File catalog requires a local filesystem path, got {uri!r}")
    return Path(uri)


def _stable_digest(path: Path) -> FileDigest:
    """Hash ``path`` twice and fail if the bytes change between reads."""
    first = hash_local_file(path)
    second = hash_local_file(path)
    if first != second:
        raise FileHashMismatchError(
            f"File changed while hashing {path}: "
            f"{first.sha256} ({first.size_bytes} bytes) then "
            f"{second.sha256} ({second.size_bytes} bytes)"
        )
    return first


def _assert_digest_matches(path: Path, expected: FileDigest) -> FileDigest:
    current = hash_local_file(path)
    if current != expected:
        raise FileHashMismatchError(
            f"File changed at {path}: expected {expected.sha256} "
            f"({expected.size_bytes} bytes), got {current.sha256} "
            f"({current.size_bytes} bytes)"
        )
    return current


def get_file(session: Session, file_id: uuid.UUID | str) -> CatalogFile:
    """Return a catalog file by primary key.

    Args:
        session: Open SQLModel session.
        file_id: UUID or UUID string.

    Returns:
        Matching ``CatalogFile``.

    Raises:
        CatalogFileNotFoundError: No row for ``file_id``.
        ValueError: ``file_id`` is not a valid UUID.
    """
    if isinstance(file_id, str):
        file_id = uuid.UUID(file_id)
    row = session.get(CatalogFile, file_id)
    if row is None:
        raise CatalogFileNotFoundError(f"File not found: id={file_id}")
    return row


def _get_by_kind_sha256(
    session: Session, *, kind: str, sha256: str
) -> CatalogFile | None:
    statement = select(CatalogFile).where(
        CatalogFile.kind == kind,
        CatalogFile.sha256 == sha256,
    )
    return session.exec(statement).first()


def get_file_by_kind_sha256(session: Session, kind: str, sha256: str) -> CatalogFile:
    """Return a catalog file by content identity ``(kind, sha256)``.

    Args:
        session: Open SQLModel session.
        kind: One of ``FILE_KINDS``.
        sha256: Lowercase hex SHA-256 digest.

    Returns:
        Matching ``CatalogFile``.

    Raises:
        CatalogFileNotFoundError: No row for ``(kind, sha256)``.
        ValueError: Unsupported kind or malformed digest.
    """
    kind_value = _validate_kind(kind)
    digest = _validate_sha256(sha256)
    row = _get_by_kind_sha256(session, kind=kind_value, sha256=digest)
    if row is None:
        raise CatalogFileNotFoundError(
            f"File not found: kind={kind_value!r} sha256={digest}"
        )
    return row


def verify_file(session: Session, file_id: uuid.UUID | str) -> CatalogFile:
    """Recompute SHA-256 for a cataloged file and fail on mismatch.

    Verification reads the stored URI pointer. Content-addressed reuse does
    not require that original path to remain available.

    Args:
        session: Open SQLModel session.
        file_id: UUID or UUID string.

    Returns:
        The catalog row when the on-disk bytes still match.

    Raises:
        CatalogFileNotFoundError: Catalog row is missing.
        FileHashMismatchError: File is missing or the digest/size changed.
    """
    row = get_file(session, file_id)
    path = Path(row.uri)
    try:
        digest = hash_local_file(path)
    except (FileNotFoundError, ValueError) as exc:
        raise FileHashMismatchError(
            f"Catalog file {row.id} failed verification at {row.uri}: {exc}"
        ) from exc
    if digest.sha256 != row.sha256 or digest.size_bytes != row.size_bytes:
        raise FileHashMismatchError(
            f"Catalog file {row.id} hash mismatch at {row.uri}: "
            f"expected {row.sha256} ({row.size_bytes} bytes), "
            f"got {digest.sha256} ({digest.size_bytes} bytes)"
        )
    return row


def store_file(
    session: Session,
    path: str | Path,
    kind: FileKind | str,
    *,
    base: Path | None = None,
) -> CatalogFile:
    """Hash a local file and insert or reuse a catalog row.

    Reuse is content-addressed on ``(kind, sha256)``. The caller's freshly
    hashed path is the identity check. The first stored URI is kept.

    Args:
        session: Open SQLModel session.
        path: Local file path or ``file://`` URI.
        kind: One of ``FILE_KINDS``.
        base: Optional base for relative paths.

    Returns:
        Existing or newly inserted ``CatalogFile``.

    Raises:
        ValueError: Unsupported kind or non-local URI.
        FileNotFoundError: Path does not exist.
        FileHashMismatchError: Bytes changed while hashing or after insert.
    """
    kind_value = _validate_kind(kind)
    file_path = _local_file_uri(path, base=base)
    digest = _stable_digest(file_path)

    existing = _get_by_kind_sha256(session, kind=kind_value, sha256=digest.sha256)
    if existing is not None:
        _assert_digest_matches(file_path, digest)
        return existing

    row = CatalogFile(
        kind=kind_value,
        uri=str(file_path),
        sha256=digest.sha256,
        size_bytes=digest.size_bytes,
        created_at=datetime.now(UTC),
    )
    session.add(row)
    try:
        _assert_digest_matches(file_path, digest)
        session.commit()
    except IntegrityError:
        session.rollback()
        raced = _get_by_kind_sha256(session, kind=kind_value, sha256=digest.sha256)
        if raced is None:
            raise
        _assert_digest_matches(file_path, digest)
        return raced
    except FileHashMismatchError:
        session.rollback()
        raise
    session.refresh(row)
    _assert_digest_matches(file_path, digest)
    return row


def update_file(*_args: object, **_kwargs: object) -> CatalogFile:
    """Reject updates; file rows are append-only.

    Raises:
        FileImmutableError: Always.
    """
    raise FileImmutableError("file catalog rows cannot be updated")


def delete_file(*_args: object, **_kwargs: object) -> None:
    """Reject deletes; file rows are append-only.

    Raises:
        FileImmutableError: Always.
    """
    raise FileImmutableError("file catalog rows cannot be deleted")
