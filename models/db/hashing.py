"""SHA-256 helpers for the local file catalog."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class FileDigest:
    """Content identity for one local file."""

    sha256: str
    size_bytes: int


def hash_local_file(path: str | Path) -> FileDigest:
    """Hash a local file and return its SHA-256 hex digest and size.

    Args:
        path: Filesystem path to a regular file.

    Returns:
        Digest with lowercase hex SHA-256 and byte length.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is not a regular file.
    """
    file_path = Path(path)
    if file_path.exists() and not file_path.is_file():
        raise ValueError(f"File catalog requires a regular file: {file_path}")

    digest = hashlib.sha256()
    size_bytes = 0
    try:
        handle = file_path.open("rb")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found: {file_path}") from exc
    except IsADirectoryError as exc:
        raise ValueError(f"File catalog requires a regular file: {file_path}") from exc

    with handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
            size_bytes += len(chunk)
    return FileDigest(sha256=digest.hexdigest(), size_bytes=size_bytes)
