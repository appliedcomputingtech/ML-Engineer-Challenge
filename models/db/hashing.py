"""SHA-256 helpers for the local file catalog and dataset trees."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

_CHUNK_SIZE = 1024 * 1024
_MANIFEST_CACHE: dict[
    tuple[str, tuple[tuple[str, int, int, int, int], ...]], FileDigest
] = {}
_MANIFEST_CACHE_LIMIT = 32


@dataclass(frozen=True)
class FileDigest:
    """Content identity for one local file or directory tree."""

    sha256: str
    size_bytes: int


def _stat_fingerprint(target: Path) -> tuple[tuple[str, int, int, int, int], ...]:
    """Return per-file identity used to detect mutation while hashing."""
    if target.is_file():
        stat = target.stat()
        return (
            (
                ".",
                int(stat.st_size),
                int(stat.st_mtime_ns),
                int(getattr(stat, "st_ctime_ns", 0)),
                int(getattr(stat, "st_ino", 0)),
            ),
        )
    entries: list[tuple[str, int, int, int, int]] = []
    for child in sorted(path for path in target.rglob("*") if path.is_file()):
        stat = child.stat()
        entries.append(
            (
                child.relative_to(target).as_posix(),
                int(stat.st_size),
                int(stat.st_mtime_ns),
                int(getattr(stat, "st_ctime_ns", 0)),
                int(getattr(stat, "st_ino", 0)),
            )
        )
    return tuple(entries)


def _hash_entry(path: Path, relative: str) -> tuple[str, int, str]:
    digest = hash_local_file(path)
    return relative, digest.size_bytes, digest.sha256


def hash_directory_manifest(path: str | Path) -> FileDigest:
    """Hash a directory tree from relative paths, sizes, and file digests.

    Args:
        path: Existing directory.

    Returns:
        Digest of the canonical manifest and total file bytes.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is not a directory, or bytes change while hashing.
    """
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    if not target.is_dir():
        raise ValueError(f"Directory hashing requires a directory: {target}")

    before = _stat_fingerprint(target)
    cache_key = (str(target.resolve()), before)
    cached = _MANIFEST_CACHE.get(cache_key)
    if cached is not None:
        return cached
    files = sorted(child for child in target.rglob("*") if child.is_file())
    if len(files) >= 32:
        with ThreadPoolExecutor() as pool:
            entries = list(
                pool.map(
                    lambda child: _hash_entry(
                        child, child.relative_to(target).as_posix()
                    ),
                    files,
                )
            )
    else:
        entries = [
            _hash_entry(child, child.relative_to(target).as_posix()) for child in files
        ]
    entries.sort(key=lambda item: item[0])

    digest = hashlib.sha256()
    size_bytes = 0
    for relative, child_size, sha256 in entries:
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(str(child_size).encode())
        digest.update(b"\0")
        digest.update(sha256.encode())
        digest.update(b"\n")
        size_bytes += child_size

    after = _stat_fingerprint(target)
    if before != after:
        raise ValueError(f"Dataset changed while hashing: {target}")
    result = FileDigest(sha256=digest.hexdigest(), size_bytes=size_bytes)
    if len(_MANIFEST_CACHE) >= _MANIFEST_CACHE_LIMIT:
        _MANIFEST_CACHE.pop(next(iter(_MANIFEST_CACHE)))
    _MANIFEST_CACHE[cache_key] = result
    return result


def hash_local_path(path: str | Path) -> FileDigest:
    """Hash a file or a directory tree for lineage snapshots.

    Directory hashes use the same manifest as catalog ``content_hash``:
    relative POSIX paths, sizes, and per-file SHA-256 digests.

    Args:
        path: Filesystem path to a regular file or directory.

    Returns:
        Digest with lowercase hex SHA-256 and total byte length.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: ``path`` is neither a file nor a directory.
    """
    target = Path(path)
    if target.is_file():
        return hash_local_file(target)
    if not target.exists():
        raise FileNotFoundError(f"Path not found: {target}")
    if not target.is_dir():
        raise ValueError(f"Lineage hashing requires a file or directory: {target}")
    return hash_directory_manifest(target)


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
