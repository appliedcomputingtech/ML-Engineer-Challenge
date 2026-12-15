"""Content-hash helpers for immutable dataset versions."""

from __future__ import annotations

import hashlib
from pathlib import Path

from models.db.hashing import hash_directory_manifest, hash_local_file


def compute_dataset_content_hash(root: str | Path) -> str:
    """Return a SHA-256 manifest hash for a dataset root.

    Directory hashes list relative POSIX paths, sizes, and per-file SHA-256
    digests. File roots hash a one-entry manifest. Remote URIs are rejected.

    Args:
        root: Existing local dataset directory or file.

    Returns:
        Lowercase hex SHA-256 of the manifest.

    Raises:
        FileNotFoundError: ``root`` does not exist.
        ValueError: ``root`` is a remote URI or an unsupported path type.
    """
    raw = str(root).strip()
    if "://" in raw and not raw.startswith("file:"):
        raise ValueError(
            f"Dataset content hashing requires a local filesystem path, got {raw!r}"
        )
    target = Path(raw)
    if not target.exists():
        raise FileNotFoundError(f"Dataset root not found: {target}")

    if target.is_file():
        digest = hashlib.sha256()
        file_digest = hash_local_file(target)
        digest.update(target.name.encode())
        digest.update(b"\0")
        digest.update(str(file_digest.size_bytes).encode())
        digest.update(b"\0")
        digest.update(file_digest.sha256.encode())
        digest.update(b"\n")
        return digest.hexdigest()
    if target.is_dir():
        return hash_directory_manifest(target).sha256
    raise ValueError(f"Dataset hashing requires a file or directory: {target}")
