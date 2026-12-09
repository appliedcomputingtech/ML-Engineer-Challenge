"""Helpers for normalizing dataset/model filesystem URIs."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlparse


def normalize_uri(path_or_uri: str | Path, *, base: Path | None = None) -> str:
    """Return an absolute filesystem path for local roots, else a URI pointer.

    Relative paths are resolved against ``base`` (default: process cwd). Empty
    strings and scheme-less values that cannot be resolved raise ``ValueError``.

    Args:
        path_or_uri: Local path, ``file://`` URI, or other URI (returned as-is
            when the scheme is not ``file``, or when ``file`` points at a
            non-local host).
        base: Directory used to resolve relative paths.

    Returns:
        Absolute filesystem path string for plain paths and local ``file://`` /
        ``file://localhost/...`` inputs (so callers can use ``Path(root_uri)``).
        Non-file URIs and remote ``file://host/...`` URIs are returned unchanged
        after stripping surrounding whitespace.
    """
    if path_or_uri is None:
        raise ValueError("path_or_uri is required")

    raw = str(path_or_uri).strip()
    if not raw:
        raise ValueError("path_or_uri must be a non-empty string")

    if "://" in raw:
        parsed = urlparse(raw)
        if parsed.scheme != "file":
            return raw
        # Remote file URIs (UNC / host) are catalog pointers — do not rewrite.
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            return raw
        # file:///abs or file://localhost/abs → absolute filesystem path
        path_part = unquote(parsed.path)
        resolved = Path(path_part).expanduser()
        if not resolved.is_absolute():
            root = base if base is not None else Path.cwd()
            resolved = (root / resolved).resolve()
        else:
            resolved = resolved.resolve()
        return str(resolved)

    path = Path(raw).expanduser()
    if not path.is_absolute():
        root = base if base is not None else Path.cwd()
        path = root / path
    return str(path.resolve())
