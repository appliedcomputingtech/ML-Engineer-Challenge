"""Helpers for normalizing dataset/model filesystem URIs."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import unquote, urlparse

ENV_DATASETS_ROOT = "DATASETS_ROOT"
ENV_DATASETS_ALLOW_ANY_ROOT = "DATASETS_ALLOW_ANY_ROOT"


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


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def default_datasets_root() -> Path:
    """Return the allowed local dataset root (``DATASETS_ROOT`` or ``datasets/``)."""
    override = os.environ.get(ENV_DATASETS_ROOT)
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve()
    return (Path(__file__).resolve().parents[2] / "datasets").resolve()


def assert_allowed_dataset_root(root_uri: str) -> None:
    """Reject local dataset roots outside ``DATASETS_ROOT``.

    Non-file URIs are catalog pointers and are left unchanged. Tests set
    ``DATASETS_ALLOW_ANY_ROOT=true`` so fixtures can register ``tmp_path``.
    """
    if _env_flag(ENV_DATASETS_ALLOW_ANY_ROOT, default=False):
        return
    if "://" in root_uri and not root_uri.startswith("file:"):
        return
    root = Path(root_uri).expanduser().resolve()
    allowed = default_datasets_root()
    try:
        root.relative_to(allowed)
    except ValueError as exc:
        raise ValueError(
            f"Dataset root {root} is outside allowed DATASETS_ROOT {allowed}"
        ) from exc
