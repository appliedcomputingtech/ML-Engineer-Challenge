"""Load database settings from YAML and environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path("configs/database.yml")
_DEFAULT_URL = "postgresql+psycopg://mlops:mlops@localhost:5432/mlops"
_DEFAULT_POOL_SIZE = 5
_DEFAULT_MAX_OVERFLOW = 10
_DEFAULT_POOL_PRE_PING = True
_DEFAULT_CONNECT_TIMEOUT_S = 5

ENV_DATABASE_URL = "DATABASE_URL"
ENV_DATABASE_ENABLED = "DATABASE_ENABLED"
ENV_CONFIG_PATH = "DATABASE_CONFIG_PATH"
ENV_LOAD_DOTENV = "DATABASE_LOAD_DOTENV"


@dataclass(frozen=True)
class DatabaseSettings:
    """Resolved SQLAlchemy / SQLModel connection settings."""

    enabled: bool
    url: str
    pool_size: int = _DEFAULT_POOL_SIZE
    max_overflow: int = _DEFAULT_MAX_OVERFLOW
    pool_pre_ping: bool = _DEFAULT_POOL_PRE_PING
    connect_timeout_s: int = _DEFAULT_CONNECT_TIMEOUT_S
    config_path: Path | None = None

    @property
    def is_sqlite(self) -> bool:
        """Return True when the URL targets SQLite."""
        return self.url.startswith("sqlite:")


def _repo_root() -> Path:
    # models/db/settings.py → repo root
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """Return the default ``configs/database.yml`` path."""
    return _repo_root() / _DEFAULT_CONFIG_PATH


def _apply_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` pairs from ``path`` without overriding existing env."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


def _load_yaml(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Database config root must be a mapping: {path}")
    return raw


def _parse_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def _absolutize_sqlite_url(url: str, *, base: Path) -> str:
    """Make relative ``sqlite:///path`` URLs absolute under ``base``."""
    prefix = "sqlite:///"
    if not url.startswith(prefix) or url.startswith("sqlite:////"):
        return url
    if url == "sqlite:///:memory:" or url.startswith("sqlite:///:memory:"):
        return url
    db_path = Path(url[len(prefix) :])
    if db_path.is_absolute():
        return url
    return f"sqlite:///{(base / db_path).resolve()}"


def _resolve_config_path(
    config_path: str | Path | None,
) -> tuple[Path, bool]:
    """Return ``(path, explicit)`` for the database YAML config."""
    env_config = os.environ.get(ENV_CONFIG_PATH)
    if config_path is not None:
        path = Path(config_path)
        explicit = True
    elif env_config:
        path = Path(env_config)
        explicit = True
    else:
        path = default_config_path()
        explicit = False

    if not path.is_absolute():
        path = (_repo_root() / path).resolve()
    return path, explicit


def load_database_settings(
    config_path: str | Path | None = None,
) -> DatabaseSettings:
    """Load settings from YAML, then apply environment overrides.

    Resolution order (highest wins): environment variables → YAML → defaults.
    A repo-root ``.env`` file is applied first for keys not already set in the
    process environment (so Compose / shell exports still win).

    Args:
        config_path: Optional path to ``database.yml``. Defaults to
            ``configs/database.yml`` or ``DATABASE_CONFIG_PATH``. Relative paths
            are resolved against the repository root.

    Returns:
        Resolved ``DatabaseSettings``.

    Raises:
        FileNotFoundError: When an explicit config path does not exist.
    """
    # Tests set DATABASE_LOAD_DOTENV=false so a developer ``.env`` cannot
    # override isolated SQLite URLs after ``monkeypatch.delenv``.
    if _parse_bool(os.environ.get(ENV_LOAD_DOTENV), default=True):
        _apply_dotenv(_repo_root() / ".env")

    path, explicit = _resolve_config_path(config_path)
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"Database config not found: {path}")
        raw: dict[str, Any] = {}
    else:
        raw = _load_yaml(path)

    root = _repo_root()

    enabled = _parse_bool(
        os.environ.get(ENV_DATABASE_ENABLED, raw.get("enabled")),
        default=True,
    )

    url = str(os.environ.get(ENV_DATABASE_URL) or raw.get("url") or _DEFAULT_URL)
    url = _absolutize_sqlite_url(url, base=root)

    pool_size = int(raw.get("pool_size", _DEFAULT_POOL_SIZE))
    max_overflow = int(raw.get("max_overflow", _DEFAULT_MAX_OVERFLOW))
    pool_pre_ping = _parse_bool(
        raw.get("pool_pre_ping"),
        default=_DEFAULT_POOL_PRE_PING,
    )
    connect_timeout_s = int(raw.get("connect_timeout_s", _DEFAULT_CONNECT_TIMEOUT_S))

    return DatabaseSettings(
        enabled=enabled,
        url=url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=pool_pre_ping,
        connect_timeout_s=connect_timeout_s,
        config_path=path if path.exists() else None,
    )
