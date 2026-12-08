"""Load MLflow tracking / artifact settings from YAML and environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_PATH = Path("configs/mlflow.yml")
_DEFAULT_TRACKING_URI = "sqlite:///models/mlflow/tracking.db"
_DEFAULT_ARTIFACT_ROOT = "models/mlflow/artifacts"
_DEFAULT_EXPERIMENT_NAME = "appliedcomputing-ml"

ENV_TRACKING_URI = "MLFLOW_TRACKING_URI"
ENV_ARTIFACT_ROOT = "MLFLOW_ARTIFACT_ROOT"
ENV_EXPERIMENT_NAME = "MLFLOW_EXPERIMENT_NAME"
ENV_REGISTRY_URI = "MLFLOW_REGISTRY_URI"
ENV_CONFIG_PATH = "MLFLOW_CONFIG_PATH"


@dataclass(frozen=True)
class MlflowSettings:
    """Resolved MLflow connection and artifact locations."""

    tracking_uri: str
    artifact_root: str
    experiment_name: str
    registry_uri: str
    config_path: Path | None = None

    @property
    def artifact_root_path(self) -> Path:
        """Local filesystem path for the artifact root (when file-based)."""
        return Path(self.artifact_root).expanduser().resolve()

    @property
    def artifact_root_uri(self) -> str:
        """URI form of ``artifact_root`` suitable for experiment creation."""
        root = self.artifact_root
        if "://" in root:
            return root
        return self.artifact_root_path.as_uri()


def _repo_root() -> Path:
    # models/mlflow_tracking/settings.py → repo root
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """Return the default ``configs/mlflow.yml`` path (repo-relative)."""
    return _repo_root() / _DEFAULT_CONFIG_PATH


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"MLflow config root must be a mapping: {path}")
    return raw


def _absolutize_sqlite_uri(uri: str, *, base: Path) -> str:
    """Make relative ``sqlite:///path`` URIs absolute under ``base``."""
    prefix = "sqlite:///"
    # Absolute filesystem paths use sqlite://// (four slashes) already.
    if not uri.startswith(prefix) or uri.startswith("sqlite:////"):
        return uri
    db_path = Path(uri[len(prefix) :])
    if db_path.is_absolute():
        return uri
    return f"sqlite:///{(base / db_path).resolve()}"


def _sqlite_parent_dir(tracking_uri: str) -> Path | None:
    """Return the directory that should exist for a sqlite tracking URI."""
    prefix = "sqlite:///"
    if not tracking_uri.startswith(prefix):
        return None
    return Path(tracking_uri[len(prefix) :]).parent


def ensure_local_store_dirs(settings: MlflowSettings) -> None:
    """Create local sqlite DB and artifact directories when using file backends."""
    parent = _sqlite_parent_dir(settings.tracking_uri)
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    if "://" not in settings.artifact_root:
        path = Path(settings.artifact_root)
        if not path.is_absolute():
            path = _repo_root() / path
        path.mkdir(parents=True, exist_ok=True)


def load_mlflow_settings(
    config_path: str | Path | None = None,
    *,
    ensure_dirs: bool = True,
) -> MlflowSettings:
    """Load settings from YAML, then apply environment overrides.

    Resolution order (highest wins): environment variables → YAML → defaults.

    Args:
        config_path: Optional path to ``mlflow.yml``. Defaults to
            ``configs/mlflow.yml`` or ``MLFLOW_CONFIG_PATH``.
        ensure_dirs: When True, create local tracking/artifact directories.

    Returns:
        Resolved ``MlflowSettings``.
    """
    env_config = os.environ.get(ENV_CONFIG_PATH)
    if config_path is not None:
        path = Path(config_path)
    elif env_config:
        path = Path(env_config)
    else:
        path = default_config_path()

    if not path.is_absolute():
        path = (_repo_root() / path).resolve()

    raw = _load_yaml(path) if path.exists() else {}
    root = _repo_root()

    tracking_uri = _absolutize_sqlite_uri(
        str(
            os.environ.get(ENV_TRACKING_URI)
            or raw.get("tracking_uri")
            or _DEFAULT_TRACKING_URI
        ),
        base=root,
    )

    artifact_root = str(
        os.environ.get(ENV_ARTIFACT_ROOT)
        or raw.get("artifact_root")
        or _DEFAULT_ARTIFACT_ROOT
    )
    if "://" not in artifact_root:
        art_path = Path(artifact_root)
        if not art_path.is_absolute():
            artifact_root = str((root / art_path).resolve())

    experiment_name = str(
        os.environ.get(ENV_EXPERIMENT_NAME)
        or raw.get("experiment_name")
        or _DEFAULT_EXPERIMENT_NAME
    )

    registry_env = os.environ.get(ENV_REGISTRY_URI)
    yaml_registry = raw.get("registry_uri")
    if registry_env:
        registry_uri = _absolutize_sqlite_uri(registry_env, base=root)
    elif yaml_registry in (None, "", "null"):
        registry_uri = tracking_uri
    else:
        registry_uri = _absolutize_sqlite_uri(str(yaml_registry), base=root)

    settings = MlflowSettings(
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
        experiment_name=experiment_name,
        registry_uri=registry_uri,
        config_path=path if path.exists() else None,
    )
    if ensure_dirs:
        ensure_local_store_dirs(settings)
    return settings
