"""Model registry helpers: register checkpoints, resolve URIs, set aliases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from models.mlflow_tracking.client import get_client
from models.mlflow_tracking.lineage import (
    ALIAS_CHALLENGER,
    ALIAS_CHAMPION,
    CHECKPOINT_ARTIFACT_PATH,
    validate_alias,
)
from models.mlflow_tracking.settings import MlflowSettings, load_mlflow_settings


@dataclass(frozen=True)
class RegisteredCheckpoint:
    """Result of registering a checkpoint artifact under a model name."""

    name: str
    version: str
    run_id: str
    source: str
    model_uri: str


def _client(settings: MlflowSettings | None) -> MlflowClient:
    return get_client(settings or load_mlflow_settings())


def _is_alias_not_found(exc: MlflowException) -> bool:
    """Return True when ``exc`` means a registry alias is missing.

    Other ``MlflowException`` codes (e.g. store/DB failures) must not be
    treated as a soft miss — callers that fall back to ``latest`` would
    otherwise silently unpin from ``champion``.
    """
    if exc.error_code != "INVALID_PARAMETER_VALUE":
        return False
    message = str(exc).lower()
    return "alias" in message and "not found" in message


def ensure_registered_model(
    name: str, *, settings: MlflowSettings | None = None
) -> None:
    """Create a registered model ``name`` if it does not already exist.

    Race-safe: concurrent callers may both miss the get and race on create.
    Only treat ``RESOURCE_DOES_NOT_EXIST`` as a create signal; ignore
    ``RESOURCE_ALREADY_EXISTS`` on create. Other store/DB failures propagate.
    """
    client = _client(settings)
    try:
        client.get_registered_model(name)
        return
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    try:
        client.create_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_ALREADY_EXISTS":
            raise


def register_checkpoint(
    *,
    name: str,
    run_id: str,
    artifact_path: str = CHECKPOINT_ARTIFACT_PATH,
    settings: MlflowSettings | None = None,
) -> RegisteredCheckpoint:
    """Register run artifacts under ``artifact_path`` as a new model version.

    Uses ``MlflowClient.create_model_version`` so raw checkpoint folders
    (e.g. logged ``.pt`` files) work without requiring an MLflow pyfunc flavor.

    Args:
        name: Registered model name (typically train ``experiment.name``).
        run_id: Source MLflow run that already logged the checkpoint artifacts.
        artifact_path: Artifact subdirectory on the run (default ``checkpoints``).
        settings: Optional MLflow settings override.

    Returns:
        ``RegisteredCheckpoint`` with version and ``models:/`` URI.
    """
    client = _client(settings)
    ensure_registered_model(name, settings=settings)
    source = f"runs:/{run_id}/{artifact_path.strip('/')}"
    mv = client.create_model_version(name=name, source=source, run_id=run_id)
    version = str(mv.version)
    return RegisteredCheckpoint(
        name=name,
        version=version,
        run_id=run_id,
        source=source,
        model_uri=f"models:/{name}/{version}",
    )


def resolve_model_uri(
    name: str,
    *,
    version: str | int | None = None,
    alias: str | None = None,
) -> str:
    """Build a ``models:/`` URI from name + version or alias.

    Args:
        name: Registered model name.
        version: Explicit version number. Mutually exclusive with ``alias``.
        alias: Registry alias (``champion`` / ``challenger``).

    Returns:
        URI like ``models:/name/1`` or ``models:/name/champion``.

    Raises:
        ValueError: If both or neither of version/alias are provided, or alias
            is not in the allowed set.
    """
    if version is not None and alias is not None:
        raise ValueError("Provide only one of version or alias")
    if version is None and alias is None:
        raise ValueError("Provide version or alias")
    if alias is not None:
        validate_alias(alias)
        return f"models:/{name}/{alias}"
    return f"models:/{name}/{version}"


def get_model_version(
    name: str,
    *,
    version: str | int | None = None,
    alias: str | None = None,
    settings: MlflowSettings | None = None,
) -> ModelVersion:
    """Fetch a ``ModelVersion`` by version number or alias."""
    client = _client(settings)
    if alias is not None:
        if version is not None:
            raise ValueError("Provide only one of version or alias")
        validate_alias(alias)
        return client.get_model_version_by_alias(name, alias)
    if version is None:
        raise ValueError("Provide version or alias")
    return client.get_model_version(name, str(version))


def latest_model_version(
    name: str, *, settings: MlflowSettings | None = None
) -> ModelVersion:
    """Return the highest-numbered model version for ``name``.

    Raises:
        LookupError: If the registered model has no versions.
    """
    client = _client(settings)
    versions = client.search_model_versions(f"name='{name}'")
    if not versions:
        raise LookupError(f"No model versions found for registered model {name!r}")
    return max(versions, key=lambda mv: int(mv.version))


def resolve_checkpoint_uri(
    name: str,
    *,
    version: str | int | None = None,
    alias: str | None = None,
    settings: MlflowSettings | None = None,
) -> str:
    """Resolve to a concrete ``models:/name/<version>`` URI.

    When neither version nor alias is given, uses ``champion`` if present,
    otherwise the latest version.
    """
    client = _client(settings)
    if version is not None and alias is not None:
        raise ValueError("Provide only one of version or alias")

    if alias is not None:
        validate_alias(alias)
        mv = client.get_model_version_by_alias(name, alias)
        return f"models:/{name}/{mv.version}"

    if version is not None:
        return f"models:/{name}/{version}"

    try:
        mv = client.get_model_version_by_alias(name, ALIAS_CHAMPION)
        return f"models:/{name}/{mv.version}"
    except MlflowException as exc:
        if not _is_alias_not_found(exc):
            raise
        mv = latest_model_version(name, settings=settings)
        return f"models:/{name}/{mv.version}"


def set_alias(
    name: str,
    alias: str,
    version: str | int,
    *,
    settings: MlflowSettings | None = None,
) -> str:
    """Point ``alias`` (``champion`` / ``challenger``) at ``version``.

    Returns:
        The ``models:/name/alias`` URI.
    """
    validate_alias(alias)
    client = _client(settings)
    client.set_registered_model_alias(name, alias, str(version))
    return f"models:/{name}/{alias}"


def clear_alias(
    name: str,
    alias: str,
    *,
    settings: MlflowSettings | None = None,
) -> None:
    """Delete a registered model alias when present."""
    validate_alias(alias)
    client = _client(settings)
    try:
        client.delete_registered_model_alias(name, alias)
    except MlflowException:
        return


def download_model_artifacts(
    model_uri: str,
    *,
    dst_path: str | Path | None = None,
    settings: MlflowSettings | None = None,
) -> Path:
    """Download artifacts for a ``models:/`` or ``runs:/`` URI to ``dst_path``.

    Passes ``tracking_uri`` / ``registry_uri`` from ``settings`` (or loaded
    defaults) so downloads hit the same store as registry helpers that use
    ``get_client``, rather than relying on process-global MLflow URIs.

    Returns:
        Local directory (or file) path returned by MLflow.
    """
    cfg = settings or load_mlflow_settings()
    local = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(dst_path) if dst_path is not None else None,
        tracking_uri=cfg.tracking_uri,
        registry_uri=cfg.registry_uri,
    )
    return Path(local)


def find_checkpoint_file(
    local_dir: str | Path,
    *,
    preferred_names: tuple[str, ...] = ("best.pt", "last.pt"),
) -> Path:
    """Find a checkpoint file under a downloaded artifact directory.

    Prefers ``best.pt`` / ``last.pt``, then any ``*.pt`` / ``*.pth``.
    """
    root = Path(local_dir)
    if root.is_file():
        return root
    for name in preferred_names:
        candidate = root / name
        if candidate.is_file():
            return candidate
        matches = list(root.rglob(name))
        if matches:
            return matches[0]
    for pattern in ("*.pt", "*.pth"):
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No checkpoint (.pt/.pth) found under {root}")


# Re-export alias constants for callers.
__all__ = [
    "ALIAS_CHALLENGER",
    "ALIAS_CHAMPION",
    "RegisteredCheckpoint",
    "clear_alias",
    "download_model_artifacts",
    "ensure_registered_model",
    "find_checkpoint_file",
    "get_model_version",
    "latest_model_version",
    "register_checkpoint",
    "resolve_checkpoint_uri",
    "resolve_model_uri",
    "set_alias",
]
