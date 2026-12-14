"""Resolve optimize/validate checkpoints from catalog, paths, or MLflow versions.

Alias pins (``production_ready`` / ``challenger``) resolve via the Postgres
catalog (SoT). MLflow is used for concrete ``models:/name/<version>`` artifact
download and lineage only.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from models.db.catalog_models import database_catalog_enabled
from models.db.repositories.models import (
    ModelNotFoundError,
    get_latest_model_by_name,
    get_model_by_id,
    get_model_by_name_alias,
)
from models.db.session import get_session
from models.mlflow_tracking.client import configure_mlflow, get_client
from models.mlflow_tracking.registry import (
    download_model_artifacts,
    find_checkpoint_file,
    resolve_checkpoint_uri,
)
from models.mlflow_tracking.settings import MlflowSettings

logger = logging.getLogger(__name__)

_MODELS_URI_RE = re.compile(
    r"^models:/([^/]+)/(?:([0-9]+)|(production_ready|challenger))$"
)
_CATALOG_URI_RE = re.compile(r"^catalog:([^/]+)/(production_ready|challenger)$")


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Result of resolving a checkpoint for optimize/validate."""

    weights_path: str
    source: str  # weights_path | mlflow | catalog
    model_uri: str | None = None
    source_run_id: str | None = None
    registered_name: str | None = None
    version: str | None = None
    model_id: str | None = None


def parse_models_uri(model_uri: str) -> tuple[str, str | None, str | None]:
    """Parse ``models:/name/version`` or ``models:/name/alias``.

    Returns:
        ``(name, version, alias)`` — exactly one of version/alias is set.
    """
    match = _MODELS_URI_RE.match(model_uri.strip())
    if not match:
        raise ValueError(
            f"Unsupported model URI {model_uri!r}. "
            "Expected models:/<name>/<version> or models:/<name>/<alias> "
            "with alias production_ready|challenger."
        )
    name, version, alias = match.group(1), match.group(2), match.group(3)
    return name, version, alias


def parse_catalog_uri(uri: str) -> tuple[str, str] | None:
    """Parse ``catalog:name/alias`` or return None."""
    match = _CATALOG_URI_RE.match(uri.strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def _catalog_row_to_concrete_uri(row) -> str | None:
    """Build a concrete ``models:/name/version`` URI from a catalog row."""
    if row.mlflow_model_uri:
        try:
            name, version, alias = parse_models_uri(row.mlflow_model_uri)
            if version is not None and alias is None:
                return f"models:/{name}/{version}"
        except ValueError:
            pass
    if row.name and row.registry_version:
        return f"models:/{row.name}/{row.registry_version}"
    return None


def _lineage_from_concrete_uri(
    model_uri: str | None,
    *,
    settings: MlflowSettings | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(model_uri, name, version, source_run_id)`` when resolvable."""
    if not model_uri:
        return None, None, None, None
    try:
        name, version, alias = parse_models_uri(model_uri)
    except ValueError:
        return model_uri, None, None, None
    if alias is not None or version is None:
        return model_uri, name, version, None
    cfg = configure_mlflow(settings)
    try:
        mv = get_client(cfg).get_model_version(name, str(version))
        return model_uri, name, str(version), mv.run_id
    except Exception:
        logger.debug("MLflow lineage lookup failed for %s", model_uri, exc_info=True)
        return model_uri, name, str(version), None


def _require_catalog_enabled(*, for_alias: bool) -> None:
    if database_catalog_enabled():
        return
    kind = "alias" if for_alias else "catalog"
    raise RuntimeError(
        f"Resolving model {kind} requires database.enabled=true "
        "(Postgres catalog is the alias source of truth)."
    )


def _resolve_catalog_row(
    *,
    model_id: str | None,
    name: str | None,
    alias: str | None,
    name_only: bool,
):
    """Load a catalog row; raises FileNotFoundError / RuntimeError / ValueError."""
    if model_id:
        _require_catalog_enabled(for_alias=False)
        with get_session() as session:
            try:
                return get_model_by_id(session, model_id)
            except ModelNotFoundError as exc:
                raise FileNotFoundError(str(exc)) from exc

    if name and alias:
        _require_catalog_enabled(for_alias=True)
        with get_session() as session:
            try:
                return get_model_by_name_alias(session, name, alias)
            except ModelNotFoundError as exc:
                raise FileNotFoundError(str(exc)) from exc

    if name_only and name:
        if not database_catalog_enabled():
            return None
        with get_session() as session:
            try:
                return get_latest_model_by_name(session, name)
            except ModelNotFoundError:
                return None

    return None


def _checkpoint_from_catalog_row(
    row,
    *,
    weights_path: str | None,
    download_dir: str | Path,
    settings: MlflowSettings | None,
) -> ResolvedCheckpoint:
    concrete = _catalog_row_to_concrete_uri(row)
    model_uri, name, version, source_run_id = _lineage_from_concrete_uri(
        concrete, settings=settings
    )
    registered_name = name or row.name
    version = version or (
        str(row.registry_version) if row.registry_version is not None else None
    )
    model_id = str(row.id)

    if weights_path:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"model.weights_path not found: {path}")
        return ResolvedCheckpoint(
            weights_path=str(path.resolve()),
            source="weights_path",
            model_uri=model_uri,
            source_run_id=source_run_id,
            registered_name=registered_name,
            version=version,
            model_id=model_id,
        )

    artifact = Path(row.artifact_uri)
    if artifact.is_file():
        return ResolvedCheckpoint(
            weights_path=str(artifact.resolve()),
            source="catalog",
            model_uri=model_uri,
            source_run_id=source_run_id,
            registered_name=registered_name,
            version=version,
            model_id=model_id,
        )

    if model_uri:
        dst = Path(download_dir)
        dst.mkdir(parents=True, exist_ok=True)
        local = download_model_artifacts(model_uri, dst_path=dst, settings=settings)
        ckpt = find_checkpoint_file(local)
        return ResolvedCheckpoint(
            weights_path=str(ckpt.resolve()),
            source="mlflow",
            model_uri=model_uri,
            source_run_id=source_run_id,
            registered_name=registered_name,
            version=version,
            model_id=model_id,
        )

    raise FileNotFoundError(
        f"Catalog model id={model_id} has no on-disk artifact "
        f"({row.artifact_uri!r}) and no concrete MLflow version to download"
    )


def _concrete_version_uri(
    *,
    mlflow_model_uri: str | None,
    mlflow_model_name: str | None,
    mlflow_model_version: str | int | None,
    settings: MlflowSettings | None,
) -> str:
    """Resolve a concrete ``models:/name/<version>`` (no aliases)."""
    if mlflow_model_uri:
        name, version, alias = parse_models_uri(mlflow_model_uri)
        if alias is not None:
            raise ValueError(
                f"Alias URI {mlflow_model_uri!r} must be resolved via the "
                "Postgres catalog (pass mlflow_model_name + mlflow_model_alias "
                "or model_id)."
            )
        return resolve_checkpoint_uri(name, version=version, settings=settings)
    if mlflow_model_name:
        return resolve_checkpoint_uri(
            mlflow_model_name,
            version=mlflow_model_version,
            settings=settings,
        )
    raise ValueError(
        "Optimize requires model.mlflow_model_uri, model.mlflow_model_name, "
        "or model.model_id (or CLI --model-uri)"
    )


def model_uris_match(
    left: str,
    right: str,
    *,
    settings: MlflowSettings | None = None,
) -> bool:
    """True when two model identities refer to the same artifact.

    Exact string equality covers ``pretrained:`` / ``weights:`` tags and
    identical ``models:/`` / ``catalog:`` URIs. Alias URIs are resolved via
    the Postgres catalog to concrete versions.
    """
    a = left.strip()
    b = right.strip()
    if a == b:
        return True

    def _to_concrete(uri: str) -> str | None:
        catalog = parse_catalog_uri(uri)
        if catalog is not None:
            name, alias = catalog
            try:
                with get_session() as session:
                    row = get_model_by_name_alias(session, name, alias)
                return _catalog_row_to_concrete_uri(row)
            except Exception:
                return None
        if not uri.startswith("models:/"):
            return None
        try:
            name, version, alias = parse_models_uri(uri)
        except ValueError:
            return None
        if version is not None:
            return f"models:/{name}/{version}"
        if alias is not None:
            try:
                _require_catalog_enabled(for_alias=True)
                with get_session() as session:
                    row = get_model_by_name_alias(session, name, alias)
                return _catalog_row_to_concrete_uri(row)
            except Exception:
                return None
        return None

    concrete_a = _to_concrete(a)
    concrete_b = _to_concrete(b)
    if concrete_a and concrete_b:
        return concrete_a == concrete_b
    return False


def resolve_optimize_checkpoint(
    *,
    weights_path: str | None,
    download_dir: str | Path,
    mlflow_model_uri: str | None = None,
    mlflow_model_name: str | None = None,
    mlflow_model_version: str | int | None = None,
    mlflow_model_alias: str | None = None,
    model_id: str | None = None,
    settings: MlflowSettings | None = None,
) -> ResolvedCheckpoint:
    """Resolve checkpoint path for optimize / validate / A/B / regression / drift.

    Order:
    1. ``model_id`` → Postgres catalog row
    2. ``(name, alias)`` or ``models:/name/alias`` → Postgres catalog
    3. Explicit ``weights_path`` with concrete version lineage when possible
    4. Concrete ``models:/name/<version>`` / name+version → MLflow download
    5. Name-only → latest catalog row when DB enabled, else MLflow latest version

    Raises:
        ValueError: When no model identity is provided.
        FileNotFoundError: When weights / catalog row are missing.
        RuntimeError: Alias resolve with catalog disabled.
    """
    name: str | None = mlflow_model_name
    version: str | int | None = mlflow_model_version
    alias: str | None = mlflow_model_alias

    if mlflow_model_uri:
        catalog = parse_catalog_uri(mlflow_model_uri)
        if catalog is not None:
            name, alias = catalog
            mlflow_model_uri = None
        else:
            parsed_name, parsed_version, parsed_alias = parse_models_uri(
                mlflow_model_uri
            )
            if parsed_alias is not None:
                name = parsed_name
                alias = parsed_alias
                mlflow_model_uri = None
            else:
                name = parsed_name
                version = parsed_version

    # Catalog paths: model_id, alias pin, or name-only with DB enabled.
    name_only = bool(
        name
        and version is None
        and alias is None
        and not mlflow_model_uri
        and not model_id
    )
    if model_id or alias or name_only:
        row = _resolve_catalog_row(
            model_id=model_id,
            name=name,
            alias=alias,
            name_only=name_only,
        )
        if row is not None:
            return _checkpoint_from_catalog_row(
                row,
                weights_path=weights_path,
                download_dir=download_dir,
                settings=settings,
            )
        if alias or model_id:
            # _resolve_catalog_row raises when missing; defensive fallback.
            raise FileNotFoundError(
                f"Catalog model not found (model_id={model_id!r} "
                f"name={name!r} alias={alias!r})"
            )

    if not (mlflow_model_uri or name or weights_path):
        raise ValueError(
            "Optimize requires model.model_id, model.mlflow_model_uri, "
            "model.mlflow_model_name, or model.weights_path "
            "(or CLI --model-uri)"
        )

    # Concrete version / name-only without catalog → MLflow version store.
    model_uri = _concrete_version_uri(
        mlflow_model_uri=mlflow_model_uri,
        mlflow_model_name=name,
        mlflow_model_version=version,
        settings=settings,
    )
    model_uri, reg_name, reg_version, source_run_id = _lineage_from_concrete_uri(
        model_uri, settings=settings
    )

    if weights_path:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"model.weights_path not found: {path}")
        return ResolvedCheckpoint(
            weights_path=str(path.resolve()),
            source="weights_path",
            model_uri=model_uri,
            source_run_id=source_run_id,
            registered_name=reg_name,
            version=reg_version,
        )

    dst = Path(download_dir)
    dst.mkdir(parents=True, exist_ok=True)
    local = download_model_artifacts(model_uri, dst_path=dst, settings=settings)
    ckpt = find_checkpoint_file(local)
    return ResolvedCheckpoint(
        weights_path=str(ckpt.resolve()),
        source="mlflow",
        model_uri=model_uri,
        source_run_id=source_run_id,
        registered_name=reg_name,
        version=reg_version,
    )
