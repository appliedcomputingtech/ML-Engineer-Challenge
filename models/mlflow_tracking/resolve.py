"""Resolve optimize/validate checkpoints from paths or the MLflow registry."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from models.mlflow_tracking.client import configure_mlflow, get_client
from models.mlflow_tracking.registry import (
    download_model_artifacts,
    find_checkpoint_file,
    resolve_checkpoint_uri,
)
from models.mlflow_tracking.settings import MlflowSettings

_MODELS_URI_RE = re.compile(
    r"^models:/([^/]+)/(?:([0-9]+)|(production_ready|challenger))$"
)


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """Result of resolving a checkpoint for optimize/validate."""

    weights_path: str
    source: str  # weights_path | mlflow
    model_uri: str | None = None
    source_run_id: str | None = None
    registered_name: str | None = None
    version: str | None = None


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


def model_uris_match(
    left: str,
    right: str,
    *,
    settings: MlflowSettings | None = None,
) -> bool:
    """True when two model identities refer to the same artifact.

    Exact string equality covers ``pretrained:`` / ``weights:`` tags and
    identical ``models:/`` URIs. Alias URIs (``models:/name/production_ready``)
    are resolved to concrete versions so they match validate tags that log
    ``models:/name/<ver>``.
    """
    a = left.strip()
    b = right.strip()
    if a == b:
        return True
    if not (a.startswith("models:/") and b.startswith("models:/")):
        return False
    try:
        name_a, ver_a, alias_a = parse_models_uri(a)
        name_b, ver_b, alias_b = parse_models_uri(b)
    except ValueError:
        return False
    if name_a != name_b:
        return False
    if ver_a is not None and ver_b is not None:
        return str(ver_a) == str(ver_b)
    try:
        concrete_a = resolve_checkpoint_uri(
            name_a, version=ver_a, alias=alias_a, settings=settings
        )
        concrete_b = resolve_checkpoint_uri(
            name_b, version=ver_b, alias=alias_b, settings=settings
        )
    except Exception:
        return False
    return concrete_a == concrete_b


def _concrete_model_uri(
    *,
    mlflow_model_uri: str | None,
    mlflow_model_name: str | None,
    mlflow_model_version: str | int | None,
    mlflow_model_alias: str | None,
    settings: MlflowSettings | None,
) -> str:
    """Return a concrete ``models:/name/<version>`` URI."""
    if mlflow_model_uri:
        name, version, alias = parse_models_uri(mlflow_model_uri)
        return resolve_checkpoint_uri(
            name,
            version=version,
            alias=alias,
            settings=settings,
        )
    if mlflow_model_name:
        return resolve_checkpoint_uri(
            mlflow_model_name,
            version=mlflow_model_version,
            alias=mlflow_model_alias,
            settings=settings,
        )
    raise ValueError(
        "Optimize requires model.mlflow_model_uri or model.mlflow_model_name "
        "(or CLI --model-uri)"
    )


def _registry_lineage(
    *,
    mlflow_model_uri: str | None,
    mlflow_model_name: str | None,
    mlflow_model_version: str | int | None,
    mlflow_model_alias: str | None,
    settings: MlflowSettings | None,
) -> tuple[str, str, str, str]:
    """Resolve concrete URI + registry metadata for lineage tags.

    Returns:
        ``(model_uri, registered_name, version, source_run_id)``.
    """
    cfg = configure_mlflow(settings)
    model_uri = _concrete_model_uri(
        mlflow_model_uri=mlflow_model_uri,
        mlflow_model_name=mlflow_model_name,
        mlflow_model_version=mlflow_model_version,
        mlflow_model_alias=mlflow_model_alias,
        settings=cfg,
    )
    name, version, _alias = parse_models_uri(model_uri)
    mv = get_client(cfg).get_model_version(name, str(version))
    return model_uri, name, str(version), mv.run_id


def resolve_optimize_checkpoint(
    *,
    weights_path: str | None,
    download_dir: str | Path,
    mlflow_model_uri: str | None = None,
    mlflow_model_name: str | None = None,
    mlflow_model_version: str | int | None = None,
    mlflow_model_alias: str | None = None,
    settings: MlflowSettings | None = None,
) -> ResolvedCheckpoint:
    """Resolve checkpoint path for optimize.

    Order:
    1. Explicit ``weights_path`` (local override). MLflow identity is still
       resolved for lineage (``model_uri`` / ``source_run_id``).
    2. Download from ``mlflow_model_uri`` / ``mlflow_model_name`` (+ version/alias)

    Raises:
        ValueError: When no MLflow identity is provided.
        FileNotFoundError: When ``weights_path`` is set but missing.
    """
    if not (mlflow_model_uri or mlflow_model_name):
        raise ValueError(
            "Optimize requires model.mlflow_model_uri or model.mlflow_model_name "
            "(or CLI --model-uri); pretrained / <output_dir>/best.pt fallbacks "
            "are not supported"
        )

    model_uri, name, version, source_run_id = _registry_lineage(
        mlflow_model_uri=mlflow_model_uri,
        mlflow_model_name=mlflow_model_name,
        mlflow_model_version=mlflow_model_version,
        mlflow_model_alias=mlflow_model_alias,
        settings=settings,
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
            registered_name=name,
            version=version,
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
        registered_name=name,
        version=version,
    )
