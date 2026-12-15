"""Snapshot later-job configs and catalog produced artifacts."""

from __future__ import annotations

import shutil
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from models.db.catalog_models import database_catalog_enabled
from models.db.repositories.files import store_file
from models.db.session import get_session
from models.training.git_state import GitState, inspect_git

SUBMITTED_CONFIG_NAME = "submitted_config.yml"
RESOLVED_CONFIG_NAME = "resolved_config.yml"

_EXPORT_SUFFIXES = {".onnx", ".engine", ".trt"}
_REPORT_SUFFIXES = {".json", ".md", ".csv"}
_REPORT_NAMES = {
    "manifest.json",
    "export_metrics.json",
    "validation_metrics.json",
    "ab_metrics.json",
    "drift_metrics.json",
    "regression_metrics.json",
}


def inspect_job_git(*, allow_dirty: bool) -> tuple[GitState, bool] | None:
    """Return git identity unless a dirty tree is refused.

    Args:
        allow_dirty: When False, a dirty tree or missing git yields ``None``.

    Returns:
        ``(git, reproducible)``, or ``None`` when the job must stop.
    """
    git = inspect_git()
    if git.dirty and not allow_dirty:
        return None
    reproducible = (not git.dirty) and git.sha is not None
    return git, reproducible


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def dump_resolved_job_config(
    config: Any,
    *,
    git: GitState,
    reproducible: bool,
) -> dict[str, Any]:
    """Serialize a loaded job config plus git identity."""
    payload = _jsonable(config)
    if isinstance(payload, dict):
        payload.pop("source_path", None)
        payload["git_sha"] = git.sha
        payload["git_dirty"] = git.dirty
        payload["reproducible"] = reproducible
    return payload if isinstance(payload, dict) else {"config": payload}


def persist_job_start(config: Any) -> None:
    """Snapshot submitted/resolved YAML for a loaded job config."""
    git = inspect_git()
    reproducible = (not git.dirty) and git.sha is not None
    experiment = getattr(config, "experiment", None)
    output_dir = getattr(experiment, "output_dir", None)
    if not output_dir:
        return
    snapshot_job_config(
        source_path=getattr(config, "source_path", None),
        output_dir=output_dir,
        resolved=dump_resolved_job_config(config, git=git, reproducible=reproducible),
    )


def persist_job_end(output_dir: str | Path | None) -> None:
    """Catalog produced artifacts after a job writes reports."""
    if output_dir is None:
        return
    catalog_job_artifacts(output_dir)


def snapshot_job_config(
    *,
    source_path: str | Path | None,
    output_dir: str | Path,
    resolved: dict[str, Any],
) -> None:
    """Write submitted/resolved YAML and catalog those files when enabled."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    submitted = out / SUBMITTED_CONFIG_NAME
    if source_path is not None and Path(source_path).is_file():
        shutil.copy2(source_path, submitted)
    resolved_path = out / RESOLVED_CONFIG_NAME
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False))
    if not database_catalog_enabled():
        return
    with get_session() as session:
        if submitted.is_file():
            store_file(session, submitted, "job_config")
        store_file(session, resolved_path, "resolved_config")


def _artifact_kind(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in _EXPORT_SUFFIXES:
        return "export"
    if path.name in _REPORT_NAMES or suffix in _REPORT_SUFFIXES:
        return "report"
    if path.name in {SUBMITTED_CONFIG_NAME, RESOLVED_CONFIG_NAME}:
        return None
    return None


def catalog_job_artifacts(output_dir: str | Path) -> list[str]:
    """Hash produced ONNX / engines / reports into the file catalog.

    Returns:
        SHA-256 digests of cataloged files. Empty when the catalog is off.
    """
    if not database_catalog_enabled():
        return []
    root = Path(output_dir)
    if not root.exists():
        return []
    hashes: list[str] = []
    with get_session() as session:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            kind = _artifact_kind(path)
            if kind is None:
                continue
            stored = store_file(session, path, kind)
            hashes.append(stored.sha256)
    return hashes
