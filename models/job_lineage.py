"""Snapshot later-job configs and catalog produced artifacts."""

from __future__ import annotations

import logging
import shutil
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from models.db.catalog_models import database_catalog_enabled
from models.db.hashing import hash_local_path
from models.db.repositories.files import store_file
from models.db.repositories.job_runs import (
    create_job_run,
    mark_job_run_failed,
    mark_job_run_succeeded,
    update_job_run_resolved,
)
from models.db.session import get_session
from models.db.tables.job_runs import JOB_RUN_STAGES, JobRun
from models.training.git_state import GitState, inspect_git

logger = logging.getLogger(__name__)

SUBMITTED_CONFIG_NAME = "submitted_config.yml"
RESOLVED_CONFIG_NAME = "resolved_config.yml"

_EXPORT_SUFFIXES = {".onnx", ".engine", ".trt"}
_REPORT_SUFFIXES = {".json", ".md", ".csv", ".npy", ".npz"}
_WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt"}
_REPORT_NAMES = {
    "manifest.json",
    "export_metrics.json",
    "validation_metrics.json",
    "ab_metrics.json",
    "drift_metrics.json",
    "regression_metrics.json",
}
_SKIP_DIR_NAMES = {"__pycache__", ".git"}


@dataclass
class JobRunHandle:
    """In-memory handle for one later-job lineage session."""

    stage: str
    output_dir: Path
    git: GitState
    reproducible: bool
    run: JobRun | None = None
    resolved: dict[str, Any] = field(default_factory=dict)
    artifact_roots: list[Path] = field(default_factory=list)
    extra_files: list[Path] = field(default_factory=list)
    cataloged: bool = False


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
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a loaded job config plus git identity."""
    payload = _jsonable(config)
    if isinstance(payload, dict):
        payload.pop("source_path", None)
        payload["git_sha"] = git.sha
        payload["git_dirty"] = git.dirty
        payload["reproducible"] = reproducible
        if extra:
            payload.update(_jsonable(extra))
    return payload if isinstance(payload, dict) else {"config": payload}


def infer_job_stage(config: Any) -> str:
    """Return the catalog stage name for a loaded later-job config."""
    name = type(config).__name__
    if name.endswith("OptimizeConfig"):
        return "optimize"
    if name.endswith("ValidateConfig"):
        return "validate"
    if name == "ABTestConfig":
        return "ab_test"
    if name == "DriftConfig":
        return "drift"
    if name == "RegressionConfig":
        return "regression"
    raise ValueError(f"Cannot infer job stage from {name}")


def _dataset_spec(config: Any) -> Any | None:
    calibration = getattr(config, "calibration", None)
    if calibration is not None:
        dataset = getattr(calibration, "dataset", None)
        if dataset is not None:
            return dataset
    eval_cfg = getattr(config, "eval", None)
    if eval_cfg is not None:
        dataset = getattr(eval_cfg, "dataset", None)
        if dataset is not None:
            return dataset
    current = getattr(config, "current", None)
    if current is not None:
        current_eval = getattr(current, "eval", None)
        if current_eval is not None:
            return getattr(current_eval, "dataset", None)
    reference = getattr(config, "reference", None)
    if reference is not None:
        ref_eval = getattr(reference, "eval", None)
        if ref_eval is not None:
            return getattr(ref_eval, "dataset", None)
    return None


def _recipe_path(config: Any) -> Path | None:
    for owner in (
        getattr(config, "calibration", None),
        getattr(config, "eval", None),
        getattr(getattr(config, "current", None), "eval", None),
        getattr(getattr(config, "reference", None), "eval", None),
    ):
        if owner is None:
            continue
        recipe = getattr(owner, "transforms_recipe", None)
        if recipe:
            path = Path(str(recipe))
            if path.is_file():
                return path
    return None


def _data_yaml_path(config: Any) -> Path | None:
    calibration = getattr(config, "calibration", None)
    if calibration is not None:
        yaml_path = getattr(calibration, "yolo_data_yaml", None)
        if yaml_path:
            path = Path(str(yaml_path))
            return path if path.is_file() else None
    eval_cfg = getattr(config, "eval", None)
    if eval_cfg is not None:
        yaml_path = getattr(eval_cfg, "yolo_data_yaml", None)
        if yaml_path:
            path = Path(str(yaml_path))
            return path if path.is_file() else None
    return None


def _dataset_hash(dataset: Any | None) -> tuple[str | None, str | None]:
    if dataset is None:
        return None, None
    dataset_id = getattr(dataset, "dataset_id", None)
    root = getattr(dataset, "root", None)
    if not root:
        return (str(dataset_id) if dataset_id else None), None
    path = Path(str(root))
    if not path.exists():
        return (str(dataset_id) if dataset_id else None), None
    return (str(dataset_id) if dataset_id else None), hash_local_path(path).sha256


def _store_existing(
    session, path: Path | None, kind: str
) -> tuple[uuid.UUID | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    stored = store_file(session, path, kind)
    return stored.id, stored.sha256


def persist_job_start(
    config: Any,
    *,
    stage: str | None = None,
    git: GitState | None = None,
    reproducible: bool | None = None,
) -> JobRunHandle:
    """Snapshot submitted/resolved YAML and insert a running job row."""
    git_state = git if git is not None else inspect_git()
    is_reproducible = (
        bool(reproducible)
        if reproducible is not None
        else (not git_state.dirty) and git_state.sha is not None
    )
    experiment = getattr(config, "experiment", None)
    output_dir = Path(str(getattr(experiment, "output_dir", "") or "."))
    job_stage = stage or infer_job_stage(config)
    if job_stage not in JOB_RUN_STAGES:
        raise ValueError(f"Unsupported job stage {job_stage!r}")
    handle = JobRunHandle(
        stage=job_stage,
        output_dir=output_dir,
        git=git_state,
        reproducible=is_reproducible,
        artifact_roots=[output_dir],
    )
    if not getattr(experiment, "output_dir", None):
        return handle
    resolved = dump_resolved_job_config(
        config, git=git_state, reproducible=is_reproducible
    )
    handle.resolved = resolved
    snapshot_job_config(
        source_path=getattr(config, "source_path", None),
        output_dir=output_dir,
        resolved=resolved,
    )
    if not database_catalog_enabled():
        return handle
    submitted = output_dir / SUBMITTED_CONFIG_NAME
    resolved_path = output_dir / RESOLVED_CONFIG_NAME
    dataset_id, dataset_hash = _dataset_hash(_dataset_spec(config))
    recipe_path = _recipe_path(config)
    data_yaml = _data_yaml_path(config)
    with get_session() as session:
        if submitted.is_file():
            config_file = store_file(session, submitted, "job_config")
        else:
            config_file = store_file(session, resolved_path, "resolved_config")
        resolved_file = store_file(session, resolved_path, "resolved_config")
        recipe_file_id, recipe_hash = _store_existing(session, recipe_path, "recipe")
        data_yaml_file_id, data_yaml_hash = _store_existing(
            session, data_yaml, "resolved_config"
        )
        handle.run = create_job_run(
            session,
            stage=job_stage,
            config_file_id=config_file.id,
            config_hash=config_file.sha256,
            resolved_config=resolved,
            resolved_config_file_id=resolved_file.id,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            recipe_file_id=recipe_file_id,
            recipe_hash=recipe_hash,
            data_yaml_file_id=data_yaml_file_id,
            data_yaml_hash=data_yaml_hash,
            git_sha=git_state.sha,
            git_dirty=git_state.dirty,
            reproducible=is_reproducible,
        )
    return handle


def persist_job_resolved(
    handle: JobRunHandle,
    config: Any,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Rewrite ``resolved_config.yml`` after checkpoint resolution."""
    resolved = dump_resolved_job_config(
        config,
        git=handle.git,
        reproducible=handle.reproducible,
        extra=extra,
    )
    handle.resolved = resolved
    resolved_path = handle.output_dir / RESOLVED_CONFIG_NAME
    handle.output_dir.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(yaml.safe_dump(resolved, sort_keys=False))
    if handle.run is None or not database_catalog_enabled():
        return
    with get_session() as session:
        stored = store_file(session, resolved_path, "resolved_config")
        handle.run = update_job_run_resolved(
            session,
            handle.run.id,
            resolved_config=resolved,
            resolved_config_file_id=stored.id,
        )


def persist_job_end(
    output_dir: str | Path | None,
    *,
    handle: JobRunHandle | None = None,
    summary: dict[str, Any] | None = None,
    error: BaseException | str | None = None,
    artifact_roots: list[str | Path] | None = None,
    extra_files: list[str | Path] | None = None,
) -> None:
    """Catalog produced artifacts and finish the job-run row."""
    if handle is None:
        if output_dir is None:
            return
        catalog_job_artifacts(output_dir)
        return
    if artifact_roots:
        handle.artifact_roots = [Path(root) for root in artifact_roots]
    if extra_files:
        handle.extra_files.extend(Path(path) for path in extra_files)
    artifact_hashes = _catalog_handle_artifacts(handle)
    if handle.run is None or not database_catalog_enabled():
        return
    metrics = None
    mlflow_run_id = None
    model_id = None
    if isinstance(summary, dict):
        metrics = {
            key: summary[key]
            for key in (
                "metrics",
                "validation_passed",
                "challenger_wins",
                "drift_detected",
                "regression_passed",
            )
            if key in summary
        } or None
        mlflow_run_id = summary.get("mlflow_run_id")
        model_id = summary.get("model_id")
    try:
        with get_session() as session:
            if error is None:
                handle.run = mark_job_run_succeeded(
                    session,
                    handle.run.id,
                    metrics=metrics,
                    mlflow_run_id=str(mlflow_run_id) if mlflow_run_id else None,
                    model_id=model_id,
                    artifact_hashes=artifact_hashes,
                    resolved_config=handle.resolved or None,
                )
            else:
                text = (
                    error
                    if isinstance(error, str)
                    else f"{type(error).__name__}: {error}"
                )
                handle.run = mark_job_run_failed(
                    session,
                    handle.run.id,
                    text,
                    artifact_hashes=artifact_hashes,
                    metrics=metrics,
                )
    except Exception:
        logger.exception("Failed to finish job run %s", handle.run.id)
    handle.cataloged = True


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
    if suffix in _WEIGHT_SUFFIXES:
        return "weights"
    if path.name in _REPORT_NAMES or suffix in _REPORT_SUFFIXES:
        return "report"
    if path.name in {SUBMITTED_CONFIG_NAME, RESOLVED_CONFIG_NAME}:
        return None
    return None


def _iter_artifact_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    if not root.exists():
        return []
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIR_NAMES for part in path.parts):
            continue
        files.append(path)
    return files


def catalog_job_artifacts(
    output_dir: str | Path,
    *,
    extra_files: list[str | Path] | None = None,
) -> list[str]:
    """Hash produced artifacts under ``output_dir`` into the file catalog.

    Returns:
        SHA-256 digests of cataloged files. Empty when the catalog is off.
    """
    records = catalog_job_artifact_records(output_dir, extra_files=extra_files)
    return [row["sha256"] for row in records]


def catalog_job_artifact_records(
    output_dir: str | Path,
    *,
    extra_files: list[str | Path] | None = None,
) -> list[dict[str, str]]:
    """Hash job artifacts and return catalog identity rows."""
    if not database_catalog_enabled():
        return []
    paths = _iter_artifact_files(Path(output_dir))
    for extra in extra_files or []:
        extra_path = Path(extra)
        if extra_path.is_file():
            paths.append(extra_path)
    return _store_artifact_paths(paths)


def _catalog_handle_artifacts(handle: JobRunHandle) -> list[dict[str, str]]:
    paths: list[Path] = []
    for root in handle.artifact_roots or [handle.output_dir]:
        paths.extend(_iter_artifact_files(Path(root)))
    for extra in handle.extra_files:
        if extra.is_file():
            paths.append(extra)
    return _store_artifact_paths(paths)


def _store_artifact_paths(paths: list[Path]) -> list[dict[str, str]]:
    if not database_catalog_enabled():
        return []
    records: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    with get_session() as session:
        for path in paths:
            kind = _artifact_kind(path)
            if kind is None:
                continue
            stored = store_file(session, path, kind)
            key = (kind, stored.sha256)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "kind": kind,
                    "sha256": stored.sha256,
                    "uri": stored.uri,
                    "file_id": str(stored.id),
                }
            )
    return records
