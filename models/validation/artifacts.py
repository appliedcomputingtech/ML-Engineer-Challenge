"""Locate optimize-run export files for validate scoring."""

from __future__ import annotations

from pathlib import Path

from models.mlflow_tracking.lineage import STAGE_OPTIMIZE
from models.mlflow_tracking.registry import download_model_artifacts
from models.mlflow_tracking.search import RunSummary, search_runs_by_stage
from models.mlflow_tracking.settings import MlflowSettings


def find_optimize_run_for_model(
    model_uri: str,
    *,
    settings: MlflowSettings | None = None,
) -> RunSummary | None:
    """Return the newest optimize run tagged with ``candidate_model_uri``.

    Also matches ``params.mlflow_model_uri`` for older runs.
    """
    target = model_uri.strip()
    for run in search_runs_by_stage(STAGE_OPTIMIZE, settings=settings):
        cand = run.tags.get("candidate_model_uri") or run.params.get("mlflow_model_uri")
        if cand and cand.strip() == target:
            return run
    return None


def download_export_artifact(
    optimize_run_id: str,
    filename: str,
    *,
    dst_dir: Path,
    settings: MlflowSettings | None = None,
) -> Path:
    """Download ``export/<filename>`` from an optimize run into ``dst_dir``."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    local_root = download_model_artifacts(
        f"runs:/{optimize_run_id}/export",
        dst_path=dst_dir / optimize_run_id,
        settings=settings,
    )
    candidate = Path(local_root) / filename
    if not candidate.is_file():
        # Some stores flatten the artifact path.
        matches = list(Path(local_root).rglob(filename))
        if not matches:
            raise FileNotFoundError(
                f"Export artifact {filename!r} not found on optimize run "
                f"{optimize_run_id}"
            )
        candidate = matches[0]
    return candidate


def metric_from_optimize_run(
    run: RunSummary,
    *,
    stem: str,
    key: str,
) -> float | None:
    """Read ``<stem>__<key>`` (or bare ``key`` for ``model_onnx``) from run metrics."""
    flat_key = f"{stem}__{key}"
    if flat_key in run.metrics:
        return float(run.metrics[flat_key])
    if stem == "model_onnx" and key in run.metrics:
        return float(run.metrics[key])
    return None
