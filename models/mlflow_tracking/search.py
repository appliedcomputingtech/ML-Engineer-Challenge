"""Search helpers for MLflow runs (used by benchmarks and later jobs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from models.mlflow_tracking.client import configure_mlflow, get_client
from models.mlflow_tracking.lineage import validate_stage
from models.mlflow_tracking.settings import MlflowSettings


@dataclass(frozen=True)
class RunSummary:
    """Lightweight view of one MLflow run for report / lineage consumers."""

    run_id: str
    experiment_id: str
    run_name: str | None
    status: str
    tags: dict[str, str]
    params: dict[str, str]
    metrics: dict[str, float]


def _as_str_map(raw: dict[str, Any] | None) -> dict[str, str]:
    if not raw:
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def _as_float_map(raw: dict[str, Any] | None) -> dict[str, float]:
    if not raw:
        return {}
    out: dict[str, float] = {}
    for key, value in raw.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


def search_runs_by_stage(
    stage: str,
    *,
    settings: MlflowSettings | None = None,
    max_results: int = 1000,
) -> list[RunSummary]:
    """Return runs tagged ``stage=<stage>`` in the configured experiment.

    Args:
        stage: Pipeline stage tag value (``train``, ``optimize``, …).
        settings: Optional MLflow settings override.
        max_results: Cap on returned runs (newest first).

    Returns:
        Matching runs as ``RunSummary`` rows (empty if the experiment is missing).
    """
    validate_stage(stage)
    cfg = configure_mlflow(settings)
    client = get_client(cfg)
    experiment = client.get_experiment_by_name(cfg.experiment_name)
    if experiment is None:
        return []

    # Filter uses MLflow search syntax; stage values are validated constants.
    filter_string = f"tags.stage = '{stage}'"
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=filter_string,
        max_results=max_results,
        order_by=["attributes.start_time DESC"],
    )
    summaries: list[RunSummary] = []
    for run in runs:
        info = run.info
        data = run.data
        summaries.append(
            RunSummary(
                run_id=info.run_id,
                experiment_id=info.experiment_id,
                run_name=info.run_name,
                status=str(info.status),
                tags=_as_str_map(dict(data.tags) if data.tags else {}),
                params=_as_str_map(dict(data.params) if data.params else {}),
                metrics=_as_float_map(dict(data.metrics) if data.metrics else {}),
            )
        )
    return summaries
