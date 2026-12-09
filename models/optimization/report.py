"""Aggregate MLflow optimize metrics into a cross-model benchmarks report."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.mlflow_tracking.lineage import STAGE_OPTIMIZE
from models.mlflow_tracking.search import RunSummary, search_runs_by_stage
from models.mlflow_tracking.settings import MlflowSettings
from models.optimization.formats import write_json

_METRIC_KEYS = ("size_mb", "latency_ms_cpu", "latency_ms_gpu")
_METRIC_SUFFIXES = tuple(f"__{key}" for key in _METRIC_KEYS)


@dataclass(frozen=True)
class BenchmarkRow:
    """One artifact row in the aggregated report."""

    experiment: str
    model_type: str
    variant: str
    artifact: str
    export_dir: str
    image_size: int | None
    batch_size: int | None
    size_mb: float | None
    latency_ms_cpu: float | None
    latency_ms_gpu: float | None
    latency_error: str | None = None
    run_id: str | None = None
    model_uri: str | None = None
    source: str = "mlflow"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def metric_stem_to_artifact(stem: str) -> str:
    """Invert ``filename.replace('.', '_')`` used when logging export metrics."""
    if stem.endswith("_onnx"):
        return f"{stem[: -len('_onnx')]}.onnx"
    if stem.endswith("_engine"):
        return f"{stem[: -len('_engine')]}.engine"
    return stem


def _artifacts_from_flat_metrics(
    metrics: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Group ``model_onnx__size_mb``-style metrics back into per-file dicts."""
    files: dict[str, dict[str, float]] = {}
    for key, value in metrics.items():
        matched_suffix = next(
            (suffix for suffix in _METRIC_SUFFIXES if key.endswith(suffix)),
            None,
        )
        if matched_suffix is None:
            continue
        stem = key[: -len(matched_suffix)]
        metric_name = matched_suffix[2:]  # strip leading __
        artifact = metric_stem_to_artifact(stem)
        files.setdefault(artifact, {})[metric_name] = float(value)
    return files


def rows_from_optimize_run(run: RunSummary) -> list[BenchmarkRow]:
    """Build benchmark rows from one MLflow optimize ``RunSummary``."""
    files = _artifacts_from_flat_metrics(run.metrics)
    if not files:
        return []

    params = run.params
    tags = run.tags
    experiment = (
        params.get("experiment")
        or (run.run_name or "").removesuffix("_optimize")
        or run.run_id
    )
    export_dir = params.get("export_dir") or ""
    if export_dir:
        try:
            export_dir = str(Path(export_dir).resolve())
        except OSError:
            pass

    # Prefer architecture (efficientnet/resnet/yolo) over lineage model_type
    # (classification/object_detection) for the comparison "model" column.
    model_type = tags.get("architecture") or params.get("architecture") or ""
    variant = tags.get("variant") or params.get("variant") or ""
    model_uri = (
        tags.get("candidate_model_uri") or params.get("mlflow_model_uri") or None
    )
    if model_uri == "":
        model_uri = None

    rows: list[BenchmarkRow] = []
    for artifact, entry in sorted(files.items(), key=lambda item: item[0]):
        stem = artifact.replace(".", "_")
        latency_error = params.get(f"{stem}__latency_error") or None
        rows.append(
            BenchmarkRow(
                experiment=str(experiment),
                model_type=str(model_type),
                variant=str(variant),
                artifact=artifact,
                export_dir=export_dir,
                image_size=_optional_int(params.get("image_size")),
                batch_size=_optional_int(params.get("batch_size")),
                size_mb=_optional_float(entry.get("size_mb")),
                latency_ms_cpu=_optional_float(entry.get("latency_ms_cpu")),
                latency_ms_gpu=_optional_float(entry.get("latency_ms_gpu")),
                latency_error=latency_error,
                run_id=run.run_id,
                model_uri=model_uri,
                source="mlflow",
            )
        )
    return rows


def _row_key(row: BenchmarkRow) -> str:
    if row.export_dir:
        return f"export:{row.export_dir}::{row.artifact}"
    return f"experiment:{row.experiment}::{row.artifact}"


def collect_mlflow_optimize_rows(
    *,
    settings: MlflowSettings | None = None,
) -> list[BenchmarkRow]:
    """Load optimize-stage runs from MLflow; newest run wins per key."""
    # search_runs_by_stage returns newest-first; first write keeps the latest.
    by_key: dict[str, BenchmarkRow] = {}
    for run in search_runs_by_stage(STAGE_OPTIMIZE, settings=settings):
        for row in rows_from_optimize_run(run):
            key = _row_key(row)
            if key not in by_key:
                by_key[key] = row
    rows = list(by_key.values())
    rows.sort(key=lambda row: (row.experiment, row.artifact, row.export_dir))
    return rows


def collect_rows(
    *,
    settings: MlflowSettings | None = None,
) -> list[BenchmarkRow]:
    """Collect benchmark rows from MLflow optimize runs only."""
    try:
        return collect_mlflow_optimize_rows(settings=settings)
    except Exception:  # noqa: BLE001 — empty report is better than a crash
        return []


def _fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def render_markdown(rows: list[BenchmarkRow]) -> str:
    """Render a Markdown comparison table from aggregated rows."""
    lines = [
        "# Optimization benchmark comparison",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]
    if not rows:
        lines.extend(
            [
                "No export metrics were found in MLflow optimize runs.",
                "",
                "Run `make optimize CONFIG=configs/optimize/<model>.yml` first.",
                "",
            ]
        )
        return "\n".join(lines)

    header = (
        "| experiment | model | variant | artifact | image_size | batch | "
        "size_mb | latency_ms_cpu | latency_ms_gpu | run_id | model_uri |"
    )
    lines.extend(
        [
            header,
            "|---|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.experiment,
                    row.model_type or "n/a",
                    row.variant or "n/a",
                    row.artifact,
                    str(row.image_size) if row.image_size is not None else "n/a",
                    str(row.batch_size) if row.batch_size is not None else "n/a",
                    _fmt_num(row.size_mb),
                    _fmt_num(row.latency_ms_cpu),
                    _fmt_num(row.latency_ms_gpu),
                    row.run_id or "n/a",
                    row.model_uri or "n/a",
                ]
            )
            + " |"
        )
    lines.append("")

    with_gpu = [row for row in rows if row.latency_ms_gpu is not None]
    with_cpu = [row for row in rows if row.latency_ms_cpu is not None]
    with_size = [row for row in rows if row.size_mb is not None]
    lines.append("## Highlights")
    lines.append("")
    if with_gpu:
        best = min(with_gpu, key=lambda row: row.latency_ms_gpu or float("inf"))
        lines.append(
            f"- Fastest GPU: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(best.latency_ms_gpu)} ms)"
        )
    if with_cpu:
        best = min(with_cpu, key=lambda row: row.latency_ms_cpu or float("inf"))
        lines.append(
            f"- Fastest CPU: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(best.latency_ms_cpu)} ms)"
        )
    if with_size:
        best = min(with_size, key=lambda row: row.size_mb or float("inf"))
        lines.append(
            f"- Smallest artifact: `{best.experiment}` / `{best.artifact}` "
            f"({_fmt_num(best.size_mb)} MB)"
        )
    if not (with_gpu or with_cpu or with_size):
        lines.append("- No numeric metrics available yet.")
    lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, rows: list[BenchmarkRow]) -> None:
    """Write rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment",
        "model_type",
        "variant",
        "artifact",
        "export_dir",
        "image_size",
        "batch_size",
        "size_mb",
        "latency_ms_cpu",
        "latency_ms_gpu",
        "latency_error",
        "run_id",
        "model_uri",
        "source",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def build_summary(
    rows: list[BenchmarkRow],
    *,
    mlflow_runs: int,
) -> dict[str, Any]:
    """Build the machine-readable summary payload."""
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mlflow_optimize_runs": mlflow_runs,
        "rows": [asdict(row) for row in rows],
        "metric_keys": list(_METRIC_KEYS),
    }


def write_benchmark_report(
    *,
    output_dir: Path | str = "benchmarks",
    settings: MlflowSettings | None = None,
) -> dict[str, Any]:
    """Load MLflow optimize runs and write ``benchmarks/`` reports.

    Outputs:
        - ``summary.json``
        - ``comparison.md``
        - ``comparison.csv``
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mlflow_run_count = 0
    try:
        mlflow_run_count = len(search_runs_by_stage(STAGE_OPTIMIZE, settings=settings))
    except Exception:  # noqa: BLE001 — report still writes empty outputs
        mlflow_run_count = 0

    rows = collect_rows(settings=settings)
    summary = build_summary(rows, mlflow_runs=mlflow_run_count)

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "comparison.md"
    csv_path = output_dir / "comparison.csv"

    write_json(summary_path, summary)
    markdown_path.write_text(render_markdown(rows))
    write_csv(csv_path, rows)

    return {
        "output_dir": str(output_dir),
        "mlflow_optimize_runs": mlflow_run_count,
        "rows": len(rows),
        "summary": str(summary_path),
        "comparison_md": str(markdown_path),
        "comparison_csv": str(csv_path),
    }
