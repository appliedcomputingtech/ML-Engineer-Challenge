"""Aggregate per-export metrics into a cross-model benchmarks report."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from models.optimization.formats import write_json

_METRIC_KEYS = ("size_mb", "latency_ms_cpu", "latency_ms_gpu")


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


def discover_export_dirs(artifacts_root: Path) -> list[Path]:
    """Find export directories that contain ``export_metrics.json``."""
    root = Path(artifacts_root)
    if not root.exists():
        return []
    paths = sorted(
        {
            path.parent
            for path in root.rglob("export_metrics.json")
            if path.is_file() and path.parent.name == "export"
        },
        key=lambda p: str(p),
    )
    return paths


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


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


def load_run(export_dir: Path) -> list[BenchmarkRow]:
    """Load metrics (+ optional manifest metadata) for one export directory."""
    export_dir = Path(export_dir)
    metrics_path = export_dir / "export_metrics.json"
    if not metrics_path.exists():
        return []

    try:
        metrics = _load_json(metrics_path)
    except json.JSONDecodeError:
        # One corrupt metrics file should not abort the whole report.
        return []
    if not isinstance(metrics, dict):
        return []
    files = metrics.get("files") or {}
    if not isinstance(files, dict):
        files = {}

    manifest: dict[str, Any] = {}
    manifest_path = export_dir / "manifest.json"
    if manifest_path.exists():
        try:
            loaded = _load_json(manifest_path)
            if isinstance(loaded, dict):
                manifest = loaded
        except json.JSONDecodeError:
            manifest = {}

    experiment = str(
        manifest.get("experiment") or export_dir.parent.name or export_dir.name
    )
    model_type = str(manifest.get("model_type") or "")
    variant = str(manifest.get("variant") or "")
    image_size = _optional_int(manifest.get("image_size"))
    batch_size = _optional_int(manifest.get("batch_size"))

    rows: list[BenchmarkRow] = []
    for artifact, entry in sorted(files.items(), key=lambda item: item[0]):
        if not isinstance(entry, dict):
            entry = {}
        rows.append(
            BenchmarkRow(
                experiment=experiment,
                model_type=model_type,
                variant=variant,
                artifact=str(artifact),
                export_dir=str(export_dir),
                image_size=image_size,
                batch_size=batch_size,
                size_mb=_optional_float(entry.get("size_mb")),
                latency_ms_cpu=_optional_float(entry.get("latency_ms_cpu")),
                latency_ms_gpu=_optional_float(entry.get("latency_ms_gpu")),
                latency_error=(
                    str(entry["latency_error"])
                    if entry.get("latency_error") is not None
                    else None
                ),
            )
        )
    return rows


def collect_rows(artifacts_root: Path) -> list[BenchmarkRow]:
    """Discover all export runs under ``artifacts_root`` and flatten rows."""
    rows: list[BenchmarkRow] = []
    for export_dir in discover_export_dirs(artifacts_root):
        rows.extend(load_run(export_dir))
    rows.sort(key=lambda row: (row.experiment, row.artifact))
    return rows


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
                "No `export_metrics.json` files were found under the artifacts root.",
                "",
                "Run `make optimize CONFIG=configs/optimize/<model>.yml` first.",
                "",
            ]
        )
        return "\n".join(lines)

    header = (
        "| experiment | model | variant | artifact | image_size | "
        "batch | size_mb | latency_ms_cpu | latency_ms_gpu |"
    )
    lines.extend(
        [
            header,
            "|---|---|---|---|---:|---:|---:|---:|---:|",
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
                ]
            )
            + " |"
        )
    lines.append("")

    # Highlight fastest GPU / CPU and smallest artifact when values exist.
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
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def build_summary(
    rows: list[BenchmarkRow],
    *,
    artifacts_root: Path,
    export_dirs: list[Path],
) -> dict[str, Any]:
    """Build the machine-readable summary payload."""
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "artifacts_root": str(artifacts_root),
        "export_runs": len(export_dirs),
        "rows": [asdict(row) for row in rows],
        "metric_keys": list(_METRIC_KEYS),
    }


def write_benchmark_report(
    *,
    artifacts_root: Path | str = "models/artifacts",
    output_dir: Path | str = "benchmarks",
) -> dict[str, Any]:
    """Scan artifacts, write ``benchmarks/`` reports, and return a summary.

    Outputs:
        - ``summary.json``
        - ``comparison.md``
        - ``comparison.csv``
    """
    artifacts_root = Path(artifacts_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    export_dirs = discover_export_dirs(artifacts_root)
    rows = collect_rows(artifacts_root)
    summary = build_summary(
        rows, artifacts_root=artifacts_root, export_dirs=export_dirs
    )

    summary_path = output_dir / "summary.json"
    markdown_path = output_dir / "comparison.md"
    csv_path = output_dir / "comparison.csv"

    write_json(summary_path, summary)
    markdown_path.write_text(render_markdown(rows))
    write_csv(csv_path, rows)

    return {
        "artifacts_root": str(artifacts_root),
        "output_dir": str(output_dir),
        "export_runs": len(export_dirs),
        "rows": len(rows),
        "summary": str(summary_path),
        "comparison_md": str(markdown_path),
        "comparison_csv": str(csv_path),
    }
