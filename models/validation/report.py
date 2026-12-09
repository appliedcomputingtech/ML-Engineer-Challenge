"""Write validate artifacts under the experiment output directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from models.optimization.formats import write_json


def write_validation_reports(
    output_dir: Path | str,
    *,
    summary: dict[str, Any],
    artifact_metrics: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Persist metrics / confusion / histograms for the validate run.

    Returns:
        Mapping of report name → path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "validation_metrics.json"
    write_json(metrics_path, summary)

    paths = {"validation_metrics": str(metrics_path)}

    primary = artifact_metrics.get("pytorch") or next(
        iter(artifact_metrics.values()), None
    )
    if primary:
        if "confusion_matrix" in primary:
            cm_path = output_dir / "confusion_matrix.json"
            write_json(
                cm_path,
                {
                    "confusion_matrix": primary["confusion_matrix"],
                    "per_class": primary.get("per_class"),
                },
            )
            paths["confusion_matrix"] = str(cm_path)
        if "score_histogram" in primary:
            hist_path = output_dir / "score_histogram.json"
            write_json(hist_path, primary["score_histogram"])
            paths["score_histogram"] = str(hist_path)
        if "per_class" in primary:
            pc_path = output_dir / "per_class_metrics.json"
            write_json(pc_path, {"per_class": primary["per_class"]})
            paths["per_class_metrics"] = str(pc_path)

    for name, payload in artifact_metrics.items():
        art_path = output_dir / f"metrics_{name}.json"
        write_json(art_path, payload)
        paths[f"metrics_{name}"] = str(art_path)

    return paths
