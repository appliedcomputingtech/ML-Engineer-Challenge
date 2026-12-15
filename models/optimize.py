r"""Config-driven export / quantization entrypoint.

Example:
    uv run python -m models.optimize --config configs/optimize/eff.yml
    uv run python -m models.optimize --config configs/optimize/eff.yml \
        --model-uri models:/efficientnet_b0_tiny_imagenet/1
"""

from __future__ import annotations

import argparse
import json

from models.job_lineage import inspect_job_git
from models.optimization.benchmark import format_benchmark_report
from models.optimization.pipeline import optimize_from_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export and quantize a trained model (ONNX / INT8 ONNX / TensorRT). "
            "TensorRT engines are skipped when CUDA/TensorRT tooling is unavailable. "
            "Successful artifacts are benchmarked and written to export_metrics.json. "
            "Weights must come from an MLflow models:/ URI (YAML or --model-uri)."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to an optimize config YAML under configs/optimize/.",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help=(
            "MLflow model URI (models:/<name>/<version|alias>). "
            "Overrides model.weights_path / model.mlflow_* in the YAML."
        ),
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load optimize config and run the export pipeline."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    git, reproducible = inspected
    summary = optimize_from_path(
        args.config,
        model_uri=args.model_uri,
        git=git,
        reproducible=reproducible,
    )

    print("Optimization complete.")
    print(json.dumps(summary, indent=2, default=str))
    if summary.get("skipped"):
        print("Skipped formats:")
        for name, reason in summary["skipped"].items():
            print(f"  - {name}: {reason}")

    metrics = summary.get("metrics") or {}
    print(format_benchmark_report(metrics))
    metrics_path = summary.get("export_metrics")
    if metrics_path:
        print(f"Saved metrics to {metrics_path}")
    if summary.get("mlflow_run_id"):
        print(f"MLflow run_id={summary['mlflow_run_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
