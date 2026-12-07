"""Config-driven export / quantization entrypoint.

Example:
    uv run python -m models.optimize --config configs/optimize/eff.yml
"""

from __future__ import annotations

import argparse
import json

from models.optimization.benchmark import format_benchmark_report
from models.optimization.pipeline import optimize_from_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export and quantize a trained model (ONNX / INT8 ONNX / TensorRT). "
            "TensorRT engines are skipped when CUDA/TensorRT tooling is unavailable. "
            "Successful artifacts are benchmarked and written to export_metrics.json."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to an optimize config YAML under configs/optimize/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load optimize config and run the export pipeline."""
    args = parse_args(argv)
    summary = optimize_from_path(args.config)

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
