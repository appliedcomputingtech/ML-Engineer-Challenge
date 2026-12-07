"""Aggregate export metrics into a benchmarks/ comparison report.

Example:
    uv run python -m models.benchmarks_report
    make benchmarks
"""

from __future__ import annotations

import argparse
import json

from models.optimization.report import write_benchmark_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Scan models/artifacts/**/export/export_metrics.json and write a "
            "comparison report under benchmarks/."
        )
    )
    parser.add_argument(
        "--artifacts-root",
        default="models/artifacts",
        help="Root directory containing optimize experiment outputs.",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks",
        help="Directory for summary.json / comparison.md / comparison.csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the benchmarks report and print a short summary."""
    args = parse_args(argv)
    result = write_benchmark_report(
        artifacts_root=args.artifacts_root,
        output_dir=args.output_dir,
    )
    print("Benchmarks report written.")
    print(json.dumps(result, indent=2))
    print(f"Markdown: {result['comparison_md']}")
    print(f"CSV:      {result['comparison_csv']}")
    print(f"JSON:     {result['summary']}")
    if result["export_runs"] == 0:
        print(
            "No export metrics found. Run "
            "`make optimize CONFIG=configs/optimize/<model>.yml` first."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
