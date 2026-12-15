"""Config-driven performance regression entrypoint.

Example::

    uv run python -m models.regression --config configs/regression/<model>.yml
    make regression CONFIG=configs/regression/<model>.yml
"""

from __future__ import annotations

import argparse
import json

from models.job_lineage import inspect_job_git
from models.validation.regression_config import load_regression_config
from models.validation.regression_pipeline import run_regression


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare a candidate checkpoint to production_ready on quality "
            "and latency/size budgets. Does not move registry aliases."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a regression config YAML under configs/regression/.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load config, run regression, exit 1 when any budget fails."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    git, reproducible = inspected
    config = load_regression_config(args.config)

    print(f"Loaded config: {config.source_path}")
    print(f"Experiment: {config.experiment.name}")
    print(f"Architecture: {config.architecture} / {config.variant}")

    summary = run_regression(config, git=git, reproducible=reproducible)
    print("Regression check complete.")
    print(json.dumps(summary, indent=2, default=str))

    if int(summary.get("regression_passed", 0)) != 1:
        print("Regression FAILED.")
        for check in summary.get("checks", []):
            if check.get("failed"):
                print(f"  - {check.get('name')}: {check.get('detail')}")
        return 1

    print("Regression PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
