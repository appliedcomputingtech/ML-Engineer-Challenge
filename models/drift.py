"""Config-driven drift detection entrypoint.

Example::

    uv run python -m models.drift --config configs/drift/<model>.yml
    make drift CONFIG=configs/drift/<model>.yml
"""

from __future__ import annotations

import argparse
import json

from models.job_lineage import inspect_job_git
from models.validation.drift_config import load_drift_config
from models.validation.drift_pipeline import run_drift


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Detect confidence / prediction drift vs a passing validate "
            "reference (PSI, KS, chi-square)."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a drift config YAML under configs/drift/.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load config, run drift checks, exit 1 when drift is detected."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    git, reproducible = inspected
    config = load_drift_config(args.config)

    print(f"Loaded config: {config.source_path}")
    print(f"Experiment: {config.experiment.name}")
    print(
        f"Thresholds: max_psi={config.thresholds.max_psi} "
        f"alpha={config.thresholds.alpha}"
    )

    summary = run_drift(config, git=git, reproducible=reproducible)
    print("Drift check complete.")
    print(json.dumps(summary, indent=2, default=str))

    if int(summary.get("drift_detected", 0)) == 1:
        print("Drift DETECTED.")
        for test in summary.get("tests", []):
            if test.get("failed"):
                print(f"  - {test.get('name')}: {test.get('detail')}")
        return 1

    print("No drift detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
