"""Config-driven offline A/B test entrypoint.

Example::

    uv run python -m models.ab_test --config configs/ab_test/<model>.yml
    make ab_test CONFIG=configs/ab_test/<model>.yml
"""

from __future__ import annotations

import argparse
import json

from models.job_lineage import inspect_job_git
from models.validation.ab_config import load_ab_test_config
from models.validation.ab_pipeline import run_ab_test


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare baseline vs candidate checkpoints on a locked eval set "
            "(McNemar / bootstrap). Optionally promote challenger to "
            "production_ready."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to an A/B config YAML under configs/ab_test/.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load config, run A/B, exit 0 if challenger wins (or compare completes)."""
    args = parse_args(argv)
    inspected = inspect_job_git(allow_dirty=args.allow_dirty)
    if inspected is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    git, reproducible = inspected
    config = load_ab_test_config(args.config)

    print(f"Loaded config: {config.source_path}")
    print(f"Experiment: {config.experiment.name}")
    print(f"Architecture: {config.architecture} / {config.variant}")
    print(f"promote={config.promote} alpha={config.alpha}")

    summary = run_ab_test(config, git=git, reproducible=reproducible)
    print("A/B test complete.")
    print(json.dumps(summary, indent=2, default=str))

    if summary.get("promoted"):
        print(f"Promoted production_ready → {summary.get('production_ready_uri')}")
        return 0
    if summary.get("challenger_wins"):
        print("Challenger wins (promote disabled or already logged).")
        return 0
    print("Challenger did not win.")
    for reason in summary.get("decision", {}).get("reasons", []):
        print(f"  - {reason}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
