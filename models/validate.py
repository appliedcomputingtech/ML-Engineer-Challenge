"""Config-driven model validation (release gate) entrypoint.

Example::

    uv run python -m models.validate --config configs/validate/<model>.yml
    make validate CONFIG=configs/validate/<model>.yml
"""

from __future__ import annotations

import argparse
import json

from models.job_lineage import inspect_job_git
from models.validation.config import apply_model_uri_override, load_validate_config
from models.validation.pipeline import run_validate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Re-score a registered checkpoint on a locked eval set, check gates, "
            "and set production_ready on pass."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to a validate config YAML under configs/validate/.",
    )
    parser.add_argument(
        "--model-uri",
        default=None,
        help="Override model.mlflow_model_uri (e.g. models:/name/1).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow a dirty git tree. Dirty trees store reproducible=false.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Load config, run validate, exit 0 on pass / 1 on gate failure."""
    args = parse_args(argv)
    if inspect_job_git(allow_dirty=args.allow_dirty) is None:
        print(
            "Refusing to run on a dirty git tree. Commit changes or pass --allow-dirty."
        )
        return 1
    config = load_validate_config(args.config)
    config = apply_model_uri_override(config, args.model_uri)

    print(f"Loaded config: {config.source_path}")
    print(f"Experiment: {config.experiment.name}")
    print(f"Architecture: {config.model.architecture} / {config.model.variant}")
    print(f"Artifacts: {config.artifacts}")

    summary = run_validate(config)
    print("Validation complete.")
    print(json.dumps(summary, indent=2, default=str))

    if int(summary.get("validation_passed", 0)) != 1:
        print("Gates FAILED — production_ready alias not updated.")
        for reason in summary.get("gates", {}).get("failures", []):
            print(f"  - {reason}")
        return 1

    uri = summary.get("production_ready_uri")
    if uri:
        print(f"Gates PASSED — production_ready set to {uri}")
    else:
        print("Gates PASSED — promote_production_ready disabled; alias unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
