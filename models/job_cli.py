"""CLI for later-job catalog rows: list and get."""

from __future__ import annotations

import argparse
import json
import sys

from models.db.repositories.job_runs import (
    JobRunNotFoundError,
    get_job_run,
    list_job_runs,
)
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.db.tables.job_runs import JobRun


def _run_to_dict(row: JobRun) -> dict:
    return {
        "id": str(row.id),
        "stage": row.stage,
        "status": row.status,
        "config_file_id": str(row.config_file_id),
        "resolved_config_file_id": (
            str(row.resolved_config_file_id) if row.resolved_config_file_id else None
        ),
        "config_hash": row.config_hash,
        "dataset_id": str(row.dataset_id) if row.dataset_id else None,
        "dataset_hash": row.dataset_hash,
        "recipe_file_id": str(row.recipe_file_id) if row.recipe_file_id else None,
        "recipe_hash": row.recipe_hash,
        "data_yaml_file_id": (
            str(row.data_yaml_file_id) if row.data_yaml_file_id else None
        ),
        "data_yaml_hash": row.data_yaml_hash,
        "git_sha": row.git_sha,
        "git_dirty": row.git_dirty,
        "reproducible": row.reproducible,
        "artifact_hashes": row.artifact_hashes,
        "metrics_json": row.metrics_json,
        "mlflow_run_id": row.mlflow_run_id,
        "model_id": str(row.model_id) if row.model_id else None,
        "error": row.error,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
    }


def _print_row(payload: dict, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    print(
        f"{payload['id']}  stage={payload['stage']}  status={payload['status']}  "
        f"reproducible={payload['reproducible']}  git={payload['git_sha'] or '-'}"
    )


def _cmd_list(args: argparse.Namespace) -> int:
    with get_session() as session:
        rows = list_job_runs(
            session,
            stage=args.stage,
            status=args.status,
            limit=args.limit,
            offset=args.offset,
        )
    payloads = [_run_to_dict(row) for row in rows]
    if args.json:
        print(json.dumps(payloads, indent=2))
        return 0
    if not payloads:
        print("No job runs.")
        return 0
    for payload in payloads:
        _print_row(payload, as_json=False)
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    if not args.id:
        print("get requires --id", file=sys.stderr)
        return 2
    try:
        with get_session() as session:
            row = get_job_run(session, args.id)
    except (JobRunNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    _print_row(_run_to_dict(row), as_json=args.json)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse later-job CLI arguments."""
    parser = argparse.ArgumentParser(description="Inspect catalog later-job runs.")
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List job runs newest first.")
    list_parser.add_argument("--stage", default=None)
    list_parser.add_argument("--status", default=None)
    list_parser.add_argument("--limit", type=int, default=100)
    list_parser.add_argument("--offset", type=int, default=0)
    list_parser.add_argument("--json", action="store_true")

    get_parser = sub.add_parser("get", help="Fetch one job run by id.")
    get_parser.add_argument("--id", default=None)
    get_parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the later-job catalog CLI."""
    args = parse_args(argv)
    settings = load_database_settings()
    if not settings.enabled:
        print("database.enabled is false; catalog is unavailable", file=sys.stderr)
        return 1
    reset_engine()
    init_db(settings)
    if args.command == "list":
        try:
            return _cmd_list(args)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    return _cmd_get(args)


if __name__ == "__main__":
    raise SystemExit(main())
