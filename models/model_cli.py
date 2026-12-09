"""CLI for the model catalog: list, get, promote, retire."""

from __future__ import annotations

import argparse
import json
import sys

from models.db.repositories.models import (
    ModelAliasError,
    ModelNotFoundError,
    get_model_by_id,
    get_model_by_name_alias,
    list_models,
    retire_model,
    set_alias,
)
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.db.tables.models import MODEL_ALIASES, ModelRecord


def _model_to_dict(row: ModelRecord) -> dict:
    return {
        "id": str(row.id),
        "name": row.name,
        "model_type": row.model_type,
        "architecture": row.architecture,
        "variant": row.variant,
        "artifact_uri": row.artifact_uri,
        "status": row.status,
        "alias": row.alias,
        "stage": row.stage,
        "metrics_json": row.metrics_json,
        "dataset_id": str(row.dataset_id) if row.dataset_id else None,
        "mlflow_run_id": row.mlflow_run_id,
        "mlflow_model_uri": row.mlflow_model_uri,
        "registry_version": row.registry_version,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _print_row(payload: dict, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    alias = payload.get("alias") or "-"
    print(
        f"{payload['id']}  {payload['name']}  "
        f"alias={alias}  status={payload['status']}  "
        f"artifact={payload['artifact_uri']}"
    )


def _cmd_list(args: argparse.Namespace) -> int:
    with get_session() as session:
        rows = list_models(
            session,
            name=args.name,
            status=args.status,
            alias=args.alias,
            limit=args.limit,
            offset=args.offset,
        )
        payloads = [_model_to_dict(r) for r in rows]
    if args.json:
        print(json.dumps(payloads, indent=2))
        return 0
    if not payloads:
        print("(no models)")
        return 0
    for item in payloads:
        _print_row(item, as_json=False)
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    with get_session() as session:
        try:
            if args.id:
                row = get_model_by_id(session, args.id)
            elif args.name and args.alias:
                row = get_model_by_name_alias(session, args.name, args.alias)
            else:
                print("Provide --id or (--name and --alias)", file=sys.stderr)
                return 2
            payload = _model_to_dict(row)
        except (ModelNotFoundError, ValueError, ModelAliasError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    _print_row(payload, as_json=args.json)
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    with get_session() as session:
        try:
            row = set_alias(session, args.id, args.alias)
            payload = _model_to_dict(row)
        except (ModelNotFoundError, ModelAliasError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    _print_row(payload, as_json=args.json)
    return 0


def _cmd_retire(args: argparse.Namespace) -> int:
    with get_session() as session:
        try:
            row = retire_model(session, args.id)
            payload = _model_to_dict(row)
        except (ModelNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    _print_row(payload, as_json=args.json)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the model CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m models.model_cli",
        description="Manage the operational model catalog.",
    )
    parser.add_argument("--config", default=None, help="Optional database.yml path")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    lst = sub.add_parser("list", parents=[shared], help="List model records")
    lst.add_argument("--name", default=None)
    lst.add_argument("--status", default="active")
    lst.add_argument("--alias", default=None, choices=sorted(MODEL_ALIASES))
    lst.add_argument("--limit", type=int, default=100)
    lst.add_argument("--offset", type=int, default=0)
    lst.set_defaults(func=_cmd_list)

    get_p = sub.add_parser("get", parents=[shared], help="Get by id or name+alias")
    get_p.add_argument("--id", default=None)
    get_p.add_argument("--name", default=None)
    get_p.add_argument("--alias", default=None, choices=sorted(MODEL_ALIASES))
    get_p.set_defaults(func=_cmd_get)

    promote = sub.add_parser(
        "promote",
        parents=[shared],
        help="Set alias on a model (Postgres SoT)",
    )
    promote.add_argument("--id", required=True, help="Model UUID")
    promote.add_argument(
        "--alias",
        default="production_ready",
        choices=sorted(MODEL_ALIASES),
    )
    promote.set_defaults(func=_cmd_promote)

    retire = sub.add_parser("retire", parents=[shared], help="Retire a model record")
    retire.add_argument("--id", required=True)
    retire.set_defaults(func=_cmd_retire)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m models.model_cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_database_settings(args.config)
    if not settings.enabled:
        print("database.enabled is false; model catalog CLI disabled", file=sys.stderr)
        return 1
    reset_engine()
    init_db(settings)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
