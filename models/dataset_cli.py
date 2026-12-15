"""CLI for the dataset catalog: register, list, get, seed."""

from __future__ import annotations

import argparse
import json
import sys

from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetHashMismatchError,
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.seed import seed_default_datasets
from models.db.session import get_session, init_db, reset_engine
from models.db.settings import load_database_settings
from models.db.tables.datasets import DATASET_FORMATS, Dataset, DatasetCreate


def _dataset_to_dict(row: Dataset) -> dict:
    return {
        "id": str(row.id),
        "slug": row.slug,
        "version": row.version,
        "display_name": row.display_name,
        "format": row.format,
        "root_uri": row.root_uri,
        "split_default": row.split_default,
        "content_hash": row.content_hash,
        "num_classes": row.num_classes,
        "notes": row.notes,
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _cmd_register(args: argparse.Namespace) -> int:
    payload = DatasetCreate(
        slug=args.slug,
        version=args.version,
        display_name=args.display_name or args.slug,
        format=args.format,
        root_uri=args.root,
        split_default=args.split,
        num_classes=args.num_classes,
        notes=args.notes,
        created_by=args.created_by,
        content_hash=args.content_hash,
    )
    with get_session() as session:
        try:
            row = create_dataset(session, payload)
            payload_out = _dataset_to_dict(row)
        except DatasetAlreadyExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except (DatasetHashMismatchError, FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(payload_out, indent=2))
    else:
        print(
            f"{payload_out['id']}  {payload_out['slug']}@{payload_out['version']}  "
            f"format={payload_out['format']}  root={payload_out['root_uri']}"
        )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    with get_session() as session:
        rows = list_datasets(
            session,
            slug=args.slug,
            limit=args.limit,
            offset=args.offset,
        )
        payloads = [_dataset_to_dict(r) for r in rows]
    if args.json:
        print(json.dumps(payloads, indent=2))
        return 0
    if not payloads:
        print("(no datasets)")
        return 0
    for item in payloads:
        print(
            f"{item['id']}  {item['slug']}@{item['version']}  "
            f"format={item['format']}  root={item['root_uri']}"
        )
    return 0


def _cmd_get(args: argparse.Namespace) -> int:
    with get_session() as session:
        try:
            if args.id:
                row = get_dataset_by_id(session, args.id)
            elif args.slug:
                row = get_dataset_by_slug_version(session, args.slug, args.version)
            else:
                print("Provide --id or --slug", file=sys.stderr)
                return 2
            payload_out = _dataset_to_dict(row)
        except (DatasetNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(payload_out, indent=2))
    else:
        print(
            f"{payload_out['id']}  {payload_out['slug']}@{payload_out['version']}  "
            f"format={payload_out['format']}  root={payload_out['root_uri']}"
        )
    return 0


def _cmd_seed(args: argparse.Namespace) -> int:
    with get_session() as session:
        try:
            rows = seed_default_datasets(
                session,
                require_exists=not args.allow_missing,
            )
            payloads = [_dataset_to_dict(r) for r in rows]
        except (DatasetHashMismatchError, FileNotFoundError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if args.json:
        print(json.dumps(payloads, indent=2))
    else:
        for item in payloads:
            print(
                f"{item['id']}  {item['slug']}@{item['version']}  "
                f"format={item['format']}  root={item['root_uri']}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the dataset CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m models.dataset_cli",
        description="Manage the operational dataset catalog.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to configs/database.yml",
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of plain text",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    reg = sub.add_parser(
        "register",
        parents=[shared],
        help="Register a dataset root",
    )
    reg.add_argument("--slug", required=True)
    reg.add_argument("--format", required=True, choices=sorted(DATASET_FORMATS))
    reg.add_argument("--root", required=True, help="Dataset root path or file:// URI")
    reg.add_argument("--version", default="1")
    reg.add_argument("--display-name", default=None)
    reg.add_argument("--split", default="train")
    reg.add_argument("--num-classes", type=int, default=None)
    reg.add_argument("--notes", default=None)
    reg.add_argument("--created-by", default=None)
    reg.add_argument("--content-hash", default=None)
    reg.set_defaults(func=_cmd_register)

    lst = sub.add_parser("list", parents=[shared], help="List registered datasets")
    lst.add_argument("--slug", default=None)
    lst.add_argument("--limit", type=int, default=100)
    lst.add_argument("--offset", type=int, default=0)
    lst.set_defaults(func=_cmd_list)

    get_p = sub.add_parser(
        "get",
        parents=[shared],
        help="Get a dataset by id or slug",
    )
    get_p.add_argument("--id", default=None, help="Dataset UUID")
    get_p.add_argument("--slug", default=None)
    get_p.add_argument("--version", default="1")
    get_p.set_defaults(func=_cmd_get)

    seed = sub.add_parser(
        "seed",
        parents=[shared],
        help="Register CIFAR-100, Tiny-ImageNet, and COCO sample defaults",
    )
    seed.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip default roots that are missing on disk",
    )
    seed.add_argument(
        "--require-exists",
        action="store_true",
        help="Fail if default roots are missing on disk (default)",
    )
    seed.set_defaults(func=_cmd_seed)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m models.dataset_cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_database_settings(args.config)
    if not settings.enabled:
        print("database.enabled is false; catalog CLI disabled", file=sys.stderr)
        return 1

    reset_engine()
    init_db(settings)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
