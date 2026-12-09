"""CLI: ``python -m models.db`` initializes catalog tables."""

from __future__ import annotations

import argparse
import sys

from sqlalchemy.engine import make_url

from models.db.session import init_db, reset_engine
from models.db.settings import load_database_settings


def _safe_url(url: str) -> str:
    """Render a database URL with the password masked."""
    return make_url(url).render_as_string(hide_password=True)


def main(argv: list[str] | None = None) -> int:
    """Parse args and run ``init_db``."""
    parser = argparse.ArgumentParser(
        description="Initialize the operational catalog database schema.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to configs/database.yml",
    )
    args = parser.parse_args(argv)

    settings = load_database_settings(args.config)
    if not settings.enabled:
        print("database.enabled is false; skipping init", file=sys.stderr)
        return 0

    reset_engine()
    init_db(settings)
    print(f"Initialized catalog schema at {_safe_url(settings.url)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
