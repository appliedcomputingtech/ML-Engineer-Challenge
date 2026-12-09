"""SQLModel metadata anchor for catalog tables.

Import table modules from ``init_db`` (and later repositories) so
``SQLModel.metadata.create_all`` registers every model. PR1 ships with no
tables yet; later PRs add ``Dataset``, ``ModelRecord``, and ``Prediction``.
"""

from __future__ import annotations

from sqlmodel import SQLModel

# Re-export for ``create_all`` and future Alembic hooks.
metadata = SQLModel.metadata

__all__ = ["SQLModel", "metadata"]
