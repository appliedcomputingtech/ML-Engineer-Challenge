"""Immutable local file catalog table."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from sqlalchemy import CheckConstraint, Column, DateTime, UniqueConstraint
from sqlmodel import Field, SQLModel

FILE_KINDS = frozenset(
    {
        "training_config",
        "job_config",
        "resolved_config",
        "manifest",
        "weights",
        "recipe",
        "export",
        "report",
    }
)
FileKind = Literal[
    "training_config",
    "job_config",
    "resolved_config",
    "manifest",
    "weights",
    "recipe",
    "export",
    "report",
]

_KIND_SQL_LIST = ", ".join(f"'{kind}'" for kind in sorted(FILE_KINDS))


def _utc_now() -> datetime:
    return datetime.now(UTC)


class CatalogFile(SQLModel, table=True):
    """Content-addressed local file row.

    Bytes stay on disk. The row stores the hash, size, and URI pointer.
    Rows are append-only: updates and deletes are rejected.
    """

    __tablename__ = "files"
    __table_args__ = (
        UniqueConstraint("kind", "sha256", name="uq_files_kind_sha256"),
        CheckConstraint(f"kind IN ({_KIND_SQL_LIST})", name="ck_files_kind"),
        CheckConstraint(
            "length(sha256) = 64 AND sha256 = lower(sha256)",
            name="ck_files_sha256",
        ),
        CheckConstraint("size_bytes >= 0", name="ck_files_size_bytes"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    kind: str = Field(min_length=1, max_length=64, index=True)
    uri: str = Field(min_length=1, max_length=2048)
    sha256: str = Field(min_length=64, max_length=64, index=True)
    size_bytes: int = Field(ge=0)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class CatalogFileRead(SQLModel):
    """Serialized file catalog response."""

    id: uuid.UUID
    kind: str
    uri: str
    sha256: str
    size_bytes: int
    created_at: datetime
