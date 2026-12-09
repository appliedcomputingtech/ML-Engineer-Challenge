"""Dataset catalog table and API/CLI schemas."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import field_validator
from sqlalchemy import Column, DateTime, UniqueConstraint
from sqlmodel import Field, SQLModel

DATASET_FORMATS = frozenset({"cifar100", "tiny_imagenet", "image_folder", "yolo"})
DatasetFormat = Literal["cifar100", "tiny_imagenet", "image_folder", "yolo"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class DatasetBase(SQLModel):
    """Shared dataset fields for create/read schemas."""

    slug: str = Field(min_length=1, max_length=128, index=True)
    version: str = Field(default="1", min_length=1, max_length=64)
    display_name: str = Field(min_length=1, max_length=256)
    format: str = Field(min_length=1, max_length=64)
    root_uri: str = Field(min_length=1, max_length=2048)
    split_default: str = Field(default="train", min_length=1, max_length=64)
    content_hash: str | None = Field(default=None, max_length=128)
    num_classes: int | None = Field(default=None, ge=1)
    notes: str | None = Field(default=None, max_length=4096)
    created_by: str | None = Field(default=None, max_length=128)

    @field_validator("slug", "display_name", mode="before")
    @classmethod
    def _strip_required_names(cls, value: object) -> object:
        """Strip whitespace so ``min_length=1`` rejects blank names."""
        if isinstance(value, str):
            return value.strip()
        return value



class Dataset(DatasetBase, table=True):
    """Registered dataset row (metadata + root pointer; no image blobs)."""

    __tablename__ = "datasets"
    __table_args__ = (
        UniqueConstraint("slug", "version", name="uq_datasets_slug_version"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class DatasetCreate(DatasetBase):
    """Payload for registering a dataset (CLI / API)."""


class DatasetRead(DatasetBase):
    """Serialized dataset response."""

    id: uuid.UUID
    created_at: datetime
    updated_at: datetime
