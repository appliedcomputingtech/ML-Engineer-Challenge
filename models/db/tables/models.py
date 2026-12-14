"""Model catalog table (metadata + artifact pointers; no weight bytes)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import field_validator
from sqlalchemy import Column, DateTime, Index, text
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel

MODEL_TYPES = frozenset({"classification", "object_detection"})
MODEL_STATUSES = frozenset({"active", "retired"})
MODEL_ALIASES = frozenset({"production_ready", "challenger"})
MODEL_STAGES = frozenset(
    {"train", "optimize", "validate", "ab_test", "drift", "regression"}
)

ModelType = Literal["classification", "object_detection"]
ModelStatus = Literal["active", "retired"]
ModelAlias = Literal["production_ready", "challenger"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ModelRecordBase(SQLModel):
    """Shared model-record fields for create/read schemas."""

    name: str = Field(min_length=1, max_length=256, index=True)
    model_type: str = Field(min_length=1, max_length=64)
    architecture: str | None = Field(default=None, max_length=128)
    variant: str | None = Field(default=None, max_length=128)
    artifact_uri: str = Field(min_length=1, max_length=2048)
    status: str = Field(default="active", max_length=32, index=True)
    alias: str | None = Field(default=None, max_length=64)
    stage: str | None = Field(default=None, max_length=64)
    metrics_json: dict[str, Any] | None = None
    dataset_id: uuid.UUID | None = Field(default=None, foreign_key="datasets.id")
    artifact_file_id: uuid.UUID | None = Field(default=None, foreign_key="files.id")
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    mlflow_model_uri: str | None = Field(default=None, max_length=512)
    registry_version: str | None = Field(default=None, max_length=64)

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class ModelRecord(ModelRecordBase, table=True):
    """Trained model catalog row — Postgres is source of truth for aliases."""

    __tablename__ = "model_records"
    __table_args__ = (
        Index(
            "uq_model_records_name_alias",
            "name",
            "alias",
            unique=True,
            sqlite_where=text("alias IS NOT NULL"),
            postgresql_where=text("alias IS NOT NULL"),
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    metrics_json: dict[str, Any] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class ModelRecordCreate(SQLModel):
    """Payload for registering a model record."""

    name: str = Field(min_length=1, max_length=256)
    model_type: str = Field(min_length=1, max_length=64)
    artifact_uri: str = Field(min_length=1, max_length=2048)
    architecture: str | None = None
    variant: str | None = None
    stage: str | None = "train"
    metrics_json: dict[str, Any] | None = None
    dataset_id: uuid.UUID | None = None
    artifact_file_id: uuid.UUID | None = None
    mlflow_run_id: str | None = None
    mlflow_model_uri: str | None = None
    registry_version: str | None = None
    alias: str | None = None
    status: str = "active"

    @field_validator("name", mode="before")
    @classmethod
    def _strip_name(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class ModelRecordRead(ModelRecordBase):
    """Serialized model record response."""

    id: uuid.UUID
    created_at: datetime
    updated_at: datetime


class ModelAliasRequest(SQLModel):
    """Body for setting a model alias."""

    alias: str = Field(min_length=1, max_length=64)
