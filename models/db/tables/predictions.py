"""Inference prediction log table (assignment Postgres metrics/logs store)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import Column, DateTime, Index, text
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel

PREDICTION_SOURCES = frozenset({"api", "batch", "offline"})
PredictionSource = Literal["api", "batch", "offline"]


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PredictionBase(SQLModel):
    """Shared prediction fields for create/read schemas."""

    model_id: uuid.UUID | None = Field(default=None, foreign_key="model_records.id")
    model_uri: str | None = Field(default=None, max_length=512)
    model_name: str | None = Field(default=None, max_length=256)
    artifact_uri: str | None = Field(default=None, max_length=2048)
    dataset_id: uuid.UUID | None = Field(default=None, foreign_key="datasets.id")
    request_id: str | None = Field(default=None, max_length=128, index=True)
    job_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=128)
    input_uri: str | None = Field(default=None, max_length=2048)
    prediction: dict[str, Any] | list[Any] | None = None
    confidence: float | None = None
    latency_ms: float | None = None
    source: str = Field(default="api", max_length=32)


class Prediction(PredictionBase, table=True):
    """Logged inference result tied to a catalog model when available."""

    __tablename__ = "predictions"
    __table_args__ = (
        Index(
            "uq_predictions_model_idempotency_key",
            "model_id",
            "idempotency_key",
            unique=True,
            sqlite_where=text("idempotency_key IS NOT NULL AND model_id IS NOT NULL"),
            postgresql_where=text(
                "idempotency_key IS NOT NULL AND model_id IS NOT NULL"
            ),
        ),
        Index(
            "uq_predictions_request_model",
            "request_id",
            "model_id",
            unique=True,
            sqlite_where=text("request_id IS NOT NULL AND model_id IS NOT NULL"),
            postgresql_where=text("request_id IS NOT NULL AND model_id IS NOT NULL"),
        ),
        Index("ix_predictions_model_created", "model_id", "created_at"),
        Index("ix_predictions_model_uri_created", "model_uri", "created_at"),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    prediction: dict[str, Any] | list[Any] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )


class PredictionCreate(SQLModel):
    """Payload for logging a prediction."""

    model_id: uuid.UUID | None = None
    model_uri: str | None = None
    model_name: str | None = None
    artifact_uri: str | None = None
    dataset_id: uuid.UUID | None = None
    request_id: str | None = None
    job_id: str | None = None
    idempotency_key: str | None = None
    input_uri: str | None = None
    prediction: dict[str, Any] | list[Any] | None = None
    confidence: float | None = None
    latency_ms: float | None = None
    source: str = "api"


class PredictionRead(PredictionBase):
    """Serialized prediction response."""

    id: uuid.UUID
    created_at: datetime


class PredictionBatchCreate(SQLModel):
    """Batch insert payload."""

    items: list[PredictionCreate]
