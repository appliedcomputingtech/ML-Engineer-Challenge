"""Training-run catalog table (Postgres source of truth for train jobs)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from sqlalchemy import CheckConstraint, Column, DateTime
from sqlalchemy.types import JSON
from sqlmodel import Field, SQLModel

TRAINING_RUN_STATUSES = frozenset({"running", "succeeded", "failed"})
TrainingRunStatus = Literal["running", "succeeded", "failed"]
_STATUS_SQL_LIST = ", ".join(f"'{status}'" for status in sorted(TRAINING_RUN_STATUSES))


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TrainingRun(SQLModel, table=True):
    """One train job and the files/datasets needed to explain it later."""

    __tablename__ = "training_runs"
    __table_args__ = (
        CheckConstraint(
            f"status IN ({_STATUS_SQL_LIST})",
            name="ck_training_runs_status",
        ),
    )

    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    status: str = Field(default="running", max_length=32, index=True)
    config_file_id: uuid.UUID = Field(foreign_key="files.id", index=True)
    resolved_config_file_id: uuid.UUID | None = Field(
        default=None, foreign_key="files.id"
    )
    resolved_config: dict[str, Any] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    config_hash: str = Field(min_length=64, max_length=64, index=True)
    train_dataset_id: uuid.UUID | None = Field(default=None, foreign_key="datasets.id")
    val_dataset_id: uuid.UUID | None = Field(default=None, foreign_key="datasets.id")
    train_dataset_hash: str | None = Field(default=None, max_length=64)
    val_dataset_hash: str | None = Field(default=None, max_length=64)
    recipe_file_id: uuid.UUID | None = Field(default=None, foreign_key="files.id")
    recipe_hash: str | None = Field(default=None, max_length=64)
    data_yaml_file_id: uuid.UUID | None = Field(default=None, foreign_key="files.id")
    data_yaml_hash: str | None = Field(default=None, max_length=64)
    git_sha: str | None = Field(default=None, max_length=64)
    git_dirty: bool = Field(default=False)
    reproducible: bool = Field(default=True)
    metrics_json: dict[str, Any] | None = Field(
        default=None,
        sa_column=Column(JSON, nullable=True),
    )
    mlflow_run_id: str | None = Field(default=None, max_length=128)
    model_id: uuid.UUID | None = Field(default=None, foreign_key="model_records.id")
    artifact_file_id: uuid.UUID | None = Field(default=None, foreign_key="files.id")
    error: str | None = Field(default=None, max_length=16384)
    created_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    updated_at: datetime = Field(
        default_factory=_utc_now,
        sa_column=Column(DateTime(timezone=True), nullable=False),
    )
    finished_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True),
    )


class TrainingRunRead(SQLModel):
    """Serialized training-run response."""

    id: uuid.UUID
    status: str
    config_file_id: uuid.UUID
    resolved_config_file_id: uuid.UUID | None = None
    resolved_config: dict[str, Any] | None = None
    config_hash: str
    train_dataset_id: uuid.UUID | None = None
    val_dataset_id: uuid.UUID | None = None
    train_dataset_hash: str | None = None
    val_dataset_hash: str | None = None
    recipe_file_id: uuid.UUID | None = None
    recipe_hash: str | None = None
    data_yaml_file_id: uuid.UUID | None = None
    data_yaml_hash: str | None = None
    git_sha: str | None = None
    git_dirty: bool
    reproducible: bool
    metrics_json: dict[str, Any] | None = None
    mlflow_run_id: str | None = None
    model_id: uuid.UUID | None = None
    artifact_file_id: uuid.UUID | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None
