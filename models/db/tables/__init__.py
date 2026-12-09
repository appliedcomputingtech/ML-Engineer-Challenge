"""SQLModel table definitions for the operational catalog."""

from models.db.tables.datasets import (
    DATASET_FORMATS,
    Dataset,
    DatasetCreate,
    DatasetRead,
)
from models.db.tables.models import (
    MODEL_ALIASES,
    MODEL_STATUSES,
    MODEL_TYPES,
    ModelAliasRequest,
    ModelRecord,
    ModelRecordCreate,
    ModelRecordRead,
)

__all__ = [
    "DATASET_FORMATS",
    "Dataset",
    "DatasetCreate",
    "DatasetRead",
    "MODEL_ALIASES",
    "MODEL_STATUSES",
    "MODEL_TYPES",
    "ModelAliasRequest",
    "ModelRecord",
    "ModelRecordCreate",
    "ModelRecordRead",
]
