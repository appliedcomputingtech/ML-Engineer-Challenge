"""SQLModel table definitions for the operational catalog."""

from models.db.tables.datasets import (
    DATASET_FORMATS,
    Dataset,
    DatasetCreate,
    DatasetRead,
)
from models.db.tables.files import FILE_KINDS, CatalogFile, CatalogFileRead
from models.db.tables.job_runs import (
    JOB_RUN_STAGES,
    JOB_RUN_STATUSES,
    JobRun,
    JobRunRead,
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
from models.db.tables.predictions import (
    PREDICTION_SOURCES,
    Prediction,
    PredictionBatchCreate,
    PredictionCreate,
    PredictionRead,
)
from models.db.tables.training_runs import (
    TRAINING_RUN_STATUSES,
    TrainingRun,
    TrainingRunRead,
)

__all__ = [
    "CatalogFile",
    "CatalogFileRead",
    "DATASET_FORMATS",
    "Dataset",
    "DatasetCreate",
    "DatasetRead",
    "FILE_KINDS",
    "JOB_RUN_STAGES",
    "JOB_RUN_STATUSES",
    "JobRun",
    "JobRunRead",
    "MODEL_ALIASES",
    "MODEL_STATUSES",
    "MODEL_TYPES",
    "ModelAliasRequest",
    "ModelRecord",
    "ModelRecordCreate",
    "ModelRecordRead",
    "PREDICTION_SOURCES",
    "Prediction",
    "PredictionBatchCreate",
    "PredictionCreate",
    "PredictionRead",
    "TRAINING_RUN_STATUSES",
    "TrainingRun",
    "TrainingRunRead",
]
