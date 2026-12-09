"""Repository layer for the operational catalog."""

from models.db.repositories.datasets import (
    DatasetAlreadyExistsError,
    DatasetNotFoundError,
    create_dataset,
    get_dataset_by_id,
    get_dataset_by_slug_version,
    list_datasets,
)
from models.db.repositories.models import (
    ModelAliasError,
    ModelNotFoundError,
    clear_alias,
    create_model_record,
    find_model_for_checkpoint,
    get_latest_model_by_name,
    get_model_by_id,
    get_model_by_name_alias,
    list_models,
    retire_model,
    set_alias,
    update_mlflow_mirror,
)

__all__ = [
    "DatasetAlreadyExistsError",
    "DatasetNotFoundError",
    "ModelAliasError",
    "ModelNotFoundError",
    "clear_alias",
    "create_dataset",
    "create_model_record",
    "find_model_for_checkpoint",
    "get_dataset_by_id",
    "get_dataset_by_slug_version",
    "get_latest_model_by_name",
    "get_model_by_id",
    "get_model_by_name_alias",
    "list_datasets",
    "list_models",
    "retire_model",
    "set_alias",
    "update_mlflow_mirror",
]
