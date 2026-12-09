"""MLflow tracking, registry, and lineage helpers.

Heavy ``mlflow`` imports stay inside submodules so
``import models.mlflow_tracking.lineage`` remains light.
"""

from __future__ import annotations

from models.mlflow_tracking.lineage import (
    ALIAS_CHALLENGER,
    ALIAS_PRODUCTION_READY,
    ALLOWED_ALIASES,
    ALLOWED_STAGES,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_AB_TEST,
    STAGE_DRIFT,
    STAGE_OPTIMIZE,
    STAGE_REGRESSION,
    STAGE_TRAIN,
    STAGE_VALIDATE,
    lineage_tags,
    validate_alias,
    validate_stage,
)
from models.mlflow_tracking.settings import MlflowSettings, load_mlflow_settings

__all__ = [
    "ALIAS_CHALLENGER",
    "ALIAS_PRODUCTION_READY",
    "ALLOWED_ALIASES",
    "ALLOWED_STAGES",
    "CHECKPOINT_ARTIFACT_PATH",
    "MlflowSettings",
    "STAGE_AB_TEST",
    "STAGE_DRIFT",
    "STAGE_OPTIMIZE",
    "STAGE_REGRESSION",
    "STAGE_TRAIN",
    "STAGE_VALIDATE",
    "RunSummary",
    "TrainTrackingResult",
    "ValidateRunSpec",
    "ValidateTrackingResult",
    "configure_mlflow",
    "lineage_tags",
    "load_mlflow_settings",
    "log_ab_test_run",
    "log_and_register_train",
    "log_drift_run",
    "log_optimize_run",
    "log_regression_run",
    "log_validate_run",
    "register_checkpoint",
    "resolve_checkpoint_uri",
    "resolve_model_uri",
    "resolve_optimize_checkpoint",
    "search_runs_by_stage",
    "set_alias",
    "start_run",
    "validate_alias",
    "validate_stage",
]


def __getattr__(name: str):
    """Lazily expose client/registry entrypoints that import ``mlflow``."""
    if name == "configure_mlflow":
        from models.mlflow_tracking.client import configure_mlflow

        return configure_mlflow
    if name == "start_run":
        from models.mlflow_tracking.client import start_run

        return start_run
    if name in {
        "log_ab_test_run",
        "log_and_register_train",
        "log_drift_run",
        "log_optimize_run",
        "log_regression_run",
        "log_validate_run",
        "ABTestRunSpec",
        "ABTestTrackingResult",
        "DriftRunSpec",
        "DriftTrackingResult",
        "RegressionRunSpec",
        "RegressionTrackingResult",
        "TrainTrackingResult",
        "ValidateTrackingResult",
        "ValidateRunSpec",
    }:
        from models.mlflow_tracking import stage_runs as stage

        return getattr(stage, name)
    if name in {"search_runs_by_stage", "RunSummary"}:
        from models.mlflow_tracking import search as search_mod

        return getattr(search_mod, name)
    if name == "resolve_optimize_checkpoint":
        from models.mlflow_tracking.resolve import resolve_optimize_checkpoint

        return resolve_optimize_checkpoint
    if name in {
        "register_checkpoint",
        "resolve_checkpoint_uri",
        "resolve_model_uri",
        "set_alias",
    }:
        from models.mlflow_tracking import registry as reg

        return getattr(reg, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
