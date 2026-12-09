"""Lineage tag names and allowed pipeline stages for MLflow runs."""

from __future__ import annotations

# Required / conventional tags on every pipeline run.
TAG_STAGE = "stage"
TAG_MODEL_TYPE = "model_type"
TAG_ARCHITECTURE = "architecture"
TAG_VARIANT = "variant"
TAG_SOURCE_RUN_ID = "source_run_id"
TAG_CONFIG_PATH = "config_path"
TAG_DATASET_NAME = "dataset_name"
TAG_DATASET_ROOT = "dataset_root"
TAG_DATASET_SPLIT = "dataset_split"
TAG_DATASET_HASH = "dataset_hash"
TAG_DATASET_ID = "dataset_id"
TAG_BASELINE_MODEL_URI = "baseline_model_uri"
TAG_CANDIDATE_MODEL_URI = "candidate_model_uri"
TAG_EMBEDDING_MODEL_URI = "embedding_model_uri"

STAGE_TRAIN = "train"
STAGE_OPTIMIZE = "optimize"
STAGE_VALIDATE = "validate"
STAGE_AB_TEST = "ab_test"
STAGE_DRIFT = "drift"
STAGE_REGRESSION = "regression"

ALLOWED_STAGES: frozenset[str] = frozenset(
    {
        STAGE_TRAIN,
        STAGE_OPTIMIZE,
        STAGE_VALIDATE,
        STAGE_AB_TEST,
        STAGE_DRIFT,
        STAGE_REGRESSION,
    }
)

ALIAS_PRODUCTION_READY = "production_ready"
ALIAS_CHALLENGER = "challenger"
ALLOWED_ALIASES: frozenset[str] = frozenset({ALIAS_PRODUCTION_READY, ALIAS_CHALLENGER})

MODEL_TYPE_CLASSIFICATION = "classification"
MODEL_TYPE_DETECTION = "object_detection"

# Default artifact subdirectory for checkpoints logged on train runs.
CHECKPOINT_ARTIFACT_PATH = "checkpoints"


def validate_stage(stage: str) -> str:
    """Return ``stage`` if allowed, else raise ``ValueError``."""
    if stage not in ALLOWED_STAGES:
        allowed = ", ".join(sorted(ALLOWED_STAGES))
        raise ValueError(f"Unknown stage {stage!r}. Allowed: {allowed}")
    return stage


def validate_alias(alias: str) -> str:
    """Return ``alias`` if allowed, else raise ``ValueError``."""
    if alias not in ALLOWED_ALIASES:
        allowed = ", ".join(sorted(ALLOWED_ALIASES))
        raise ValueError(f"Unknown alias {alias!r}. Allowed: {allowed}")
    return alias


def lineage_tags(
    *,
    stage: str,
    model_type: str | None = None,
    architecture: str | None = None,
    variant: str | None = None,
    source_run_id: str | None = None,
    config_path: str | None = None,
    dataset_name: str | None = None,
    dataset_root: str | None = None,
    dataset_split: str | None = None,
    dataset_hash: str | None = None,
    dataset_id: str | None = None,
    baseline_model_uri: str | None = None,
    candidate_model_uri: str | None = None,
    embedding_model_uri: str | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a tag dict for an MLflow run, omitting unset optional fields."""
    validate_stage(stage)
    tags: dict[str, str] = {TAG_STAGE: stage}
    optional = {
        TAG_MODEL_TYPE: model_type,
        TAG_ARCHITECTURE: architecture,
        TAG_VARIANT: variant,
        TAG_SOURCE_RUN_ID: source_run_id,
        TAG_CONFIG_PATH: config_path,
        TAG_DATASET_NAME: dataset_name,
        TAG_DATASET_ROOT: dataset_root,
        TAG_DATASET_SPLIT: dataset_split,
        TAG_DATASET_HASH: dataset_hash,
        TAG_DATASET_ID: dataset_id,
        TAG_BASELINE_MODEL_URI: baseline_model_uri,
        TAG_CANDIDATE_MODEL_URI: candidate_model_uri,
        TAG_EMBEDDING_MODEL_URI: embedding_model_uri,
    }
    for key, value in optional.items():
        if value is not None and value != "":
            tags[key] = str(value)
    if extra:
        tags.update({str(k): str(v) for k, v in extra.items()})
    return tags
