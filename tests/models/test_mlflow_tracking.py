"""Unit tests for MLflow tracking / registry helpers (tmp local store)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml
from mlflow.exceptions import MlflowException
from mlflow.protos import databricks_pb2 as pb

from models.mlflow_tracking import registry as registry_mod
from models.mlflow_tracking.client import (
    configure_mlflow,
    log_artifact,
    log_metrics,
    log_params,
    start_run,
)
from models.mlflow_tracking.lineage import (
    ALIAS_PRODUCTION_READY,
    CHECKPOINT_ARTIFACT_PATH,
    STAGE_TRAIN,
    lineage_tags,
    validate_alias,
    validate_stage,
)
from models.mlflow_tracking.registry import (
    download_model_artifacts,
    ensure_registered_model,
    find_checkpoint_file,
    get_model_version,
    latest_model_version,
    register_checkpoint,
    resolve_checkpoint_uri,
    resolve_model_uri,
    set_alias,
)
from models.mlflow_tracking.settings import (
    ENV_ARTIFACT_ROOT,
    ENV_EXPERIMENT_NAME,
    ENV_TRACKING_URI,
    load_mlflow_settings,
)


def test_validate_stage_and_alias():
    assert validate_stage(STAGE_TRAIN) == "train"
    with pytest.raises(ValueError, match="Unknown stage"):
        validate_stage("nope")
    assert validate_alias(ALIAS_PRODUCTION_READY) == "production_ready"
    with pytest.raises(ValueError, match="Unknown alias"):
        validate_alias("production")


def test_lineage_tags_omits_empty():
    tags = lineage_tags(
        stage=STAGE_TRAIN,
        architecture="efficientnet",
        variant="efficientnet_b0",
        source_run_id=None,
        dataset_name="tiny_imagenet",
    )
    assert tags["stage"] == "train"
    assert tags["architecture"] == "efficientnet"
    assert tags["dataset_name"] == "tiny_imagenet"
    assert "source_run_id" not in tags


def test_load_settings_from_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "mlflow.yml"
    art = tmp_path / "arts"
    db = tmp_path / "db" / "t.db"
    cfg.write_text(
        yaml.dump(
            {
                "tracking_uri": f"sqlite:///{db}",
                "artifact_root": str(art),
                "experiment_name": "from-yaml",
                "registry_uri": None,
            }
        )
    )
    monkeypatch.delenv(ENV_TRACKING_URI, raising=False)
    monkeypatch.delenv(ENV_ARTIFACT_ROOT, raising=False)
    monkeypatch.delenv(ENV_EXPERIMENT_NAME, raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    settings = load_mlflow_settings(cfg)
    assert settings.experiment_name == "from-yaml"
    assert (
        settings.tracking_uri.endswith(str(db.resolve()).replace("\\", "/"))
        or str(db) in settings.tracking_uri
    )
    assert settings.registry_uri == settings.tracking_uri
    assert Path(settings.artifact_root).exists()


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "mlflow.yml"
    cfg.write_text(
        yaml.dump(
            {
                "tracking_uri": f"sqlite:///{tmp_path / 'a.db'}",
                "artifact_root": str(tmp_path / "a"),
                "experiment_name": "yaml-name",
            }
        )
    )
    monkeypatch.setenv(ENV_TRACKING_URI, f"sqlite:///{tmp_path / 'b.db'}")
    monkeypatch.setenv(ENV_ARTIFACT_ROOT, str(tmp_path / "b"))
    monkeypatch.setenv(ENV_EXPERIMENT_NAME, "env-name")
    settings = load_mlflow_settings(cfg)
    assert settings.experiment_name == "env-name"
    assert str(tmp_path / "b.db") in settings.tracking_uri
    assert Path(settings.artifact_root) == (tmp_path / "b").resolve()


def test_configure_register_alias_and_download(mlflow_env: Path, tmp_path: Path):
    settings = configure_mlflow()
    assert settings.experiment_name == "test-mlflow"

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"checkpoint-bytes")

    tags = lineage_tags(
        stage=STAGE_TRAIN,
        model_type="classification",
        architecture="resnet",
        variant="resnet18",
    )
    with start_run(run_name="train-demo", tags=tags, params={"lr": 0.001}) as run:
        log_metrics({"val_accuracy": 0.91, "top1": 0.91})
        log_params({"epochs": 2})
        log_artifact(ckpt, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id

    registered = register_checkpoint(
        name="demo_resnet",
        run_id=run_id,
        settings=settings,
    )
    assert registered.version == "1"
    assert registered.model_uri == "models:/demo_resnet/1"

    uri = resolve_model_uri("demo_resnet", version=1)
    assert uri == "models:/demo_resnet/1"
    with pytest.raises(ValueError, match="only one"):
        resolve_model_uri("demo_resnet", version=1, alias="production_ready")

    # Name-only resolve always uses latest (not production_ready).
    resolved = resolve_checkpoint_uri("demo_resnet", settings=settings)
    assert resolved == "models:/demo_resnet/1"

    alias_uri = set_alias(
        "demo_resnet",
        ALIAS_PRODUCTION_READY,
        registered.version,
        settings=settings,
    )
    assert alias_uri == "models:/demo_resnet/production_ready"
    mv = get_model_version("demo_resnet", alias=ALIAS_PRODUCTION_READY, settings=settings)
    assert str(mv.version) == "1"
    assert str(latest_model_version("demo_resnet", settings=settings).version) == "1"

    after_alias = resolve_checkpoint_uri("demo_resnet", settings=settings)
    assert after_alias == "models:/demo_resnet/1"
    pinned = resolve_checkpoint_uri(
        "demo_resnet", alias=ALIAS_PRODUCTION_READY, settings=settings
    )
    assert pinned == "models:/demo_resnet/1"

    download_root = tmp_path / "download"
    local = download_model_artifacts(
        registered.model_uri, dst_path=download_root, settings=settings
    )
    found = find_checkpoint_file(local)
    assert found.name == "best.pt"
    assert found.read_bytes() == b"checkpoint-bytes"


def test_resolve_checkpoint_uri_name_only_prefers_latest_over_alias(
    mlflow_env: Path, tmp_path: Path
):
    """Name-only must not stick on production_ready after a newer train."""
    settings = configure_mlflow()
    ensure_registered_model("demo_resnet", settings=settings)

    ckpt1 = tmp_path / "best.pt"
    ckpt1.write_bytes(b"v1")
    with start_run(run_name="v1") as run:
        log_artifact(ckpt1, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id_1 = run.info.run_id
    v1 = register_checkpoint(name="demo_resnet", run_id=run_id_1, settings=settings)
    set_alias(
        "demo_resnet",
        ALIAS_PRODUCTION_READY,
        v1.version,
        settings=settings,
    )

    ckpt2 = tmp_path / "best2.pt"
    ckpt2.write_bytes(b"v2")
    with start_run(run_name="v2") as run:
        log_artifact(ckpt2, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id_2 = run.info.run_id
    v2 = register_checkpoint(name="demo_resnet", run_id=run_id_2, settings=settings)

    assert resolve_checkpoint_uri("demo_resnet", settings=settings) == (
        f"models:/demo_resnet/{v2.version}"
    )
    assert resolve_checkpoint_uri(
        "demo_resnet", alias=ALIAS_PRODUCTION_READY, settings=settings
    ) == f"models:/demo_resnet/{v1.version}"


def test_resolve_checkpoint_uri_alias_errors_propagate(
    mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
):
    """Explicit alias lookups must surface registry failures."""
    settings = configure_mlflow()
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = MlflowException(
        "backend unavailable",
        error_code=pb.INTERNAL_ERROR,
    )
    monkeypatch.setattr(registry_mod, "_client", lambda _settings: client)

    with pytest.raises(MlflowException, match="backend unavailable"):
        resolve_checkpoint_uri(
            "demo_resnet", alias=ALIAS_PRODUCTION_READY, settings=settings
        )
    client.get_model_version_by_alias.assert_called_once_with(
        "demo_resnet", ALIAS_PRODUCTION_READY
    )


def test_download_model_artifacts_passes_settings_uris(
    mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = configure_mlflow()
    captured: dict[str, str | None] = {}

    def fake_download(**kwargs):
        captured.update(kwargs)
        return str(mlflow_env / "downloaded")

    monkeypatch.setattr(
        registry_mod.mlflow.artifacts, "download_artifacts", fake_download
    )
    path = download_model_artifacts(
        "models:/demo/1", dst_path=mlflow_env / "out", settings=settings
    )
    assert path == mlflow_env / "downloaded"
    assert captured["tracking_uri"] == settings.tracking_uri
    assert captured["registry_uri"] == settings.registry_uri
    assert captured["artifact_uri"] == "models:/demo/1"


def test_configure_mlflow_ignores_create_race(
    mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
):
    from models.mlflow_tracking import client as client_mod

    settings = load_mlflow_settings()
    fake_client = MagicMock()
    fake_client.get_experiment_by_name.return_value = None
    fake_client.create_experiment.side_effect = MlflowException(
        "Experiment already exists",
        error_code=pb.RESOURCE_ALREADY_EXISTS,
    )
    monkeypatch.setattr(client_mod, "get_client", lambda _settings: fake_client)
    monkeypatch.setattr(client_mod.mlflow, "set_tracking_uri", lambda _uri: None)
    monkeypatch.setattr(client_mod.mlflow, "set_registry_uri", lambda _uri: None)
    set_experiment = MagicMock()
    monkeypatch.setattr(client_mod.mlflow, "set_experiment", set_experiment)

    out = configure_mlflow(settings)
    assert out.experiment_name == settings.experiment_name
    fake_client.create_experiment.assert_called_once()
    set_experiment.assert_called_once_with(settings.experiment_name)


def test_ensure_registered_model_ignores_create_race(
    mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = load_mlflow_settings()
    fake_client = MagicMock()
    fake_client.get_registered_model.side_effect = MlflowException(
        "Registered Model not found",
        error_code=pb.RESOURCE_DOES_NOT_EXIST,
    )
    fake_client.create_registered_model.side_effect = MlflowException(
        "Registered Model already exists",
        error_code=pb.RESOURCE_ALREADY_EXISTS,
    )
    monkeypatch.setattr(registry_mod, "get_client", lambda _settings: fake_client)

    ensure_registered_model("race_model", settings=settings)
    fake_client.get_registered_model.assert_called_once_with("race_model")
    fake_client.create_registered_model.assert_called_once_with("race_model")


def test_ensure_registered_model_rethrows_unexpected_get_errors(
    mlflow_env: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = load_mlflow_settings()
    fake_client = MagicMock()
    fake_client.get_registered_model.side_effect = MlflowException(
        "store unavailable",
        error_code=pb.INTERNAL_ERROR,
    )
    monkeypatch.setattr(registry_mod, "get_client", lambda _settings: fake_client)

    with pytest.raises(MlflowException, match="store unavailable"):
        ensure_registered_model("broken", settings=settings)
    fake_client.create_registered_model.assert_not_called()


def test_find_checkpoint_file_prefers_best(tmp_path: Path):
    (tmp_path / "last.pt").write_bytes(b"last")
    (tmp_path / "best.pt").write_bytes(b"best")
    assert find_checkpoint_file(tmp_path).name == "best.pt"


def test_find_checkpoint_file_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        find_checkpoint_file(tmp_path)
