"""Shared fixtures for model tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from models.architectures.base import ClassifierModel, Device
from models.db.settings import (
    ENV_CONFIG_PATH,
    ENV_DATABASE_ENABLED,
    ENV_DATABASE_URL,
    ENV_LOAD_DOTENV,
)
from models.mlflow_tracking.settings import (
    ENV_ARTIFACT_ROOT,
    ENV_EXPERIMENT_NAME,
    ENV_TRACKING_URI,
)


@pytest.fixture(autouse=True)
def _disable_catalog_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests off the developer Postgres/.env catalog by default.

    Catalog-focused tests re-enable the DB and point ``DATABASE_URL`` at SQLite.
    """
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "false")


@pytest.fixture
def catalog_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Enable an isolated SQLite model/dataset catalog under ``tmp_path``."""
    from models.db.session import init_db, reset_engine
    from models.db.settings import load_database_settings

    db_path = tmp_path / "catalog.db"
    cfg = tmp_path / "database.yml"
    cfg.write_text(yaml.safe_dump({"url": f"sqlite:///{db_path}", "enabled": True}))
    monkeypatch.setenv(ENV_LOAD_DOTENV, "false")
    monkeypatch.setenv(ENV_CONFIG_PATH, str(cfg))
    monkeypatch.setenv(ENV_DATABASE_URL, f"sqlite:///{db_path}")
    monkeypatch.setenv(ENV_DATABASE_ENABLED, "true")
    reset_engine()
    init_db(load_database_settings())
    yield tmp_path
    reset_engine()


@pytest.fixture
def mlflow_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point MLflow at an isolated sqlite + artifact root under ``tmp_path``.

    Use this for any test that calls ``configure_mlflow`` / stage runners so
    developer ``models/mlflow/`` state is never touched. Also resets the
    process-global tracking/registry URIs so tests do not leak stores.
    """
    tracking_db = tmp_path / "mlflow_tracking.db"
    artifact_root = tmp_path / "mlflow_artifacts"
    monkeypatch.setenv(ENV_TRACKING_URI, f"sqlite:///{tracking_db}")
    monkeypatch.setenv(ENV_ARTIFACT_ROOT, str(artifact_root))
    monkeypatch.setenv(ENV_EXPERIMENT_NAME, "test-mlflow")
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MLFLOW_CONFIG_PATH", raising=False)
    # Apply URIs immediately — ``MlflowClient()`` uses process globals.
    from models.mlflow_tracking.client import configure_mlflow

    configure_mlflow()
    return tmp_path


def register_local_checkpoint(name: str, checkpoint_path: Path) -> str:
    """Register ``checkpoint_path`` and return ``models:/name/<version>``."""
    from models.mlflow_tracking.client import configure_mlflow, log_artifact, start_run
    from models.mlflow_tracking.lineage import CHECKPOINT_ARTIFACT_PATH
    from models.mlflow_tracking.registry import register_checkpoint

    configure_mlflow()
    with start_run(run_name=f"register_{name}", tags={"stage": "train"}) as run:
        log_artifact(checkpoint_path, artifact_path=CHECKPOINT_ARTIFACT_PATH)
        run_id = run.info.run_id
    return register_checkpoint(name=name, run_id=run_id).model_uri


class TinyBackbone(nn.Module):
    """Small backbone with named children for freeze tests."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)


class TinyClassifier(ClassifierModel):
    """Minimal ClassifierModel subclass for base-class tests."""

    def __init__(self, device: Device = "cpu", num_classes: int = 5):
        super().__init__(device=device)
        self.num_classes = num_classes
        self.backbone = TinyBackbone(num_classes=num_classes)
        self.to(self.device)

    @property
    def head(self) -> nn.Module:
        return self.backbone.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


@pytest.fixture
def tiny_classifier() -> TinyClassifier:
    return TinyClassifier(device="cpu", num_classes=5)


@pytest.fixture
def sample_batch() -> torch.Tensor:
    return torch.randn(2, 3, 32, 32)


@pytest.fixture
def temp_weights_dir(tmp_path: Path) -> Path:
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    return weights_dir
