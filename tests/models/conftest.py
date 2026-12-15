"""Shared fixtures for model tests."""

from __future__ import annotations

import os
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
    monkeypatch.setenv("DATASETS_ALLOW_ANY_ROOT", "true")
    monkeypatch.setenv("API_KEY", "test-api-key")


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


SMOKE_RECIPE_NAME = "smoke_recipe"
SMOKE_RECIPE_VERSION = "1"


def publish_transform_recipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict,
    *,
    filename: str | None = None,
) -> Path:
    """Write a versioned recipe into ``tmp_path/transforms`` and register the dir.

    Args:
        tmp_path: Test temp directory.
        monkeypatch: Pytest monkeypatch used to extend ``TRANSFORMS_DIRS``.
        payload: Recipe mapping including ``name`` and ``version``.
        filename: Optional YAML filename. Defaults to ``<name>.yml``.

    Returns:
        Path to the written recipe file.
    """
    from models.data.transforms import ENV_TRANSFORMS_DIRS

    recipes_dir = tmp_path / "transforms"
    recipes_dir.mkdir(parents=True, exist_ok=True)
    name = str(payload["name"])
    path = recipes_dir / (filename or f"{name}.yml")
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    current = os.environ.get(ENV_TRANSFORMS_DIRS, "")
    dirs = [part for part in current.split(os.pathsep) if part]
    resolved = str(recipes_dir.resolve())
    if resolved not in dirs:
        dirs.append(resolved)
        monkeypatch.setenv(ENV_TRANSFORMS_DIRS, os.pathsep.join(dirs))
    return path


def publish_smoke_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, image_size: int = 64
) -> Path:
    """Publish the deterministic smoke-test recipe used by train CLI tests."""
    steps = [
        {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
        {"Normalize": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}},
        {"ToTensorV2": {}},
    ]
    return publish_transform_recipe(
        tmp_path,
        monkeypatch,
        {
            "name": SMOKE_RECIPE_NAME,
            "version": SMOKE_RECIPE_VERSION,
            "image_size": image_size,
            "train": steps,
            "val": steps,
        },
    )


def register_folder_dataset(root: Path, slug: str, *, num_classes: int = 2) -> str:
    """Register an image-folder catalog row and return its ``dataset_id``."""
    return register_catalog_dataset(
        slug=slug,
        format="image_folder",
        root=root,
        num_classes=num_classes,
    )


def register_yolo_dataset(root: Path, slug: str) -> str:
    """Register a YOLO catalog row and return its ``dataset_id``."""
    return register_catalog_dataset(
        slug=slug,
        format="yolo",
        root=root,
    )


def register_catalog_dataset(
    *,
    slug: str,
    format: str,
    root: Path | str,
    num_classes: int | None = None,
    dataset_id: str | None = None,
) -> str:
    """Insert a catalog row and return its ``dataset_id`` string."""
    from models.db.repositories.datasets import create_dataset
    from models.db.session import get_session
    from models.db.tables.datasets import DatasetCreate

    root_path = Path(root)
    if format != "yolo":
        root_path.mkdir(parents=True, exist_ok=True)
    else:
        root_path.mkdir(parents=True, exist_ok=True)
        data_yaml = (
            root_path
            if root_path.suffix.lower() in {".yml", ".yaml"}
            else root_path / "data.yaml"
        )
        if not data_yaml.exists():
            data_yaml.write_text(
                "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
            )
    with get_session() as session:
        row = create_dataset(
            session,
            DatasetCreate(
                slug=slug,
                version="1",
                display_name=slug,
                format=format,
                root_uri=str(root_path),
                num_classes=num_classes,
            ),
            dataset_id=dataset_id,
        )
        return str(row.id)


def ensure_default_dataset_roots(base: Path | None = None) -> None:
    """Create shipped dataset roots so seed hashes real on-disk trees."""
    from models.data.datasets import DEFAULT_DATASET_ROOTS

    root = base if base is not None else Path.cwd()
    for key in ("cifar100", "tiny_imagenet", "coco_sample"):
        path = (root / DEFAULT_DATASET_ROOTS[key]).resolve()
        path.mkdir(parents=True, exist_ok=True)
        if key == "coco_sample":
            data_yaml = path / "data.yaml"
            if not data_yaml.exists():
                data_yaml.write_text(
                    "path: .\ntrain: images\nval: images\nnames: {0: obj}\n"
                )


@pytest.fixture
def seeded_catalog(catalog_db: Path) -> dict[str, str]:
    """Seed shipped datasets after their roots exist on disk."""
    from models.db.seed import seed_default_datasets
    from models.db.session import get_session

    ensure_default_dataset_roots(catalog_db)
    ids: dict[str, str] = {}
    with get_session() as session:
        rows = seed_default_datasets(session, require_exists=True, base=catalog_db)
        for row in rows:
            ids[row.slug] = str(row.id)
    return ids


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
