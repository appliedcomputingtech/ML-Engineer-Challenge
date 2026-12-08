"""Train → MLflow registration integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from PIL import Image

from models.mlflow_tracking.lineage import ALIAS_CHAMPION, STAGE_TRAIN
from models.mlflow_tracking.stage_runs import TrainRunSpec, log_and_register_train
from models.train import main
from models.training.config import load_train_config


def _make_image_folder(root: Path, classes=("cat", "dog"), per_class: int = 4) -> Path:
    for cls in classes:
        class_dir = root / cls
        class_dir.mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (48, 48), color=(i * 20 % 255, 40, 80)).save(
                class_dir / f"{i}.jpg"
            )
    return root


def _write_recipe(path: Path) -> Path:
    path.write_text(
        yaml.dump(
            {
                "image_size": 64,
                "train": [
                    {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                    {
                        "Normalize": {
                            "mean": [0.5, 0.5, 0.5],
                            "std": [0.5, 0.5, 0.5],
                        }
                    },
                    {"ToTensorV2": {}},
                ],
                "val": [
                    {"Resize": {"height": "$IMAGE_SIZE", "width": "$IMAGE_SIZE"}},
                    {
                        "Normalize": {
                            "mean": [0.5, 0.5, 0.5],
                            "std": [0.5, 0.5, 0.5],
                        }
                    },
                    {"ToTensorV2": {}},
                ],
            }
        )
    )
    return path


def _write_train_config(
    path: Path,
    *,
    train_root: Path,
    val_root: Path,
    recipe: Path,
    output_dir: Path,
    mlflow_enabled: bool,
) -> Path:
    path.write_text(
        yaml.dump(
            {
                "experiment": {
                    "name": "mlflow_smoke",
                    "output_dir": str(output_dir),
                    "device": "cpu",
                    "seed": 0,
                    "deterministic": True,
                },
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                    "pretrained": False,
                    "freeze": {"backbone": True},
                },
                "data": {
                    "train_dataset": {
                        "name": "image_folder",
                        "root": str(train_root),
                        "split": "train",
                    },
                    "val_dataset": {
                        "name": "image_folder",
                        "root": str(val_root),
                        "split": "val",
                    },
                    "image_size": 64,
                    "num_workers": 0,
                    "transforms": {"recipe": str(recipe)},
                },
                "train": {
                    "epochs": 1,
                    "batch_size": 2,
                    "optimizer": {"name": "sgd", "lr": 0.01},
                    "scheduler": {"name": "none"},
                    "mixed_precision": {"enabled": False},
                    "grad_clip": {"enabled": False},
                },
                "logging": {"log_every_n_steps": 1},
                "mlflow": {"enabled": mlflow_enabled},
            }
        )
    )
    return path


@pytest.fixture
def train_mlflow_paths(tmp_path: Path, mlflow_env: Path):
    train_root = _make_image_folder(tmp_path / "train")
    val_root = _make_image_folder(tmp_path / "val")
    recipe = _write_recipe(tmp_path / "recipe.yml")
    output_dir = tmp_path / "out"
    config_path = _write_train_config(
        tmp_path / "train.yml",
        train_root=train_root,
        val_root=val_root,
        recipe=recipe,
        output_dir=output_dir,
        mlflow_enabled=True,
    )
    return config_path, output_dir, mlflow_env


def test_train_cli_registers_model_without_champion(train_mlflow_paths):
    config_path, output_dir, _ = train_mlflow_paths
    assert main(["--config", str(config_path)]) == 0
    assert (output_dir / "best.pt").exists()

    client = MlflowClient()
    versions = client.search_model_versions("name='mlflow_smoke'")
    assert len(versions) == 1
    run = client.get_run(versions[0].run_id)
    assert run.data.tags.get("stage") == STAGE_TRAIN
    assert run.data.tags.get("architecture") == "resnet"
    assert "top1" in run.data.metrics or "val_accuracy" in run.data.metrics

    with pytest.raises(MlflowException):
        client.get_model_version_by_alias("mlflow_smoke", ALIAS_CHAMPION)


def test_mlflow_disabled_skips_registry(tmp_path: Path, mlflow_env: Path):
    train_root = _make_image_folder(tmp_path / "train")
    val_root = _make_image_folder(tmp_path / "val")
    recipe = _write_recipe(tmp_path / "recipe.yml")
    output_dir = tmp_path / "out"
    # Unique registered name so a leaked store cannot false-positive.
    config_path = _write_train_config(
        tmp_path / "train.yml",
        train_root=train_root,
        val_root=val_root,
        recipe=recipe,
        output_dir=output_dir,
        mlflow_enabled=False,
    )
    # Override experiment name in the written YAML for isolation.
    payload = yaml.safe_load(config_path.read_text())
    payload["experiment"]["name"] = "mlflow_disabled_smoke"
    config_path.write_text(yaml.dump(payload))

    assert main(["--config", str(config_path)]) == 0
    assert (output_dir / "best.pt").exists()
    client = MlflowClient()
    assert client.search_model_versions("name='mlflow_disabled_smoke'") == []


def test_log_and_register_train_disabled_returns_none(tmp_path: Path):
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"x")
    result = log_and_register_train(
        TrainRunSpec(
            experiment_name="x",
            model_type="classification",
            architecture="resnet",
            variant="resnet18",
            checkpoint_path=ckpt,
            params={},
            metrics={},
        ),
        enabled=False,
    )
    assert result is None


def test_load_train_config_mlflow_defaults(tmp_path: Path):
    train_root = _make_image_folder(tmp_path / "train")
    val_root = _make_image_folder(tmp_path / "val")
    recipe = _write_recipe(tmp_path / "recipe.yml")
    config_path = tmp_path / "cfg.yml"
    config_path.write_text(
        yaml.dump(
            {
                "experiment": {"name": "cfg", "output_dir": str(tmp_path / "o")},
                "model": {
                    "architecture": "resnet",
                    "variant": "resnet18",
                    "num_classes": 2,
                    "pretrained": False,
                },
                "data": {
                    "train_dataset": {
                        "name": "image_folder",
                        "root": str(train_root),
                    },
                    "val_dataset": {
                        "name": "image_folder",
                        "root": str(val_root),
                    },
                    "num_workers": 0,
                    "transforms": {"recipe": str(recipe)},
                },
                "train": {
                    "epochs": 1,
                    "batch_size": 2,
                    "mixed_precision": {"enabled": False},
                    "grad_clip": {"enabled": False},
                    "scheduler": {"name": "none"},
                },
                "logging": {},
            }
        )
    )
    config = load_train_config(config_path)
    assert config.mlflow.enabled is True
